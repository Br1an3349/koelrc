"""阶段 A：faster-whisper 识别（参数见 docs/ARCHITECTURE.md）。

GPU 释放靠进程退出：主流程用 `run_subprocess` 起 `python -m koelrc asr-worker`，不在主进程里加载模型。
模型放在哪、叫什么见 models.py；设备、精度、批量来自配置 [asr]（config.AsrConf）。
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time

from . import config as C
from . import models as M

ENGINES = tuple(M.ENGINE_MODEL)


def engine_dir(engine: str) -> str:
    return M.model_dir(M.ENGINE_MODEL[engine])


# 实测显存表：(compute_type, batch_size) → 需要的空闲显存（GB），doctor 按它给建议。
# 数字 = 最坏情况下识别期间整卡显存的最大增量，上取整到 0.5 GB 再加 0.5 GB 余量。
# 显存占用随识别提示词（作品词表里的专名，最长 100 字）变长而增加，所以按提示词填满时测：
# 实测增量（提示词 99 字）：float16 批量 16 / 8 / 4 = 11.6 / 7.7 / 5.8 GB；int8_float16 批量 16 / 8 / 4 = 9.1 / 5.6 / 3.9 GB。
# 同样是 float16 批量 16：不带词表 8.1 GB，提示词 18 字 8.7 GB，70 字 10.6–10.8 GB。没有词表或词表很短时，实际占用比表里低。
# 测试条件（2026-12-05）：RTX 5070 Ti（16 GB），默认模型 whisper-ja-1.5B-ct2，--engine whisper-ja-b + ASMR 人声检测，
# 一部作品的前 4 轨（86 分钟音频）在一个识别子进程里跑。整部作品 13 轨（2.6 小时）float16/16 用时约 200 秒，约 47 倍实时。
# int8_float16 的识别文本与 float16 有 6–12% 的字符不同，但对照台本的错误率相差不到 0.6 个百分点（两轨）。
# 别的显卡、别的作品可能不同；测了新的组合就往这里加一行。
VRAM_GB: dict[tuple[str, int], float] = {
    ("float16", 16): 12.5,
    ("float16", 8): 8.5,
    ("float16", 4): 6.5,
    ("int8_float16", 16): 10.0,
    ("int8_float16", 8): 6.5,
    ("int8_float16", 4): 4.5,
}


def settings() -> C.AsrConf:
    """当前配置的 [asr]（没配置文件时是默认值）。"""
    return C.current().asr


_cpu_warned = False


def _warn_cpu(s: C.AsrConf) -> None:
    global _cpu_warned
    if s.device == "cpu" and not _cpu_warned:
        _cpu_warned = True
        print("[asr] 配置 [asr] device = \"cpu\"：这个识别模型在 CPU 上会非常慢。",
              file=sys.stderr, flush=True)

VAD = dict(threshold=0.3, min_silence_duration_ms=600, speech_pad_ms=400)
DECODE = dict(language="ja", beam_size=5, temperature=[0.0, 0.2, 0.4],
              condition_on_previous_text=False, no_repeat_ngram_size=8, repetition_penalty=1.05,
              compression_ratio_threshold=2.4, log_prob_threshold=-1.0, no_speech_threshold=0.6,
              word_timestamps=True, hallucination_silence_threshold=2.0)


# 批量解码（BatchedInferencePipeline）：每个 ≤25 s 的 VAD 块是一个窗口，batch_size 个块一起过 GPU。
# 该模式不支持温度回退、压缩比/logprob 判废和 hallucination_silence（faster-whisper 文档列为 Unused），
# 所以只保留下面这些；幻觉由 clean 规则兜底。
DECODE_B = dict(language="ja", beam_size=5, temperature=0.0, no_repeat_ngram_size=8, repetition_penalty=1.05,
                word_timestamps=True, without_timestamps=True)


def params(engine: str, prompt: str | None, vad: str = "builtin", s: C.AsrConf | None = None) -> dict:
    """识别阶段缓存的 inputs_hash 用的参数。s = [asr] 配置（None = 读当前配置）。
    batch_size 只对批量引擎（-b）进哈希，和以前一样放在 decode 里；device / compute_type 取默认值时不进哈希
    （已有缓存不失效），改了才作为 runtime 进哈希（换精度或设备，结果可能有细微差别）。"""
    from . import vad as V
    s = s or settings()
    p = {"engine": engine, "vad": vad, "initial_prompt": prompt,
         "decode": {**DECODE_B, "batch_size": s.batch_size} if engine.endswith("-b") else DECODE}
    p["vad_params"] = VAD if vad == "builtin" else {"silero": V.SILERO, "asmr": V.ASMR}[vad]
    d = C.AsrConf()
    rt = {k: getattr(s, k) for k in ("device", "compute_type") if getattr(s, k) != getattr(d, k)}
    if rt:
        p["runtime"] = rt
    return p


def _word(w, off: float = 0.0) -> list:
    """词级条目 [start, end, word, probability]。下游（clean.split_segments 等）只按下标 0–2 取，
    第 4 个元素是 faster-whisper 给的词级概率（声学置信度），没有时为 None。"""
    p = getattr(w, "probability", None)
    return [round(w.start + off, 2), round(w.end + off, 2), w.word, None if p is None else round(float(p), 3)]


def _seg(s, off: float = 0.0, chunk: int | None = None) -> dict:
    d = {"start": round(s.start + off, 3), "end": round(s.end + off, 3), "text": s.text.strip(),
         "avg_logprob": round(s.avg_logprob, 3), "no_speech_prob": round(s.no_speech_prob, 3),
         "compression_ratio": round(s.compression_ratio, 3), "temperature": s.temperature,
         "words": [_word(w, off) for w in (s.words or [])]}
    if chunk is not None:
        d["chunk"] = chunk
    return d


def decode(path: str, rate: int = 16000):
    """音频文件 → 单声道 float32 波形（-1..1）。

    直接用 PyAV 解码，不经 faster-whisper 的 decode_audio：那个函数传了一个 PyAV 19 已经删掉的参数，
    在新版 PyAV 上一调用就报错。做法和它一样（重采样成 16 kHz 单声道 s16 再除以 32768），输出逐位一致。
    """
    import av
    import numpy as np
    try:  # PyAV ≤18：标签不是 UTF-8 的文件（比如 Shift-JIS 的 ID3）要加这个参数才打得开；PyAV 19 删掉了它
        c = av.open(path, mode="r", metadata_errors="ignore")
    except TypeError:
        c = av.open(path, mode="r")
    rs = av.audio.resampler.AudioResampler(format="s16", layout="mono", rate=rate)
    parts = []
    with c:
        frames = c.decode(audio=0)
        while True:
            try:
                f = next(frames)
            except StopIteration:
                break
            except av.error.InvalidDataError:  # 个别坏帧：跳过
                continue
            parts += [o.to_ndarray().reshape(-1) for o in rs.resample(f)]
        parts += [o.to_ndarray().reshape(-1) for o in rs.resample(None)]  # 把重采样器里剩下的吐出来
    if not parts:
        return np.zeros(0, dtype=np.float32)
    return np.concatenate(parts).astype(np.float32) / 32768.0


def load_model(engine: str, s: C.AsrConf):
    from faster_whisper import WhisperModel
    return WhisperModel(engine_dir(engine), device=s.device, compute_type=s.compute_type)


def transcribe(audio: str, engine: str, prompt: str | None, vad: str = "builtin", s: C.AsrConf | None = None,
               model=None) -> dict:
    """vad=builtin：整文件 + faster-whisper 内置 Silero。vad=silero|asmr：外部 VAD → ≤25 s chunk 逐块解码。
    model：已加载的 WhisperModel（一部作品的多轨共用一个，见 worker）；None = 现加载，计入 elapsed_s。
    同一个模型对象连续识别多轨，结果和每轨重新加载一致：WhisperModel.transcribe 只用局部状态，
    BatchedInferencePipeline 每轨新建一个（它的 last_speech_timestamp 跨调用保留）。"""
    import faster_whisper
    s = s or settings()
    t0 = time.time()
    model = model or load_model(engine, s)
    if vad == "builtin":
        segs, info = model.transcribe(decode(audio), vad_filter=True, vad_parameters=VAD, initial_prompt=prompt, **DECODE)
        out, duration, chunk_list = [_seg(s) for s in segs], info.duration, None
    else:
        from . import vad as V
        # TODO(next-session): add stereo L/R RMS probing and panned/dual-speaker channel selection per ARCHITECTURE.md
        wav = decode(audio, V.SR)
        duration = len(wav) / V.SR
        tv = time.time()
        speech = V.DETECTORS[vad](wav)
        chunk_list = V.chunks(speech, duration)
        vad_s = time.time() - tv
        out = []
        if engine.endswith("-b") and chunk_list:  # 没检出语音就没有块，批量管线会报错，直接给空结果
            import bisect
            import numpy as np
            from faster_whisper import BatchedInferencePipeline
            starts = [a for a, _ in chunk_list]
            clips = [{"start": a, "end": b} for a, b in chunk_list]
            # 块两端各补 0.3 s，语音很密时块与块重叠，总长会超过音频时长；faster-whisper 1.2.1 打日志时
            # 断言「音频时长 − 块总长 ≥ 0」会失败。末尾补静音把时长撑够：补的部分不在任何块里，不会被解码。
            over = sum(b - a for a, b in chunk_list) - duration
            if over > 0:
                wav = np.concatenate([wav, np.zeros(int((over + 1) * V.SR), dtype=wav.dtype)])
            segs, _ = BatchedInferencePipeline(model).transcribe(
                wav, vad_filter=False, clip_timestamps=clips, initial_prompt=prompt, batch_size=s.batch_size,
                **DECODE_B)
            for s in segs:  # 批量模式给的已是绝对时间
                out.append(_seg(s, 0.0, max(0, bisect.bisect_right(starts, s.start + 1e-3) - 1)))
            chunk_iter = []
        else:
            chunk_iter = list(enumerate(chunk_list))
        for ci, (a, b) in chunk_iter:
            piece = wav[int(a * V.SR):int(b * V.SR)]
            segs, _ = model.transcribe(piece, vad_filter=False, initial_prompt=prompt, **DECODE)
            out.extend(_seg(s, a, ci) for s in segs)
    res = {"duration": round(duration, 3), "segments": out, "elapsed_s": round(time.time() - t0, 1),
           "tool_versions": {"faster_whisper": faster_whisper.__version__}}
    if chunk_list is not None:
        res["chunks"] = [[round(a, 2), round(b, 2)] for a, b in chunk_list]
        res["speech_s"] = round(sum(b - a for a, b in speech), 1)
        res["vad_elapsed_s"] = round(vad_s, 1)
    return res


MARK = "@@koelrc-asr "  # 子进程报进度的行（主进程认这个前缀，不转给用户）


def _dump(path: str, text: str) -> None:
    with open(path + ".tmp", "w", encoding="utf-8") as f:
        f.write(text)
    os.replace(path + ".tmp", path)


def worker(a) -> int:
    """`koelrc asr-worker` 子命令（不在帮助里列出，见 cli.py）：模型加载一次，依次识别清单里的每个音频。
    清单是 JSON 文件 [{"audio", "out"}]；每轨识别完写 out（结果 JSON），出错写 out + ".err"（报错原文）并接着做下一轨。
    每轨开始、结束各打一行 MARK 开头的进度给主进程。加载模型失败就整个进程报错退出。
    [asr] 参数由主进程经命令行参数给出，三个目录经环境变量给出（run_many），子进程不再自己读配置。"""
    import traceback
    s = C.AsrConf(device=a.device, compute_type=a.compute_type, batch_size=a.batch_size)
    with open(a.jobs, encoding="utf-8") as f:
        jobs = json.load(f)
    t0 = time.time()
    model = load_model(a.engine, s)
    print(f"{MARK}loaded {time.time() - t0:.1f}", file=sys.stderr, flush=True)
    for k, j in enumerate(jobs):
        print(f"{MARK}start {k}", file=sys.stderr, flush=True)
        try:
            res = transcribe(j["audio"], a.engine, a.prompt or None, a.vad, s, model=model)
        except Exception:  # noqa: BLE001  一轨失败不影响后面的轨；显存不够等问题照样会在下一轨重现，由主进程汇总
            _dump(j["out"] + ".err", traceback.format_exc())
            print(f"{MARK}fail {k}", file=sys.stderr, flush=True)
            continue
        _dump(j["out"], json.dumps(res, ensure_ascii=False))
        print(f"{MARK}done {k}", file=sys.stderr, flush=True)
    return 0


def worker_cmd(jobs: str, engine: str, prompt: str | None, vad: str, s: C.AsrConf) -> list[str]:
    # 提示词用 --prompt= 的写法：值以 - 开头时 argparse 也不会把它当成选项
    return [sys.executable, "-X", "utf8", "-m", "koelrc", "asr-worker", os.path.abspath(jobs),
            f"--engine={engine}", f"--prompt={prompt or ''}", f"--vad={vad}", f"--device={s.device}",
            f"--compute-type={s.compute_type}", f"--batch-size={s.batch_size}"]


def gpu_lib_dirs() -> list[str]:
    """pip 装的 NVIDIA 运行库（nvidia-cublas-cu12 等）的目录：site-packages/nvidia/*/bin（Windows）或 lib（Linux）。
    系统默认不去那里找动态库，所以识别子进程启动时把它们加进搜索路径；doctor 也按这份清单检查。"""
    import glob
    import importlib.util
    try:
        spec = importlib.util.find_spec("nvidia")
    except (ImportError, ValueError):
        spec = None
    out: list[str] = []
    for base in (spec.submodule_search_locations or []) if spec else []:
        out += [d for d in glob.glob(os.path.join(glob.escape(base), "*", "bin" if os.name == "nt" else "lib"))
                if os.path.isdir(d)]
    return sorted(out)


_FAIL_HINTS = (
    ("cublas", "显卡运行库 cuBLAS 没找到。在 koelrc 所在的环境里运行 pip install nvidia-cublas-cu12，再运行 koelrc doctor 确认"),
    ("cudnn", "显卡运行库 cuDNN 没找到。见仓库 AGENTS.md 第 3 节「显卡运行库」"),
    ("out of memory", "显存不够。运行 koelrc doctor 看这张卡放得下哪组配置，在配置文件的 [asr] 里调 compute_type 和 batch_size；"
                      "或者先关掉占显存的程序"),
    ("metadata_errors", "faster-whisper 和 av（PyAV）的版本不兼容。按仓库里的 constraints-known-good.txt 退回一组验证过的版本："
                        "pip install -e \".[asr]\" -c constraints-known-good.txt"),
    ("no module named", "缺少识别依赖。在仓库根目录运行 pip install -e \".[asr]\""),
)


class AsrFailed(RuntimeError):
    """本地识别失败。消息是给人看的说明（explain_failure），cli 只打印它、不打 traceback。"""


def explain_failure(stderr: str) -> str:
    """识别子进程失败 → 给人看的说明：最后一行报错 + 已知情况的处理办法 + 报错末尾原文。
    认已知情况时只看最后一段 traceback 里不缩进的行：缩进的是源码，前面几段是被接住的异常
    （PyAV 19 上 decode 先试 metadata_errors 参数、接住 TypeError 再打开，之后的任何解码错误都带着那条 TypeError）。"""
    lines = [ln for ln in (stderr or "").strip().splitlines() if ln.strip()]
    last = lines[-1].strip() if lines else "（没有输出）"
    final = (stderr or "").rsplit("Traceback (most recent call last):", 1)[-1]
    low = "\n".join(ln for ln in final.splitlines() if ln.strip() and not ln[:1].isspace()).lower()
    hint = next((h for k, h in _FAIL_HINTS if k in low), "")
    return "本地识别失败：" + last + ("\n怎么修：" + hint if hint else "") + "\n—— 报错末尾原文 ——\n" + "\n".join(lines[-12:])


def run_many(jobs: list[tuple[str, str]], engine: str, prompt: str | None, vad: str = "builtin",
             s: C.AsrConf | None = None, on_start=None, on_done=None) -> list[tuple[dict | None, str | None]]:
    """一个子进程识别 jobs = [(音频, 结果 JSON 路径)]：模型只加载一次，子进程退出即释放显存。
    返回和 jobs 一一对应的 (结果, None) 或 (None, 给人看的失败说明)；某一轨失败不影响其他轨。
    on_start(k) / on_done(k, 结果) 在每轨开始 / 成功时立即调用（调用方借此逐轨打印进度、写缓存）。"""
    import collections
    import tempfile
    s = s or settings()
    _warn_cpu(s)
    fd, jpath = tempfile.mkstemp(prefix="koelrc-asr-", suffix=".json")
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        json.dump([{"audio": os.path.abspath(a), "out": os.path.abspath(o)} for a, o in jobs], f)
    for _, o in jobs:  # 上次留下的结果 / 报错文件不能当成这次的
        for p in (o, o + ".err"):
            if os.path.isfile(p):
                os.remove(p)
    cmd = worker_cmd(jpath, engine, prompt, vad, s)
    # 子进程沿用当前目录；三个目录解析成绝对路径后经环境变量传过去，
    # 子进程按「环境变量优先」拿到和主进程完全一样的位置。包的位置经 PYTHONPATH 传过去
    # （没 pip install、直接从源码跑时也能 import 到 koelrc）
    pkg_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    env = dict(os.environ)
    env.update(C.path_env())
    env["PYTHONPATH"] = os.pathsep.join(x for x in (pkg_root, env.get("PYTHONPATH")) if x)
    libs = gpu_lib_dirs()
    if libs:  # pip 装的 NVIDIA 运行库：系统默认不去那里找，加进子进程的搜索路径
        var = "PATH" if os.name == "nt" else "LD_LIBRARY_PATH"
        env[var] = os.pathsep.join(x for x in (*libs, env.get(var)) if x)
    out: list[tuple[dict | None, str | None]] = [(None, None)] * len(jobs)
    tail: collections.deque = collections.deque(maxlen=40)  # 子进程其余输出的末尾：整个进程崩了时用来解释
    try:
        p = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                             encoding="utf-8", errors="replace")
        for line in p.stdout:
            if not line.startswith(MARK):
                tail.append(line.rstrip("\n"))
                continue
            what, _, arg = line[len(MARK):].strip().partition(" ")
            if what == "start" and on_start:
                on_start(int(arg))
            elif what == "done":
                k = int(arg)
                with open(jobs[k][1], encoding="utf-8") as f:
                    out[k] = (json.load(f), None)
                if on_done:
                    on_done(k, out[k][0])
            elif what == "fail":
                k = int(arg)
                with open(jobs[k][1] + ".err", encoding="utf-8", errors="replace") as f:
                    out[k] = (None, explain_failure(f.read()))
                os.remove(jobs[k][1] + ".err")
        p.wait()
    finally:
        os.remove(jpath)
    # 结果都拿到了就不看退出码（个别环境里进程退出时析构模型会崩，那时结果已经写完）；
    # 没拿到结果的轨：子进程中途崩了（或加载模型就失败了），用它的输出末尾解释
    crash = explain_failure("\n".join(tail)) if any(r is None and e is None for r, e in out) else None
    return [(r, e) if (r is not None or e) else (None, crash) for r, e in out]


def run_subprocess(audio: str, out: str, engine: str, prompt: str | None, vad: str = "builtin",
                   s: C.AsrConf | None = None) -> dict:
    """只识别一个音频（run_many 的单轨版本）：失败抛 AsrFailed（消息是 explain_failure 的说明）。"""
    (res, err), = run_many([(audio, out)], engine, prompt, vad, s)
    if err:
        raise AsrFailed(err)
    return res
