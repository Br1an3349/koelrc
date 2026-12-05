"""VAD（docs/ARCHITECTURE.md）：统一接口 detect(audio16k) -> [(start_s, end_s)]，再合并成 ≤25 s 的 chunk。

- silero：faster-whisper 内置，参数放宽（threshold 0.3 / min_silence 600 ms / pad 400 ms）。
- asmr：ONNX 权重取自 TransWithAI/Whisper-Vad-EncDec-ASMR-onnx（其 Hugging Face 模型卡标注 MIT，见 models.py），CPU 推理。
  模型接口：30 s 一块输入，whisper 80 维 mel 特征 → 1500 帧 logits（每帧 20 ms）→ sigmoid 得逐帧语音概率。
  特征用 faster-whisper 自带的 FeatureExtractor（与 HF WhisperFeatureExtractor 同算法）。
  概率之后的分段逻辑（hysteresis）是按双阈值滞回算法重新实现的。断句规则与 Silero VAD 的
  get_speech_timestamps 一致（faster-whisper 自带一份，MIT）：静音从第一个低于低阈值的帧起算，
  之后要再出现一个距它至少 min_silence 的低于低阈值的帧才断开，中途回到高阈值以上就接着算同一段。
"""
from __future__ import annotations

import os
import threading

import numpy as np

SR = 16000


def asmr_onnx() -> str:
    """ASMR 人声检测模型文件的位置（<models_dir>/asmr-vad-onnx/model.onnx，见 models.py）。"""
    from . import models as M
    return os.path.join(M.model_dir(M.ASMR_VAD), M.ASMR_VAD.weights)

SILERO = dict(threshold=0.3, min_silence_duration_ms=600, speech_pad_ms=400)
ASMR = dict(threshold=0.5, neg_offset=0.15, min_speech_ms=250, min_silence_ms=300, pad_ms=200)


def silero(audio: np.ndarray, **kw) -> list[tuple[float, float]]:
    from faster_whisper.vad import VadOptions, get_speech_timestamps
    ts = get_speech_timestamps(audio, VadOptions(**{**SILERO, **kw}))
    return [(t["start"] / SR, t["end"] / SR) for t in ts]


_sess = None
_sess_lock = threading.Lock()


def asmr_probs(audio: np.ndarray) -> np.ndarray:
    global _sess
    import onnxruntime as ort
    from faster_whisper.feature_extractor import FeatureExtractor
    if _sess is None:
        with _sess_lock:
            if _sess is None:
                _sess = ort.InferenceSession(asmr_onnx(),providers=["CPUExecutionProvider"])
    fe = FeatureExtractor(feature_size=80)
    n = 30 * SR
    name = _sess.get_inputs()[0].name
    probs = []
    for i in range(0, max(len(audio), 1), n):
        chunk = audio[i:i + n]
        chunk = np.pad(chunk, (0, n - len(chunk))) if len(chunk) < n else chunk
        feats = fe(chunk.astype(np.float32))[:, :3000][None].astype(np.float32)
        logits = _sess.run(None, {name: feats})[0][0]
        probs.append(1 / (1 + np.exp(-logits)))
    p = np.concatenate(probs)
    return p[: int(np.ceil(len(audio) / SR / 0.02))]


def hysteresis(probs: np.ndarray, threshold: float, neg_offset: float, min_speech_ms: int,
               min_silence_ms: int, pad_ms: int, frame_s: float = 0.02) -> list[tuple[float, float]]:
    """双阈值滞回分段 → 合并没断开的静音 → 丢弃短语音 → 补边。返回 [(起点秒, 终点秒)]，升序且互不重叠。"""
    n = len(probs)
    if n == 0:
        return []
    hi = threshold
    lo = max(threshold - neg_offset, 0.01)
    ms = frame_s * 1000
    min_sp, min_sil, pad = int(min_speech_ms / ms), int(min_silence_ms / ms), int(pad_ms / ms)
    # 1) 双阈值滞回分段，[s, e) 帧区间
    segs, s = [], None
    for i in range(n):
        p = probs[i]
        if s is None:
            if p >= hi:
                s = i
        elif p < lo:
            segs.append([s, i])
            s = None
    if s is not None:
        segs.append([s, n])
    # 2) 合并。一段在 e 帧退出后，要在下一段开始之前出现「距 e 至少 min_silence、且低于 lo」的帧才算真的断开；
    #    只是落在 lo 和 hi 之间不算（Silero 的规则）。到数组末尾都没断开的，最后一段延伸到末尾。
    low = np.flatnonzero(np.asarray(probs) < lo)

    def closed(e: int, nxt: int) -> bool:  # p[e] < lo，所以 [e, nxt) 里至少有 e 这一帧
        return low[np.searchsorted(low, nxt) - 1] - e >= min_sil
    merged = []
    for a, b in segs:
        if merged and not closed(merged[-1][1], a):
            merged[-1][1] = b
        else:
            merged.append([a, b])
    if merged and merged[-1][1] < n and not closed(merged[-1][1], n):
        merged[-1][1] = n
    # 3) 丢掉过短的段
    merged = [m for m in merged if m[1] - m[0] >= min_sp]
    # 4) 补边：从前往后依次处理，起点不越过前一段「已补边后」的终点，终点不越过后一段原始起点，
    #    因此结果必然不重叠、不越界
    out = []
    for k, (a, b) in enumerate(merged):
        a2 = max(a - pad, out[-1][1] if out else 0)
        nxt = merged[k + 1][0] if k + 1 < len(merged) else n
        out.append((a2, min(b + pad, nxt, n)))
    return [(a * frame_s, b * frame_s) for a, b in out]


def asmr(audio: np.ndarray, **kw) -> list[tuple[float, float]]:
    return hysteresis(asmr_probs(audio), **{**ASMR, **kw})


DETECTORS = {"silero": silero, "asmr": asmr}


def chunks(segs: list[tuple[float, float]], total: float, max_len: float = 25.0, pad: float = 0.3,
           max_gap: float = 2.0) -> list[tuple[float, float]]:
    """把语音段合并成 ≤max_len 的 chunk；相邻段间隔 >max_gap 时断开；超长段硬切。两端各补 pad。"""
    out: list[list[float]] = []
    for a, b in segs:
        while b - a > max_len:  # 单段过长：硬切
            out.append([a, a + max_len])
            a += max_len
        if out and a - out[-1][1] <= max_gap and b - out[-1][0] <= max_len:
            out[-1][1] = b
        else:
            out.append([a, b])
    return [(max(0.0, a - pad), min(total, b + pad)) for a, b in out]
