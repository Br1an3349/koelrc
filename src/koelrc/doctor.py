"""koelrc doctor：跑之前的环境检查，也是给替用户安装的 agent 用的裁判。

默认只读：不发网络请求（只问本机的 LM Studio）、不加载模型、不改任何设置。`--test-backend` 才对校对后端发真实请求。
四组：目录 / ① 校对模型配置（默认流程必需）/ ② 本地识别（必需）/ ③ 可选：离线兜底（本地 Sakura，没装不算失败）。
每条检查有稳定的 id 和 status（ok / warn / fail）；不通过的给出 fix：期望的位置、去哪拿、要哪些文件。
`--json` 输出同样的内容，stdout 只有一个 JSON 文档。有 fail 时退出码非零。
"""
from __future__ import annotations

import importlib.util
import json
import os
import shutil
import subprocess
import sys
import time

from . import __version__, asr, translate
from . import config as C
from . import models as M

OK, WARN, FAIL = "ok", "warn", "fail"
GROUPS = {"paths": "目录",
          "proofread": "校对模型配置（默认流程必需：云端或本地大模型校对 + 翻译）",
          "asr": "本地识别（必需）",
          "offline": "可选：离线兜底（本地 Sakura 翻译，经 LM Studio）"}
_MARK = {OK: "OK  ", WARN: "WARN", FAIL: "FAIL"}
AGENTS_DOC = "仓库根目录的 AGENTS.md"


class Report:
    """检查结果的收集器。add() 返回「不是 fail」，方便各组累计 ok。"""

    def __init__(self):
        self.checks: list[dict] = []

    def add(self, id: str, group: str, status: str, title: str, message: str = "", fix: str = "",
            **data) -> bool:
        self.checks.append({"id": id, "group": group, "status": status, "title": title, "message": message,
                            "fix": fix if status != OK else "", "data": data})
        return status != FAIL

    @property
    def ok(self) -> bool:
        return all(c["status"] != FAIL for c in self.checks)

    def counts(self) -> dict:
        return {s: sum(1 for c in self.checks if c["status"] == s) for s in (OK, WARN, FAIL)}


def render(rep: Report) -> str:
    out, g = [], None
    for c in rep.checks:
        if c["group"] != g:
            if g is not None:
                out.append("")
            g = c["group"]
            out.append(f"== {GROUPS[g]}")
        out.append(f"[{_MARK[c['status']]}] {c['title']}" + (f"：{c['message']}" if c["message"] else ""))
        if c["fix"]:
            first, *rest = c["fix"].splitlines()
            out.append(f"       怎么修：{first}")
            out += [f"         {x}" for x in rest]
    return "\n".join(out) + "\n"


def _printing(fn):
    """各组检查可以单独调用（测试和调试用）：不给 Report 就自己建一个，跑完打印出来。"""
    def w(rep: Report | None = None, **kw):
        own = rep is None
        rep = rep or Report()
        r = fn(rep, **kw)
        if own:
            print(render(rep), end="")
        return r
    w.__name__, w.__doc__ = fn.__name__, fn.__doc__
    return w


def _run(cmd: list[str]) -> str:
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=20)
        return (r.stdout + r.stderr).strip()
    except Exception as e:  # noqa: BLE001
        return f"ERR {e!r}"


def _has(mod: str) -> bool:
    try:
        return importlib.util.find_spec(mod) is not None
    except (ImportError, ValueError):
        return False


# ---------------------------------------------------------------- 目录
@_printing
def check_paths(rep: Report) -> bool:
    """三个目录的实际位置和来源（环境变量 / 配置文件 / 默认）。不存在不算错：用到时自动创建（模型目录除外）。"""
    names = {"data_dir": "工作数据目录", "models_dir": "模型目录", "glossary_dir": "用户词表目录"}
    for k, label in names.items():
        try:
            p, src = C.resolve_path(k)
        except C.ConfigError as e:
            return rep.add(f"paths.{k}", "paths", FAIL, f"{label} {k}", "配置文件有错，读不出 [paths]",
                           f"按「校对模型配置」那组的提示改好配置文件：{str(e).splitlines()[0]}")
        env = C.PATHS[k][0]
        rep.add(f"paths.{k}", "paths", OK, f"{label} {k}", f"{p}（{src}）", path=p, source=src, env=env,
                exists=os.path.isdir(p))
    return True


def _redact_url(raw: str) -> str:
    """只保留 scheme://host[:port]，剥掉用户信息、路径和查询串（防止反代 URL 里的私有 token 被回显）。"""
    from urllib.parse import urlsplit
    s = raw.strip()
    try:
        u = urlsplit(s)
    except ValueError:
        return "<invalid-url>"
    if not u.scheme or not u.hostname:
        return s.split("?", 1)[0].split("#", 1)[0].split("@")[-1]
    host = f"[{u.hostname}]" if ":" in u.hostname else u.hostname
    try:
        port = f":{u.port}" if u.port is not None else ""
    except ValueError:
        port = ""
    return f"{u.scheme}://{host}{port}"


# ---------------------------------------------------------------- ① 校对
@_printing
def check_proofread(rep: Report, test_backend: bool = False) -> bool:
    """校对模型配置：配置文件、主后端和兜底链、每个后端的 key 和 SDK、领域提示文件。test_backend=True 时再对每个
    能用的后端发一条极小的真实请求。"""
    from . import proofread as P
    G = "proofread"
    howto = f"写法见{AGENTS_DOC} 和 examples/config.example.toml"
    try:
        path = C.find()
    except C.ConfigError as e:
        return rep.add("proofread.config", G, FAIL, "配置文件", str(e).splitlines()[0], str(e).splitlines()[-1])
    if path is None:
        return rep.add("proofread.config", G, FAIL, "配置文件",
                       f"没找到（查找顺序：环境变量 {C.ENV} → 当前目录的 {C.LOCAL_NAME} → {C.user_path()}）",
                       f"新建 {C.user_path()}。{howto}。只想用本地 Sakura 翻译、不做云端校对，可以不配，"
                       "运行时加 --proofread none", expected_path=C.user_path(), env=C.ENV)
    try:
        cfg = C.load(path)
    except C.ConfigError as e:
        return rep.add("proofread.config", G, FAIL, "配置文件", path, f"按提示改配置文件：{e}", path=path)
    rep.add("proofread.config", G, OK, "配置文件", path, path=path)
    if not cfg.backends:
        return rep.add("proofread.backends", G, FAIL, "校对后端", "配置文件里没有任何 [backend.名字] 段",
                       f"加一个后端。{howto}", path=path)
    rep.add("proofread.chain", G, OK, "主后端和兜底链",
            " → ".join(cfg.chain) + "（按顺序尝试，前一个出错或拒答就换下一个）", chain=list(cfg.chain))
    ok, usable = True, []
    for name in cfg.chain:
        bc = cfg.backends[name]
        b = P.Backend(bc)
        where = f"[backend.{name}] {bc.protocol} / {bc.model}" + (f" @ {bc.base_url}" if bc.base_url else "")
        info = dict(backend=name, protocol=bc.protocol, model=bc.model, base_url=bc.base_url or None)
        sdk = _has(bc.protocol)
        # 写了 base_url 且不是本机回环地址：key 会离开这台机器发给它，下面按这个判断要不要提醒
        remote = _redact_url(bc.base_url) if bc.base_url and not P.is_loopback(bc.base_url) else ""
        ok &= rep.add(f"proofread.backend.{name}.sdk", G, OK if sdk else FAIL, f"{where}：Python 包 {bc.protocol}",
                      "已装" if sdk else "没装", f"在 koelrc 所在的环境里运行 pip install {bc.protocol}",
                      package=bc.protocol, **info)
        try:
            key = b.key()
        except P.Unavailable:
            rep.add(f"proofread.backend.{name}.key", G, WARN, f"{where}：API key", "取不到，这个后端运行时会被跳过",
                    "设好环境变量 " + (bc.api_key_env or "") + ("（或 key 文件 " + bc.api_key_file + "）"
                                                             if bc.api_key_file else ""),
                    api_key_env=bc.api_key_env or None, api_key_file=bc.api_key_file or None, **info)
            continue
        if key:
            if bc.api_key_env and os.environ.get(bc.api_key_env, "").strip():
                src = f"环境变量 {bc.api_key_env}"
            elif bc.api_key_file:
                src = f"文件 {bc.api_key_file}"
            else:
                src = "环境变量 OPENAI_API_KEY"
            if src == "环境变量 OPENAI_API_KEY" and not bc.api_key_env and remote:
                # 没写 key 来源时 SDK 用默认环境变量里的 key，不管 base_url 指向谁
                rep.add(f"proofread.backend.{name}.key", G, WARN, f"{where}：API key",
                        f"配置里没写 api_key_env / api_key_file，环境变量 OPENAI_API_KEY 里的 key 会发给 {remote}",
                        f"这个 key 就是给它用的：在 [backend.{name}] 里写明 api_key_env = \"OPENAI_API_KEY\"；"
                        "不是的话，把它自己的 key 放进另一个环境变量并写到 api_key_env",
                        key_source="env:OPENAI_API_KEY", sent_to=remote, **info)
            else:
                rep.add(f"proofread.backend.{name}.key", G, OK, f"{where}：API key", f"已取到（来自{src}）", **info)
        elif bc.protocol == "anthropic":
            msg = "配置里没写 api_key_env / api_key_file，交给 anthropic SDK 自己找凭据，doctor 不联网，确认不了能不能用"
            leak = remote and any(os.environ.get(v, "").strip() for v in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN"))
            if leak:
                msg += f"；环境变量 ANTHROPIC_API_KEY / ANTHROPIC_AUTH_TOKEN 里的凭据会发给 {remote}"
            rep.add(f"proofread.backend.{name}.key", G, WARN, f"{where}：API key", msg,
                    "确认设了 ANTHROPIC_API_KEY 环境变量或运行过 ant auth login；或在配置里写 api_key_env；"
                    "也可以运行 koelrc doctor --test-backend 实测", **({"sent_to": remote} if leak else {}), **info)
        elif P.is_loopback(bc.base_url):
            rep.add(f"proofread.backend.{name}.key", G, OK, f"{where}：API key", "不需要（本地服务）", **info)
        elif bc.base_url:
            rep.add(f"proofread.backend.{name}.key", G, WARN, f"{where}：API key",
                    "没配 key，按免 key 的服务处理（请求里带一个占位 key）",
                    "局域网里免 key 的模型服务不用管；如果它是要 key 的云端服务，在配置里写 api_key_env，不然请求会被它拒绝",
                    keyless=True, **info)
        else:
            rep.add(f"proofread.backend.{name}.key", G, WARN, f"{where}：API key",
                    "取不到（配置里没写 api_key_env / api_key_file，环境变量 OPENAI_API_KEY 也是空的），这个后端运行时会被跳过",
                    "在配置里写 api_key_env（或设好环境变量 OPENAI_API_KEY）；如果是免 key 的本地服务，在配置里写上它的 base_url",
                    api_key_env="OPENAI_API_KEY", api_key_file=None, **info)
            continue
        # 配置里没写 base_url 时，SDK 会用环境变量里的地址。从 agent 的终端里运行时，这个变量常被别的工具设过
        env_url = {"anthropic": "ANTHROPIC_BASE_URL", "openai": "OPENAI_BASE_URL"}[bc.protocol]
        if not bc.base_url and os.environ.get(env_url, "").strip():
            safe_url = _redact_url(os.environ[env_url])
            rep.add(f"proofread.backend.{name}.base_url", G, WARN, f"{where}：接口地址",
                    f"配置里没写 base_url，SDK 会用环境变量 {env_url} 的地址：{safe_url}",
                    f"确认这是想要的地址；不是的话在 [backend.{name}] 里写明 base_url",
                    env=env_url, env_value=safe_url, **info)
        if sdk:
            usable.append(name)
    ok &= rep.add("proofread.usable", G, OK if usable else FAIL, "能用的后端", "、".join(usable) or "一个也没有",
                  "至少让一个后端的 key 和 Python 包都就位；不然 koelrc run 会在识别之前停下", usable=usable)
    if cfg.hints_file:
        rep.add("proofread.hints_file", G, OK, "领域提示文件 hints_file", cfg.hints_file, path=cfg.hints_file)
    if test_backend and usable:
        ok &= _test_backends(rep, cfg, usable)
    return ok


# 连通性测试用的两句：编造的、中性的日常对话
PROBE_LINES = ("今日はいい天気ですね。", "駅まで一緒に歩きましょうか。")
PROBE_RESULT = {"ok": (OK, "通了"), "refused": (WARN, "拒答"), "unavailable": (WARN, "不可用"),
                "techfail": (WARN, "技术失败")}


def probe_backend(b) -> tuple[str, float, str]:
    """对一个后端发一条极小的校对请求，走和正式校对相同的调用路径（提示词、配置开关、Backend.complete、解析和逐行校验）。
    返回 (结果, 用时秒, 说明)；结果是 ok / refused / unavailable / techfail。"""
    import inspect
    from . import proofread as P
    output, cache = P.options()
    lines = P.kana_lines([{"id": k, "start": k * 3.0, "end": k * 3.0 + 2.5, "ja": t} for k, t in enumerate(PROBE_LINES)])
    items = [dict(l, i=k) for k, l in enumerate(lines)]
    idx = [it["i"] for it in items]
    ctx = "## 作品背景\n（koelrc doctor 的连通性测试：两句编造的日常对话）"
    user = P.build_user(ctx, "doctor-test", items, set(idx), [])
    system = P.system_for(output=output)
    kw: dict = {"targets": idx}
    sig_params = inspect.signature(b.complete).parameters
    if "output" in sig_params or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig_params.values()):
        kw["output"] = output
        kw["cache_prefix"] = ctx if cache else None
    t0 = time.monotonic()
    try:
        out = P.parse(b.complete(system, user, **kw))
        src = list(PROBE_LINES)
        if output == "changed":
            out = P.fill_ja(out, idx, src)
        err = P.check(out, idx, src)
        kind, detail = ("techfail", f"回答格式不对：{err}") if err else ("ok", "")
    except P.Refused as e:
        kind, detail = "refused", str(e)
    except P.Unavailable as e:
        kind, detail = "unavailable", str(e)
    except P.TechFail as e:
        kind, detail = "techfail", str(e)
    except Exception as e:  # noqa: BLE001  其他 4xx、JSON 解析失败等
        kind, detail = "techfail", f"{type(e).__name__}: {e}"
    return kind, round(time.monotonic() - t0, 1), detail[:300]


def _test_backends(rep: Report, cfg: C.Config, usable: list[str]) -> bool:
    from . import proofread as P
    good = []
    for name in usable:
        kind, secs, detail = probe_backend(P.Backend(cfg.backends[name]))
        st, word = PROBE_RESULT[kind]
        fix = {"refused": "这个后端对两句中性日文都拒答，正式校对时多半也会拒；靠兜底链里的其他后端接手，或换服务商",
               "unavailable": "key 不对、没权限或模型名不对（HTTP 401/402/403/404）：核对 key 和 model",
               "techfail": "网络、地址（base_url）或服务本身的问题：按说明排查后重试"}.get(kind, "")
        rep.add(f"proofread.backend.{name}.live", "proofread", st, f"实测 [backend.{name}]",
                f"{word}，用时 {secs} s" + (f"：{detail}" if detail else ""), fix,
                backend=name, result=kind, seconds=secs, detail=detail or None)
        if kind == "ok":
            good.append(name)
    return rep.add("proofread.live", "proofread", OK if good else FAIL, "实测能用的后端", "、".join(good) or "一个也没有",
                   "上面每个后端的说明里有原因；至少修好一个", usable=good)


# ---------------------------------------------------------------- ② 识别
def _model_row(rep: Report, spec: M.ModelSpec, required: bool | None = None) -> bool:
    req = spec.required if required is None else required
    r = M.inspect(spec)
    facts = {**M.facts(spec), "required": req}
    title = f"{spec.purpose} {spec.dirname}"
    if r["state"] == "ok" and r.get("size_mismatch"):
        return rep.add(f"asr.model.{spec.key}", "asr", WARN, title,
                       f"{r['path']}：文件齐了，但 {spec.weights} 是 {r['weights_bytes']} 字节，核对过的版本是 {spec.exact_bytes} 字节。"
                       "可能下载没完成，也可能上游更新了模型",
                       f"对照 {spec.source} 页面上 {spec.weights} 的大小；不一致就重新下载这个文件",
                       state="ok", missing=[], weights_bytes=r["weights_bytes"], **facts)
    if r["state"] == "ok":
        return rep.add(f"asr.model.{spec.key}", "asr", OK, title, r["path"], state="ok", missing=[],
                       weights_bytes=r["weights_bytes"], **facts)
    if not req and r["state"] == "missing_dir":
        why = "当前配置 [asr] engine = \"medium\"，不需要" if spec == M.WHISPER_JA else "可选，只有用 --engine medium 时才需要"
        return rep.add(f"asr.model.{spec.key}", "asr", OK, title, f"没装（{why}）",
                       state="missing_dir", missing=r["missing"], installed=False, **facts)
    if r["state"] == "missing_dir":
        msg = "目录不存在"
    elif r["state"] == "incomplete":
        msg = f"目录在，但缺文件：{'、'.join(r['missing'])}"
    else:
        msg = (f"{spec.weights} 只有 {r['weights_bytes'] / (1 << 20):.1f} MB" + (f"（应{spec.size}）" if spec.size else "")
               + "，多半是占位文件、Git LFS 指针或下载没完成")
    src = f"Hugging Face 仓库 {spec.repo}" if spec.repo else spec.source
    fix = "\n".join([f"把 {src} 里的文件放进 {r['path']}" + (f"（{spec.size}）" if spec.size else ""),
                     f"必需文件：{'、'.join(spec.files)}（{spec.weights} 要是真正的权重文件，不是 Git LFS 指针）",
                     f"协议：{spec.license}"])
    st = FAIL if req else WARN
    return rep.add(f"asr.model.{spec.key}", "asr", st, title, msg, fix, state=r["state"], missing=r["missing"],
                   weights_bytes=r["weights_bytes"], **facts)


def _decode_check() -> str:
    """用识别时的同一个解码函数实际解码一小段静音。能查出「包都装了、但一解码就报错」的情况。
    正常返回空串，出错返回报错信息。不用显卡，不到一秒。"""
    import tempfile
    import wave
    try:
        import faster_whisper  # noqa: F401  识别要用它，能不能 import 也在这里查
        with tempfile.TemporaryDirectory() as td:
            p = os.path.join(td, "silence.wav")
            with wave.open(p, "wb") as w:
                w.setnchannels(1)
                w.setsampwidth(2)
                w.setframerate(16000)
                w.writeframes(b"\0\0" * 8000)
            if len(asr.decode(p)) != 8000:
                return "解码出来的长度不对"
        return ""
    except Exception as e:  # noqa: BLE001
        return f"{type(e).__name__}: {e}"[:200]


def _find_cublas() -> str | None:
    """Windows：按识别子进程实际会用的位置找 cuBLAS 的动态库（pip 装的 nvidia 包、ctranslate2 包目录、PATH）。"""
    import glob
    import importlib.util
    dirs = list(asr.gpu_lib_dirs())
    try:
        spec = importlib.util.find_spec("ctranslate2")
    except (ImportError, ValueError):
        spec = None
    if spec and spec.origin:
        dirs.append(os.path.dirname(spec.origin))
    dirs += [d for d in os.environ.get("PATH", "").split(os.pathsep) if d]
    for d in dirs:
        hit = sorted(glob.glob(os.path.join(glob.escape(d), "cublas64_*.dll")))
        if hit:
            return hit[0]
    return None


def _gpus() -> tuple[list[dict] | None, str]:
    """nvidia-smi 读显卡：([{name, total_gb, free_gb}], 说明)。找不到 nvidia-smi 返回 (None, 说明)。"""
    smi = shutil.which("nvidia-smi")
    if not smi:
        return None, "找不到 nvidia-smi"
    out = _run([smi, "--query-gpu=name,memory.total,memory.free", "--format=csv,noheader,nounits"])
    gs = []
    try:
        for ln in out.splitlines():
            if ln.strip():
                name, total, free = [x.strip() for x in ln.split(",")]
                gs.append({"name": name, "total_gb": round(int(total) / 1024, 1), "free_gb": round(int(free) / 1024, 1)})
    except Exception:  # noqa: BLE001
        return [], out[:200]
    return gs, ""


def vram_verdict(s: C.AsrConf, total_gb: float, free_gb: float) -> tuple[str, str, str, float | None]:
    """对照实测显存表给结论：(status, 说明, 怎么修, 实测需要的 GB 或 None)。"""
    need = asr.VRAM_GB.get((s.compute_type, s.batch_size))
    combo = f"compute_type = \"{s.compute_type}\"、batch_size = {s.batch_size}"
    known = "、".join(f"{c}/{b} 约 {g:g} GB" for (c, b), g in sorted(asr.VRAM_GB.items()))
    room = free_gb if need is not None and total_gb >= need else total_gb  # 卡够大只是被占着：按现在空闲的量推荐
    fits = sorted(((g, c, b) for (c, b), g in asr.VRAM_GB.items() if g <= room), reverse=True)
    best = (f"{room:g} GB 放得下的已实测配置里占用最高（通常也最快）的一组：compute_type = \"{fits[0][1]}\"、"
            f"batch_size = {fits[0][2]}（约 {fits[0][0]:g} GB）" if fits else f"已实测的配置 {room:g} GB 都放不下")
    tune = (f"在配置文件的 [asr] 里调 compute_type 和 batch_size。{best}。全部实测数据：{known}。"
            "int8_float16 更省显存，在已测的作品上识别错误率和 float16 基本一样。"
            "也可以设 device = \"cpu\"（不需要显卡，但非常慢）")
    if need is None:
        return (WARN, f"没有 {combo} 这组配置的实测数据（已实测：{known}）；显卡共 {total_gb:g} GB，空闲 {free_gb:g} GB",
                "可以先跑；识别时报 CUDA out of memory 就把 [asr] 的 batch_size 调小", None)
    if free_gb >= need:
        return OK, f"{combo} 实测需要约 {need:g} GB 空闲显存，现在空闲 {free_gb:g} GB，够", "", need
    if total_gb >= need and not fits:
        return (FAIL, f"{combo} 实测需要约 {need:g} GB；显卡共 {total_gb:g} GB 本来够，但现在只空闲 {free_gb:g} GB，"
                      "已实测的任何一组配置都放不下。环境没有问题，只是现在跑不了",
                "别的程序占着显存（游戏、别的模型服务等）。如果是在替用户操作：告诉用户，由用户决定关掉它们、换个时间，"
                "还是改用 device = \"cpu\"（非常慢）；不要硬跑", need)
    if total_gb >= need:
        return (WARN, f"{combo} 实测需要约 {need:g} GB；显卡共 {total_gb:g} GB 够，但现在只空闲 {free_gb:g} GB（别的程序占着）",
                "识别前关掉占显存的程序（游戏、别的模型服务等）；或者" + tune, need)
    return FAIL, f"{combo} 实测需要约 {need:g} GB 空闲显存，这张卡总共只有 {total_gb:g} GB", tune, need


@_printing
def check_asr(rep: Report) -> bool:
    G = "asr"
    ok = rep.add("asr.python", G, OK if sys.version_info >= (3, 11) else FAIL, "Python ≥ 3.11", sys.executable,
                 "换用 Python 3.11 或更新的版本", executable=sys.executable,
                 version=".".join(map(str, sys.version_info[:3])))
    mods = ("faster_whisper", "ctranslate2", "onnxruntime", "av", "numpy")
    miss = [m for m in mods if not _has(m)]
    ok &= rep.add("asr.packages", G, FAIL if miss else OK, "识别依赖（Python 包）",
                  ("没装：" + "、".join(miss)) if miss else "、".join(mods),
                  "在仓库根目录运行 pip install -e \".[asr]\"（用 koelrc 所在的那个 Python 环境）",
                  packages=list(mods), missing=miss)
    if not miss:
        err = _decode_check()
        ok &= rep.add("asr.decode", G, FAIL if err else OK, "音频解码自检", err or "能解码",
                      "按报错处理。多半是 av（PyAV）或 faster-whisper 装坏了或版本太旧：在仓库根目录重新运行 "
                      "pip install -e \".[asr]\"；仍然不行就按仓库里的 constraints 文件装一组验证过的版本（见 AGENTS.md 第 3 节）",
                      error=err or None)
    try:
        s = asr.settings()
        cfg_note = ""
    except C.ConfigError:
        s, cfg_note = C.AsrConf(), "（配置文件有错，按默认值检查）"
    d = C.AsrConf()
    is_def = s == d
    st, fix = OK, ""
    msg = f"engine = {s.engine}，device = {s.device}，compute_type = {s.compute_type}，batch_size = {s.batch_size}" + \
          ("（默认）" if is_def else "（配置文件 [asr]）") + cfg_note
    if s.device == "cpu":
        st = WARN
        msg += "。在 CPU 上识别会非常慢"
        fix = "有 NVIDIA 显卡的话把 [asr] device 改回 \"cuda\""
        if s.compute_type == "float16":
            fix += "；留在 CPU 的话 compute_type 改成 \"int8\" 或 \"float32\"（CTranslate2 在多数 CPU 上没有高效的 float16，" \
                   "可能被自动换掉或报错，没有实测）"
    rep.add("asr.settings", G, st, "识别参数 [asr]", msg, fix, engine=s.engine, device=s.device,
            compute_type=s.compute_type, batch_size=s.batch_size, default=is_def)
    if os.name == "nt" and s.device == "cuda" and not miss:
        hit = _find_cublas()
        ok &= rep.add("asr.cublas", G, OK if hit else FAIL, "显卡运行库 cuBLAS", hit or "没找到 cublas64_*.dll，识别时会报错",
                      "在 koelrc 所在的环境里运行 pip install nvidia-cublas-cu12（装在环境里即可，koelrc 识别时会自己把它加进搜索路径）",
                      found=hit)
    active_key = M.ENGINE_MODEL.get(s.engine, M.WHISPER_JA).key
    try:
        for spec in (M.WHISPER_JA, M.ASMR_VAD, M.MEDIUM):
            req = True if spec.key == M.ASMR_VAD.key else (spec.key == active_key)
            ok &= _model_row(rep, spec, required=req)
    except C.ConfigError as e:
        ok &= rep.add("asr.models", G, FAIL, "识别模型", "配置文件有错，读不出模型目录",
                      f"按「校对模型配置」那组的提示改好配置文件：{str(e).splitlines()[0]}")
    gs, why = _gpus()
    if gs is None:
        if s.device == "cpu":
            rep.add("asr.gpu", G, OK, "NVIDIA 显卡", f"{why}；配置是 device = cpu，不需要显卡", found=False)
        else:
            ok &= rep.add("asr.gpu", G, FAIL, "NVIDIA 显卡", f"{why}。后果：默认配置（device = cuda）没法识别",
                          "装好 NVIDIA 显卡驱动后重开终端；没有 NVIDIA 显卡的话在配置文件 [asr] 里写 device = \"cpu\""
                          "（能跑，但非常慢）", found=False)
        return ok
    if not gs:
        rep.add("asr.gpu", G, WARN, "NVIDIA 显卡", f"nvidia-smi 的输出读不懂：{why}", "确认显卡驱动正常", found=None)
        return ok
    g0 = gs[0]
    more = f"（共 {len(gs)} 张，识别用第 1 张）" if len(gs) > 1 else ""
    rep.add("asr.gpu", G, OK, "NVIDIA 显卡", f"{g0['name']}，共 {g0['total_gb']:g} GB，空闲 {g0['free_gb']:g} GB{more}",
            found=True, gpus=gs)
    if s.device == "cpu":
        return ok
    st, msg, fix, need = vram_verdict(s, g0["total_gb"], g0["free_gb"])
    ok &= rep.add("asr.vram", G, st, "显存", msg, fix, need_gb=need, measured=need is not None,
                  total_gb=g0["total_gb"], free_gb=g0["free_gb"], compute_type=s.compute_type, batch_size=s.batch_size)
    return ok


# ---------------------------------------------------------------- ③ 离线兜底
@_printing
def check_offline(rep: Report) -> None:
    """离线兜底：云端全部失败的行交给本地 Sakura（LM Studio）翻译。默认未启用，没装也不算失败。"""
    G = "offline"
    try:
        on, lms, base, model = translate.enabled(), translate.lms_path(), translate.base_url(), translate.model_name()
    except C.ConfigError:
        rep.add("offline.config", G, WARN, "离线兜底配置", "配置文件有错，读不出 [sakura]", "按「校对模型配置」那组的提示改好配置文件")
        return
    if not on:
        rep.add("offline.lms", G, OK, "离线兜底 [sakura]",
                "未启用（默认 enabled = false，跳过检查；云端全部失败或拒答的行保持日文）",
                enabled=False, lms=lms, base_url=base, model=model)
        return
    if not (os.path.isfile(lms) or shutil.which(lms)):
        rep.add("offline.lms", G, WARN, "LM Studio 命令行 lms",
                "没装。后果：云端校对全部失败或拒答的行会保持日文（review.md 里会列出来），"
                "--proofread none 和 --translator sakura 用不了",
                "需要离线兜底的话装 LM Studio 并下载 Sakura 模型（lms 不在默认位置就在配置 [sakura] 里写 lms 的路径）；"
                "不需要就不用管", lms=lms, base_url=base, model=model)
        return
    rep.add("offline.lms", G, OK, "LM Studio 命令行 lms", lms, lms=lms)
    st = _run([lms, "server", "status"])
    rep.add("offline.server", G, OK, "LM Studio 服务",
            ("没在运行（需要兜底时 koelrc 会自动在 " + base + " 启动）") if "not running" in st.lower()
            else (st.splitlines() or ["?"])[-1][:120], base_url=base)
    has = model in _run([lms, "ls"])
    rep.add("offline.model", G, OK if has else WARN, f"Sakura 模型 {model}", "" if has else "lms ls 里没看到",
            f"在 LM Studio 里下载 {model}；或者在配置 [sakura] 里把 model 改成已下载的模型名", model=model)
    try:
        loaded = translate.loaded_models()
    except Exception:  # noqa: BLE001
        loaded = []
    others = [m for m in loaded if m != model and "embed" not in m]
    if others:
        rep.add("offline.loaded", G, WARN, "LM Studio 已加载的模型", "、".join(others),
                "兜底翻译时 koelrc 不会卸载别人加载的模型，会放弃兜底；要用兜底就先在 LM Studio 里卸载它们", loaded=others)


# ---------------------------------------------------------------- 入口
def run(test_backend: bool = False) -> Report:
    rep = Report()
    check_paths(rep)
    check_proofread(rep, test_backend=test_backend)
    check_asr(rep)
    check_offline(rep)
    return rep


def to_json(rep: Report, test_backend: bool = False) -> dict:
    return {"tool": "koelrc doctor", "version": __version__, "ok": rep.ok,
            "verdict": "ready" if rep.ok else "not_ready", "counts": rep.counts(),
            "test_backend": test_backend, "checks": rep.checks}


def main(as_json: bool = False, test_backend: bool = False) -> int:
    rep = run(test_backend)
    if as_json:
        # 中文写成 \uXXXX：不管终端是什么编码，读到的都是合法的 JSON
        print(json.dumps(to_json(rep, test_backend), ensure_ascii=True, indent=1))
    else:
        print(render(rep), end="")
        n = rep.counts()
        print()
        if rep.ok:
            print("结论：可以跑" + (f"（有 {n[WARN]} 条 WARN：能跑，但看一下后果）" if n[WARN] else ""))
        else:
            print(f"结论：有 {n[FAIL]} 条 FAIL，按上面的「怎么修」处理后再运行 koelrc doctor")
    return 0 if rep.ok else 1
