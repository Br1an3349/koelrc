"""阶段 B：LM Studio + Sakura 翻译（docs/ARCHITECTURE.md）。

Sakura v1.0 原生 prompt（SakuraLLM README，v1.0 / Qwen2.5 版本）：逐行多行输入，按 \\n 对齐输出。
分批 ≤10 行或 300 字，批首带上一批最后 3 行作重叠前缀；校验失败按阶梯重试，全部记进 attempts。
"""
from __future__ import annotations

import os
import re
import shutil
import subprocess
import time

import httpx

from . import config as C
from . import glossary as G

# LM Studio 地址、模型名：环境变量（KOELRC_LMS_URL / KOELRC_LOCAL_MODEL）→ 配置 [sakura] → 默认值；
# lms 路径：配置 [sakura] lms → 自动找。默认值见 config.SakuraConf。


def enabled() -> bool:
    return C.current().sakura.enabled


def base_url() -> str:
    return (os.environ.get("KOELRC_LMS_URL") or "").strip().rstrip("/") or C.current().sakura.base_url


def model_name() -> str:
    return (os.environ.get("KOELRC_LOCAL_MODEL") or "").strip() or C.current().sakura.model


def lms_path() -> str:
    """lms 命令行工具：配置了就用配置的（命令名或路径），否则 PATH 里的 lms，再否则 ~/.lmstudio/bin/lms。"""
    v = C.current().sakura.lms
    if v:
        return shutil.which(v) or v
    return shutil.which("lms") or os.path.expanduser("~/.lmstudio/bin/lms")


def port() -> str:
    """base_url() 里的端口（koelrc 用 lms 起服务时用它）；地址里没写端口就用 12306。"""
    from urllib.parse import urlsplit
    try:
        p = urlsplit(base_url()).port
    except ValueError:
        p = None
    return str(p or 12306)


SYSTEM = ("你是一个轻小说翻译模型，可以流畅通顺地以日本轻小说的风格将日文翻译成简体中文，"
          "并联系上下文正确使用人称代词，不擅自添加原文中没有的代词。")
SAMPLING = dict(temperature=0.1, top_p=0.3, max_tokens=512, frequency_penalty=0.0)
# 经验值：每批 7 行较稳（太大模型容易合并两行导致行数校验失败）
MAX_LINES, MAX_CHARS, OVERLAP = 7, 300, 3
# 同时翻几轨（= LM Studio --parallel 槽位数）。上下文按槽位数放大，避免槽位分摊后每个请求不够用。
PARALLEL, CTX = 3, 4096
_KANA = re.compile(r"[぀-ヿ]")


# ---------------------------------------------------------------- LM Studio
LMS_TIMEOUT = 60


def _lms_run(*args: str, timeout: int = LMS_TIMEOUT) -> tuple[int, str]:
    r = subprocess.run([lms_path(), *args], capture_output=True, text=True, encoding="utf-8", errors="replace",
                       timeout=timeout)
    return r.returncode, r.stdout + r.stderr


def _lms(*args: str) -> str:
    return _lms_run(*args)[1]


def loaded_models() -> list[str]:
    try:
        r = httpx.get(f"{base_url()}/api/v0/models", timeout=10)
        return [m["id"] for m in r.json().get("data", []) if m.get("state") == "loaded"]
    except Exception:  # noqa: BLE001
        return []


def ensure_loaded(model: str | None = None) -> bool:
    """返回 True 表示是本流水线加载的（结束后应卸载）。"""
    model = model or model_name()
    _, st = _lms_run("server", "status")
    if "running" not in st.lower():
        rc, start_out = _lms_run("server", "start", "--port", port())
        if rc != 0 and "running" not in _lms_run("server", "status")[1].lower():
            raise RuntimeError(f"启动 LM Studio 服务失败（退出码 {rc}）：{start_out.strip()[-500:]}")
    loaded = loaded_models()
    if model in loaded:
        return False
    others = [m for m in loaded if m != model and "embed" not in m]
    if others:
        raise RuntimeError(f"LM Studio 里已加载其他模型 {others}，为免显存冲突请先卸载（流水线不动别人加载的模型）")
    rc, out = _lms_run("load", model, "--gpu", "max", "-c", str(CTX * PARALLEL), "--parallel", str(PARALLEL), "-y")
    if rc != 0:
        raise RuntimeError(f"加载 {model} 失败（退出码 {rc}）：{out.strip()[-500:]}")
    for _ in range(120):
        if model in loaded_models():
            return True
        time.sleep(1)
    raise RuntimeError(f"加载 {model} 超时：{out[-500:]}")


def unload(model: str | None = None) -> None:
    _lms("unload", model or model_name())


# ---------------------------------------------------------------- prompt / call
def build_user(lines: list[str], terms: list[str]) -> str:
    text = "\n".join(lines)
    if terms:
        return "根据以下术语表（可以为空）：\n" + "\n".join(terms) + "\n将下面的日文文本根据对应关系和备注翻译成中文：" + text
    return "将下面的日文文本翻译成中文：" + text


def call(lines: list[str], terms: list[str], *, frequency_penalty: float = 0.0, model: str | None = None,
         client: httpx.Client | None = None) -> str:
    body = {"model": model or model_name(), "messages": [{"role": "system", "content": SYSTEM},
                                         {"role": "user", "content": build_user(lines, terms)}],
            **SAMPLING, "frequency_penalty": frequency_penalty, "stream": False}
    if client is not None:
        r = client.post(f"{base_url()}/v1/chat/completions", json=body)
    else:  # 自建的用完即关
        with httpx.Client(timeout=180) as c:
            r = c.post(f"{base_url()}/v1/chat/completions", json=body)
    r.raise_for_status()
    return r.json()["choices"][0]["message"]["content"]


# ---------------------------------------------------------------- checks
def split_out(text: str) -> list[str]:
    return [l.strip() for l in text.strip().split("\n")]


def check(src: list[str], out: list[str], keep: tuple[str, ...] = ()) -> str | None:
    """keep：按规则保留原文的词（声优名等），算「未翻译」的假名占比前先去掉，避免误判。"""
    if len(out) != len(src):
        return f"line_count {len(out)}!={len(src)}"
    for s, o in zip(src, out):
        src_rep = re.search(r"(.{1,8}?)\1{3,}", s)  # 原文本身就在重复则放行
        if not src_rep and (re.search(r"(.)\1{9,}", o) or re.search(r"(.{2,8}?)\1{4,}", o)):
            return f"degenerate: {o[:30]}"
        o_k = o
        for k in keep:
            o_k = o_k.replace(k, "")
        if len(o_k) >= 4 and len(_KANA.findall(o_k)) / len(o_k) > 0.3:
            return f"untranslated: {o[:30]}"
        if len(s) >= 6 and not (0.3 <= len(o) / len(s) <= 2.5):
            return f"length_ratio {len(o)}/{len(s)}"
    return None


# ---------------------------------------------------------------- batching
def batches(lines: list[dict]) -> list[list[int]]:
    """按 ≤10 行 / ≤300 字分批；轨内 ≥30 s 的静音优先断批。返回下标列表。"""
    out, cur, chars = [], [], 0
    for i, l in enumerate(lines):
        gap = l["start"] - lines[i - 1]["end"] if i else 0
        if cur and (len(cur) >= MAX_LINES or chars + len(l["ja"]) > MAX_CHARS or gap >= 30):
            out.append(cur)
            cur, chars = [], 0
        cur.append(i)
        chars += len(l["ja"])
    if cur:
        out.append(cur)
    return out


def translate_lines(lines: list[dict], gl: dict, *, model: str | None = None, caller=call) -> tuple[list[dict], dict]:
    """lines: [{id, ja, start, end}]。返回 (逐行结果, 统计)。"""
    zh: dict[int, str] = {}
    results: list[dict] = [{"id": l["id"], "zh": None, "flags": [], "batch": None} for l in lines]
    attempts_log: list[dict] = []
    stats = {"batches": 0, "first_try_ok": 0, "retries": 0, "untranslated": 0}
    keep = tuple(sorted((k for k, e in gl.items() if getattr(e, "zh", None) == k), key=len, reverse=True))

    def attempt(idx: list[int], prefix: list[int], fp: float, bno: int, how: str) -> list[str] | None:
        src_idx = prefix + idx
        src = [lines[i]["ja"] for i in src_idx]
        terms = G.for_text(gl, "\n".join(src))
        try:
            out = split_out(caller(src, terms, frequency_penalty=fp, model=model))
            err = check(src, out, keep)
        except Exception as e:  # noqa: BLE001
            out, err = [], f"error: {e!r}"[:200]
        attempts_log.append({"batch": bno, "how": how, "lines": [lines[i]["id"] for i in idx],
                             "prefix": len(prefix), "frequency_penalty": fp, "error": err})
        return None if err else out[len(prefix):]

    for bno, idx in enumerate(batches(lines)):
        stats["batches"] += 1
        first = idx[0]
        prefix = [i for i in range(max(0, first - OVERLAP), first) if i in zh]
        out = attempt(idx, prefix, 0.0, bno, "batch")
        if out is not None:
            stats["first_try_ok"] += 1
        else:
            stats["retries"] += 1
            out = attempt(idx, prefix, 0.15, bno, "fp0.15")
        if out is None and len(idx) > 1:  # 对半拆
            h = len(idx) // 2
            a = attempt(idx[:h], prefix, 0.15, bno, "half")
            b = attempt(idx[h:], idx[max(0, h - OVERLAP):h], 0.15, bno, "half") if a is not None else None
            out = a + b if a is not None and b is not None else None
        if out is None:  # 逐行
            out = []
            for i in idx:
                o = attempt([i], [], 0.15, bno, "single")
                out.append(o[0] if o else None)
        for i, o in zip(idx, out):
            results[i]["batch"] = bno
            if o:
                zh[i] = o
                results[i]["zh"] = o
            else:
                results[i]["flags"].append("untranslated")
                stats["untranslated"] += 1
    return results, {"stats": stats, "attempts": attempts_log}
