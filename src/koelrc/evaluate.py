"""识别评测（docs/ARCHITECTURE.md）：对有日文台本的轨算表层 CER 和读音 CER，并拆成漏识 / 插入 / 替换。

台本格式（N.txt）：序号<TAB>起<TAB>止<TAB>角色<TAB>台词。
读音 CER：两边都用 pykakasi 转平假名后再算，「気持ちいい」vs「きもちいい」不算错（主判据）。
"""
from __future__ import annotations

import os
import re
import threading
import unicodedata

from rapidfuzz.distance import Levenshtein

from .clean import norm

_STAGE = re.compile(r"（[^）]*）|\([^)]*\)|【[^】]*】|［[^］]*］")
_kks = None
_kks_lock = threading.Lock()


def script_text(path: str) -> str:
    """严格格式：只认 5 列 TSV（算错误率要逐句的台词列）。一行合格的都没有就抛 ValueError，不静默当成空台本。"""
    parts = []
    with open(path, encoding="utf-8") as f:
        for ln in f:
            cols = ln.rstrip("\r\n").split("\t")
            if len(cols) >= 5:
                parts.append(_STAGE.sub("", cols[4]))
    if not parts:
        raise ValueError(f"台本 {path} 不是评测要求的格式：每行应是 序号<Tab>起<Tab>止<Tab>角色<Tab>台词 五列，"
                         "一行也没找到。普通文本台本只能给 run --script-dir 用，不能用来算错误率。")
    return "".join(parts)


def track_key(stem: str) -> str | None:
    """`01 序章` → `1`，`07-2 番外篇` → `7-2`。"""
    m = re.match(r"\s*(\d+)(?:-(\d+))?", unicodedata.normalize("NFKC", stem))
    if not m:
        return None
    return str(int(m.group(1))) + (f"-{int(m.group(2))}" if m.group(2) else "")


def reading(s: str) -> str:
    global _kks
    if _kks is None:
        with _kks_lock:
            if _kks is None:
                import pykakasi
                _kks = pykakasi.kakasi()
    return "".join(x["hira"] for x in _kks.convert(s))


def cer(ref: str, hyp: str) -> dict:
    ops = Levenshtein.editops(ref, hyp)
    n = max(len(ref), 1)
    d = sum(1 for o in ops if o.tag == "delete")
    i = sum(1 for o in ops if o.tag == "insert")
    s = sum(1 for o in ops if o.tag == "replace")
    return {"ref": len(ref), "hyp": len(hyp), "cer": (d + i + s) / n, "del": d / n, "ins": i / n, "sub": s / n,
            "_counts": (d, i, s, len(ref))}


def score(ref_raw: str, hyp_raw: str) -> dict:
    """没装 pykakasi 时跳过读音 CER（reading 为 None），只给表层 CER。"""
    r, h = norm(ref_raw), norm(hyp_raw)
    try:
        rd = cer(norm(reading(r)), norm(reading(h)))
    except ImportError:
        rd = None
    return {"surface": cer(r, h), "reading": rd}


def term_hits(ref_ja: str, final_lines: list[dict], terms: dict[str, str]) -> dict:
    """专名命中：terms = {日文正确写法: 中文译法}。
    expected = 台本里的出现次数；asr = 送翻日文里正确写法的出现次数（上限 expected）；
    zh = 译文里中文译法的出现次数（上限 expected）。"""
    ja = "".join(l["ja"] for l in final_lines)
    zh = "".join(l.get("zh") or "" for l in final_lines)
    out = {}
    for t, z in terms.items():
        n = ref_ja.count(t)
        if n:
            out[t] = {"expected": n, "asr": min(ja.count(t), n), "zh": min(zh.count(z), n), "zh_term": z}
    return out


def pooled(rows: list[dict], kind: str) -> dict | None:
    """kind 对应的字段在任何一轨为 None（如没装 pykakasi 的读音 CER）时返回 None。"""
    if any(r[kind] is None for r in rows):
        return None
    d = i = s = n = 0
    for r in rows:
        a, b, c, m = r[kind]["_counts"]
        d, i, s, n = d + a, i + b, s + c, n + m
    n = max(n, 1)
    return {"cer": (d + i + s) / n, "del": d / n, "ins": i / n, "sub": s / n, "ref": n}
