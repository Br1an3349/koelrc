"""译前文本修正（ASR 之后、翻译之前），只改送翻文本 `ja`，原文留在 `ja_raw`，并标记规则号。

- R10 读音纠错：作品词表 readings 列里的误识写法/读音 → 正确写法（例：ミサキ → 美咲）。
- R11 口齿/连音矫正：从外部自定义矫正词典加载，只用 ≥3 字的条目（两字条目容易误伤正常词）。
- 另：禁用词检查（译后，只标记）：从外部自定义禁用词典加载。
"""
from __future__ import annotations

import os
import re
import threading

from .glossary import COMMUNITY, glossary_dir

# 译前矫正词典随包附带（GalTransl，见 data/galtransl/SOURCES.md）。
# 禁用词表不附带：用户自己放一份到词表目录（banned_words.txt）才生效，没有就静默跳过。
H_CORRECTION = os.path.join(COMMUNITY, "galtransl_h_correction_pre.txt")
MIN_KEY = 3


def banned_path() -> str:
    return os.path.join(glossary_dir(), "banned_words.txt")


def _read_pairs(path: str) -> dict[str, str]:
    out = {}
    if not os.path.isfile(path):
        return out
    with open(path, encoding="utf-8-sig") as f:
        for ln in f:
            s = ln.strip()
            if not s or s.startswith("//"):
                continue
            c = [x.strip() for x in re.split(r"\t|\|", s, maxsplit=2)]
            if len(c) >= 2 and len(c[0]) >= MIN_KEY and c[1]:
                out[c[0]] = c[1]
    return out


_h = None
_lock = threading.Lock()


def h_correction() -> dict[str, str]:
    global _h
    if _h is None:
        with _lock:
            if _h is None:
                _h = _read_pairs(H_CORRECTION)
    return _h


def _apply(text: str, table: dict[str, str]) -> tuple[str, list[str]]:
    hits = []
    for k in sorted(table, key=len, reverse=True):
        if k in text:
            text = text.replace(k, table[k])
            hits.append(f"{k}→{table[k]}")
    return text, hits


_KANA_ONLY = re.compile(r"^[ぁ-ゖァ-ヺー]+$")


def apply_readings(text: str, readings: dict[str, str]) -> tuple[str, list[str]]:
    """R10：长的先换。纯假名的键要求前后不紧挨同类假名（マリー 不改 マリーナ 里的那段）。"""
    hits = []
    for k in sorted(readings, key=len, reverse=True):
        if k not in text:
            continue
        if _KANA_ONLY.match(k):
            cls = "ァ-ヺー" if re.match(r"[ァ-ヺー]", k) else "ぁ-ゖー"
            pat = re.compile(f"(?<![{cls}]){re.escape(k)}(?![{cls}])")
            text, n = pat.subn(readings[k], text)
        else:
            n = text.count(k)
            text = text.replace(k, readings[k])
        if n:
            hits.append(f"{k}→{readings[k]}")
    return text, hits


def prefix(lines: list[dict], readings: dict[str, str], use_h: bool = True) -> dict:
    """就地修改 lines（未 drop 的行）。返回命中统计。"""
    stats = {"R10": 0, "R11": 0}
    for ln in lines:
        if ln.get("drop"):
            continue
        raw = ln.get("ja_raw", ln["ja"])
        txt, h10 = apply_readings(raw, readings)
        txt, h11 = _apply(txt, h_correction()) if use_h else (txt, [])
        if h10 or h11:
            ln["ja_raw"] = raw
            ln["ja"] = txt
            if h10:
                ln["flags"].append("R10_glossary_fix:" + ",".join(h10))
                stats["R10"] += 1
            if h11:
                ln["flags"].append("R11_slur_fix:" + ",".join(h11))
                stats["R11"] += 1
    return stats


_banned = None


def banned_patterns() -> list[tuple[re.Pattern, str]]:
    global _banned
    if _banned is None:
        with _lock:
            if _banned is None:
                pats = []
                p = banned_path()
                if os.path.isfile(p):
                    with open(p, encoding="utf-8-sig") as f:
                        for ln in f:
                            s = ln.strip()
                            if not s or s.startswith("//"):
                                continue
                            word, _, note = s.partition("|")
                            pat = re.compile(word[3:]) if word.startswith("re:") else re.compile(re.escape(word))
                            pats.append((pat, note or word))
                _banned = pats
    return _banned


def banned_hits(zh: str) -> list[str]:
    return [note for pat, note in banned_patterns() if pat.search(zh or "")]
