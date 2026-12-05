"""Cue 列表 → LRC 文本（规范见 docs/ARCHITECTURE.md）。

UTF-8 无 BOM、CRLF、[mm:ss.xx]（分钟不进位到小时）、无头部标签、时间严格递增、
长行在标点处拆分、长静音处可选插空行。
"""
from __future__ import annotations

import re

from .subs import Cue

MAX_CHARS = 30          # 超过就在标点处拆
GAP_BLANK = 6.0         # 一句结束后超过这么久没有下一句 → 在结束时间插空行（仅在 blank_gap 打开时）
# 实测某些本地播放器会忽略空歌词行，所以默认不插空行，保留开关以便换播放器时使用。
DEFAULT_BLANK_GAP: float | None = None
_BREAK = re.compile(r"(?<=[。！？!?…，、,；;～~])")


def fmt_ts(cs: int) -> str:
    """centiseconds → [mm:ss.xx]"""
    m, r = divmod(cs, 6000)
    return f"[{m:02d}:{r // 100:02d}.{r % 100:02d}]"


def split_long(text: str, limit: int = MAX_CHARS) -> list[str]:
    if len(text) <= limit:
        return [text]
    pieces = [p for p in _BREAK.split(text) if p]
    if len(pieces) == 1:  # 没有标点：按空格，再不行就不拆
        pieces = [p + " " for p in text.split(" ")]
        pieces[-1] = pieces[-1].rstrip()
        if len(pieces) == 1:
            return [text]
    out, cur = [], ""
    for p in pieces:
        if cur and len(cur) + len(p) > limit:
            out.append(cur.strip())
            cur = p
        else:
            cur += p
    if cur.strip():
        out.append(cur.strip())
    return out


def to_lrc(cues: list[Cue], *, blank_gap: float | None = DEFAULT_BLANK_GAP, max_chars: int = MAX_CHARS) -> str:
    # TODO(next-session): implement --bilingual {off,dup-timestamp,inline} and speaker prefixes per ARCHITECTURE.md
    cues = sorted(cues, key=lambda c: c.start)
    rows: list[tuple[float, str]] = []
    for i, c in enumerate(cues):
        parts = split_long(c.text, max_chars)
        if len(parts) > 1 and c.end and c.end > c.start:
            total = sum(len(p) for p in parts)
            acc = 0
            for p in parts:
                rows.append((c.start + (c.end - c.start) * acc / total, p))
                acc += len(p)
        else:
            rows.extend((c.start, p) for p in parts)
        if blank_gap is not None and c.end is not None:
            nxt = cues[i + 1].start if i + 1 < len(cues) else None
            if nxt is None or nxt - c.end > blank_gap:
                rows.append((c.end, ""))
    out, prev = [], -1
    for t, txt in rows:
        cs = max(int(round(t * 100)), prev + 1)
        prev = cs
        out.append(fmt_ts(cs) + txt)
    return "\r\n".join(out) + "\r\n"


def write_lrc(path: str, text: str) -> None:
    with open(path, "w", encoding="utf-8", newline="") as f:
        f.write(text)
