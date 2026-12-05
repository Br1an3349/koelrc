"""读取已有带轴字幕（vtt / srt / lrc）→ 统一的 Cue 列表。"""
from __future__ import annotations

import html
import re
from dataclasses import dataclass


@dataclass
class Cue:
    start: float          # 秒
    end: float | None     # 秒；LRC 没有结束时间时为 None
    text: str


_TS = r"(?:(\d+):)?(\d{1,2}):(\d{2})[.,](\d{1,3})"
_ARROW = re.compile(_TS + r"\s*-->\s*" + _TS)
_TAG = re.compile(r"<[^>]*>|\{\\[^}]*\}")
_LRC_LINE = re.compile(r"^((?:\[\d+:\d{1,2}(?:[.:]\d{1,3})?\])+)(.*)$")
_LRC_TS = re.compile(r"\[(\d+):(\d{1,2})(?:[.:](\d{1,3}))?\]")


def _secs(h, m, s, frac) -> float:
    return int(h or 0) * 3600 + int(m) * 60 + int(s) + int(frac.ljust(3, "0")[:3]) / 1000


def clean_text(lines: list[str]) -> str:
    """去掉样式标签、反转义 HTML 实体，多行合并成一行。"""
    parts = []
    for ln in lines:
        t = html.unescape(_TAG.sub("", ln)).strip()
        if t:
            parts.append(t)
    return " ".join(parts)


def read_text(path: str) -> str:
    with open(path, "rb") as f:
        raw = f.read()
    for enc in ("utf-8-sig", "utf-16", "gb18030"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", "replace")


def parse_cues_block(text: str) -> list[Cue]:
    """vtt 和 srt 共用：以 `a --> b` 行为锚，直到空行为止都是正文。"""
    cues: list[Cue] = []
    lines = text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    i = 0
    while i < len(lines):
        m = _ARROW.search(lines[i])
        if not m:
            i += 1
            continue
        g = m.groups()
        start, end = _secs(*g[0:4]), _secs(*g[4:8])
        i += 1
        body = []
        while i < len(lines) and lines[i].strip() and not _ARROW.search(lines[i]):
            body.append(lines[i])
            i += 1
        txt = clean_text(body)
        if txt:
            cues.append(Cue(start, end, txt))
    return cues


def parse_lrc(text: str) -> list[Cue]:
    cues: list[Cue] = []
    for ln in text.replace("\r\n", "\n").split("\n"):
        m = _LRC_LINE.match(ln.strip())
        if not m:
            continue
        body = html.unescape(m.group(2)).strip()
        for mm, ss, frac in _LRC_TS.findall(m.group(1)):
            if body:
                cues.append(Cue(int(mm) * 60 + int(ss) + int((frac or "0").ljust(3, "0")[:3]) / 1000, None, body))
    cues.sort(key=lambda c: c.start)
    return cues


def load(path: str) -> list[Cue]:
    text = read_text(path)
    if path.lower().endswith(".lrc"):
        return parse_lrc(text)
    return parse_cues_block(text)
