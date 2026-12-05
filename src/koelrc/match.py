"""文件清单 → 「哪个音频缺 LRC、用哪份已有字幕来转」的计划。

规则（只在同一目录内配对，对不上的列出来不猜）：
1. 音频旁已有同名 `.lrc` → 跳过（很可能是人工字幕，不覆盖）。
2. 同名匹配：`X.mp3` ← `X.mp3.vtt` / `X.vtt` / `X.srt` / `X.wav.vtt` …（同一音频主名）。
3. 轨号匹配：同目录里音频和字幕的轨号（`01`、`トラック１`、`#2`、`0-1`、`07-2`）
   两边都唯一时才配。用于音频改名而字幕还是日文名的作品。
来源优先级：lrc > srt > vtt（lrc 大多是人工整理过的）。` (2)` 这类重复副本排在最后。
"""
from __future__ import annotations

import os
import posixpath
import re
import unicodedata
from collections import defaultdict
from dataclasses import dataclass, field

AUDIO_EXT = (".mp3", ".wav", ".m4a", ".flac", ".ogg", ".opus")
SUB_EXT = (".lrc", ".srt", ".vtt")
_PRI = {".lrc": 0, ".srt": 1, ".vtt": 2}
_DUP = re.compile(r"\s*\(\d+\)$")
_TRACK = re.compile(
    r"^\s*(?:トラック|track|tr|#|＃)?\s*[._\-\s]*(\d+(?:\s*-\s*\d+)?)", re.IGNORECASE)


def split_ext(name: str) -> tuple[str, str]:
    stem, ext = os.path.splitext(name)
    return stem, ext.lower()


def audio_stem(sub_name: str) -> str:
    """`01 序章.mp3.vtt` → `01 序章`；`X.vtt` → `X`。"""
    stem, _ = split_ext(sub_name)
    s2, e2 = split_ext(stem)
    return s2 if e2 in AUDIO_EXT else stem


def track_no(name: str) -> tuple[int, ...] | None:
    m = _TRACK.match(unicodedata.normalize("NFKC", name))
    if not m:
        return None
    return tuple(int(x) for x in re.split(r"\s*-\s*", m.group(1)))


@dataclass
class Item:
    dir: str
    audio: str                      # 音频文件名
    lrc_name: str                   # 要生成的 lrc 文件名
    source: str | None = None       # 字幕文件名（同目录）
    how: str | None = None          # exact / track
    note: str = ""


@dataclass
class Plan:
    todo: list[Item] = field(default_factory=list)
    has_lrc: list[Item] = field(default_factory=list)
    unmatched: list[Item] = field(default_factory=list)


def _sub_rank(name: str) -> tuple[int, int, str]:
    stem = audio_stem(name)
    return (1 if _DUP.search(stem) else 0, _PRI[split_ext(name)[1]], name)


def plan(paths: list[str]) -> Plan:
    """paths：相对音频库根目录的文件路径（posix）。"""
    by_dir: dict[str, list[str]] = defaultdict(list)
    for p in paths:
        p = p[2:] if p.startswith("./") else p
        d, n = posixpath.split(p)
        by_dir[d].append(n)
    out = Plan()
    for d, names in sorted(by_dir.items()):
        audios = sorted(n for n in names if split_ext(n)[1] in AUDIO_EXT)
        subs = sorted((n for n in names if split_ext(n)[1] in SUB_EXT), key=_sub_rank)
        if not audios:
            continue
        lrcs = {split_ext(n)[0] for n in names if split_ext(n)[1] == ".lrc"}
        by_stem: dict[str, list[str]] = defaultdict(list)
        for s in subs:
            by_stem[audio_stem(s)].append(s)
        # 轨号索引：每个轨号对应的「字幕主名」必须唯一（去掉 (2) 副本后）
        track_subs: dict[tuple, set[str]] = defaultdict(set)
        for st in by_stem:
            t = track_no(_DUP.sub("", st))
            if t is not None:
                track_subs[t].add(_DUP.sub("", st))
        audio_by_track: dict[tuple, set[str]] = defaultdict(set)
        for a in audios:
            t = track_no(split_ext(a)[0])
            if t is not None:
                audio_by_track[t].add(split_ext(a)[0])
        done_stems: set[str] = set()
        for a in audios:
            stem = split_ext(a)[0]
            it = Item(d, a, stem + ".lrc")
            if stem in lrcs:
                out.has_lrc.append(it)
                continue
            if stem in done_stems:  # 同目录 X.mp3 和 X.wav 共用一个 X.lrc
                continue
            cands = by_stem.get(stem, [])
            if cands:
                it.source, it.how = cands[0], "exact"
            else:
                t = track_no(stem)
                if t is not None and len(track_subs.get(t, ())) == 1 and len(audio_by_track[t]) == 1:
                    st = next(iter(track_subs[t]))
                    pool = [s for k, v in by_stem.items() if _DUP.sub("", k) == st for s in v]
                    it.source = sorted(pool, key=_sub_rank)[0]
                    it.how = "track"
                elif subs:
                    it.note = "同目录有字幕但对不上"
            (out.todo if it.source else out.unmatched).append(it)
            done_stems.add(stem)
    return out
