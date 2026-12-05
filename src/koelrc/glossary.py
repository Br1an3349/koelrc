"""术语表（docs/ARCHITECTURE.md）。

TSV 列：原文 译文 备注 [kind] [source] [readings]（后三列可省；readings 用 | 分隔读音与常见误识写法）。
合并顺序（后者覆盖前者）：社区表 < 系列表 < 作品表 < 用户偏好（global.tsv 里 source=user 的条目始终优先）。
"""
from __future__ import annotations

import os
import re
from typing import NamedTuple

HERE = os.path.dirname(os.path.abspath(__file__))


def glossary_dir() -> str:
    """用户词表目录：KOELRC_GLOSSARY_DIR → 配置 [paths] glossary_dir → <用户数据目录>/glossary。
    里面可以有 global.tsv（用户全局表）、series/<系列名>.tsv（系列表）、banned_words.txt（禁用词）。"""
    from . import config
    return config.path("glossary_dir")


def global_tsv() -> str:
    return os.path.join(glossary_dir(), "global.tsv")


def series_dir() -> str:
    return os.path.join(glossary_dir(), "series")

# 随包附带的 GalTransl 社区词典（GPL-3.0，出处和 commit 见该目录下的 SOURCES.md）
COMMUNITY = os.path.join(HERE, "data", "galtransl")
COMMUNITY_GPT: list[str] = ["galtransl_gpt.txt"]


class Entry(NamedTuple):
    zh: str
    note: str = ""
    kind: str = ""
    source: str = ""
    readings: tuple[str, ...] = ()


def read_tsv(path: str, default_source: str = "") -> dict[str, Entry]:
    out: dict[str, Entry] = {}
    if not os.path.isfile(path):
        return out
    with open(path, encoding="utf-8") as f:
        for ln in f:
            if not ln.strip() or ln.startswith("#"):
                continue
            c = ln.rstrip("\r\n").split("\t") + [""] * 6
            if c[0] and c[1] and not (c[0] == "原文" and c[1] == "译文"):  # 允许不加 # 的表头行
                rd = tuple(x for x in c[5].split("|") if x)
                out[c[0]] = Entry(c[1], c[2], c[3], c[4] or default_source, rd)
    return out


def read_galtransl(path: str, source: str = "community") -> dict[str, Entry]:
    """GalTransl 字典格式读取器：原文<Tab或|>译文[<Tab或|>解释]，// 注释。"""
    out: dict[str, Entry] = {}
    if not os.path.isfile(path):
        return out
    with open(path, encoding="utf-8-sig") as f:
        for ln in f:
            s = ln.strip()
            if not s or s.startswith("//"):
                continue
            c = [x.strip() for x in re.split(r"\t|\|", s, maxsplit=2)] + ["", ""]
            if c[0] and c[1] and not (c[0] == "原文" and c[1] == "译文"):  # 允许不加 # 的表头行
                out[c[0]] = Entry(c[1], c[2], "generic", source)
    return out


def _check_series(series: str) -> str:
    """系列名会拼成 <词表目录>/series/<系列名>.tsv，所以只拦能跳出这个目录的写法：路径分隔符、盘符、单独的 . 和 ..。
    名字里面的省略号（...）和冒号是标题里常见的写法，不拦。"""
    s = series.strip()
    if not s or "/" in s or "\\" in s or s in (".", "..") or os.path.splitdrive(s)[0]:
        from .config import ConfigError
        raise ConfigError(f"系列名 {series!r} 不合法：不能包含路径分隔符（/ 或 \\）或盘符，也不能是 . 或 ..。"
                          "请只写系列本身的名字（对应 glossary/series/<系列名>.tsv）。")
    return s


def load(work_tsv: str | None = None, series: str | None = None, community: bool = True) -> dict[str, Entry]:
    gl: dict[str, Entry] = {}
    if community:
        for f in COMMUNITY_GPT:
            gl.update(read_galtransl(os.path.join(COMMUNITY, f)))
    user = read_tsv(global_tsv(), default_source="user")
    gl.update({k: v for k, v in user.items() if v.source != "user"})
    if series:
        s_name = _check_series(series)
        gl.update(read_tsv(os.path.join(series_dir(), f"{s_name}.tsv"), default_source="series"))
    if work_tsv:
        gl.update(read_tsv(work_tsv, default_source="work"))
    for k, v in user.items():
        if v.source != "user":
            continue
        low = gl.get(k)
        if low and low.source not in ("community", "user"):
            # 用户偏好决定译法；作品/系列层的 kind、readings 保留（进 ASR 提示词、做读音纠错）
            gl[k] = Entry(v.zh, v.note or low.note, low.kind, low.source, tuple(dict.fromkeys(low.readings + v.readings)))
            if low.zh != v.zh:
                gl[k] = gl[k]._replace(note=(gl[k].note + f"（用户偏好覆盖了「{low.zh}」）").strip())
        else:
            gl[k] = v
    return gl


def for_text(gl: dict[str, Entry], text: str) -> list[str]:
    """只返回在 text 里实际出现的条目，Sakura 格式 `原文->译文 #备注`。长词优先，被更长条目覆盖的短词不重复给。"""
    rows, covered = [], []
    for ja in sorted(gl, key=len, reverse=True):
        if ja in text and not any(ja in c for c in covered if text.count(c) >= text.count(ja)):
            e = gl[ja]
            rows.append(f"{ja}->{e.zh}" + (f" #{e.note}" if e.note else ""))
            covered.append(ja)
    return rows


def asr_prompt(gl: dict[str, Entry], limit: int = 100) -> str | None:
    """作品专名（非 generic）原文拼成 initial_prompt（≤limit 字），喂给 ASR。"""
    out, n = [], 0
    for ja, e in gl.items():
        # 次要角色（kind 以 -minor 结尾）不进提示词：实测把次要角色放进 prompt 会诱导 ASR 把主角名错写成配角名
        if e.kind == "generic" or e.kind.endswith("-minor") or e.source in ("community", "user"):
            continue
        if n + len(ja) + 1 > limit:
            break
        out.append(ja)
        n += len(ja) + 1
    return "、".join(out) or None


def readings_map(gl: dict[str, Entry]) -> dict[str, str]:
    """误识写法/读音 → 正确写法（R10 用）。readings 是逐条决策过的，收 ≥2 字；纯假名的边界保护在 fixes 里做。"""
    m = {}
    for ja, e in gl.items():
        for r in e.readings:
            if len(r) >= 2 and r != ja:
                m[r] = ja
    return m


# ---------------------------------------------------------------- 作品简介 context.md
CONTEXT_FILE = "context.md"
CONTEXT_MAX = 3000  # 进提示词的最大字数：每段校对请求都带一份，太长会明显加钱
_SERIES = re.compile(r"^\s*(?:series|系列)\s*[:：]\s*(.*?)\s*$", re.I)
SERIES_SCAN = 5     # 只在前几行里找 series: 行


def read_context(work: str) -> tuple[str, str | None]:
    """<work>/context.md → (正文, 系列名)。文件不存在返回 ("", None)。

    前 SERIES_SCAN 行里的 `series: 名字`（或 `系列：名字`）取作系列名，这一行不进正文。正文不截断（截断在 proofread 做）。"""
    p = os.path.join(work, CONTEXT_FILE)
    if not os.path.isfile(p):
        return "", None
    with open(p, encoding="utf-8-sig", errors="replace") as f:
        lines = f.read().splitlines()
    series = None
    for k, ln in enumerate(lines[:SERIES_SCAN]):
        m = _SERIES.match(ln)
        if m:
            raw_s = m.group(1).strip()
            series = _check_series(raw_s) if raw_s else None
            del lines[k]
            break
    return "\n".join(lines).strip(), series


# ---------------------------------------------------------------- 词表候选（koelrc glossary）
PROPOSE_FILE = "glossary.propose.md"
_KATA = re.compile(r"[ァ-ヺ][ァ-ヺー]+")
_QUOTED = re.compile(r"[『「]([^『』「」\n]{1,15})[』」]")
_HONOR = re.compile(r"(?<![ァ-ヺー一-龯々])([ァ-ヺー]{2,8}|[一-龯々]{1,4})(さん|ちゃん|くん|君|様|さま|先輩|先生|殿)")
_PUNCT = re.compile(r"[。、！？!?…\s]")
# 通用停用词：常见的片假名功能词、感叹词和拟声词，以及称谓前常见的普通名词。不放任何具体作品的词。
STOP = frozenset("""
ハイ イイエ ウン ネエ ネェ ナニ ナンデ ソウ ホント ホントウ ダメ イヤ ヤダ オイ マア ヨシ エエ アア ハア ハァ
フフ ウフフ アハハ エヘヘ イヒヒ クスクス ドキドキ ワクワク ニコニコ ゾクゾク ジロジロ キラキラ フワフワ
モット チョット ゼンゼン スゴイ スゴク カワイイ ゴメン ゴメンネ アリガトウ オネガイ ダイジョウブ
""".split())
_STOP_STEM = frozenset("兄 姉 妹 弟 母 父 爺 婆 皆 奥 嬢 坊 王 神 客 先 お".split())
CTX_SNIPPETS, ASR_TOP, ASR_MIN = 2, 25, 3
_Q = "『』「」里的词"


def _noise(w: str) -> bool:
    """停用词、纯长音/促音、同一两拍的重复（ドキドキ、フフフ）。"""
    core = w.strip("ー")
    return (w in STOP or len(core) < 2 or not core.strip("ッァィゥェォャュョ")
            or re.fullmatch(r"(.{1,2}?)\1+ー?", w) is not None)


def _snip(text: str, w: str, width: int = 18) -> str:
    i = text.find(w)
    a, b = max(0, i - width), i + len(w) + width
    return ("…" if a else "") + text[a:b].replace("\n", " ").strip() + ("…" if b < len(text) else "")


def context_candidates(text: str) -> dict[str, dict]:
    """从 context.md 正文抽候选专名：『』「」里的短词、带称谓后缀的词、出现两次以上的片假名词。

    返回 {词: {"why": 来由, "n": 在正文里的出现次数, "ctx": [上下文片段]}}，按首次出现的顺序。"""
    out: dict[str, dict] = {}

    def add(w: str, why: str) -> None:
        w = w.strip()
        if not w or w in out or (_noise(w) and why != _Q):
            return
        lines = [l for l in text.splitlines() if w in l]
        out[w] = {"why": why, "n": text.count(w), "ctx": [_snip(l, w) for l in lines[:CTX_SNIPPETS]]}

    for m in _QUOTED.finditer(text):
        if not _PUNCT.search(m.group(1)):
            add(m.group(1), _Q)
    for m in _HONOR.finditer(text):
        if m.group(1) not in _STOP_STEM:
            add(m.group(1), f"称谓「{m.group(2)}」")
    kc: dict[str, int] = {}
    for w in _KATA.findall(text):
        kc[w] = kc.get(w, 0) + 1
    for w, n in kc.items():
        if n >= 2:
            add(w, "片假名，出现 ≥2 次")
    return out


def asr_texts(work: str) -> list[str]:
    """该作品所有轨的 ASR 结果（每轨取最新的一份 20_asr.*.json），每段一条文本。"""
    import glob
    import json
    out = []
    for tdir in sorted(glob.glob(os.path.join(glob.escape(work), "tracks", "*"))):
        docs = sorted(glob.glob(os.path.join(glob.escape(tdir), "20_asr.*.json")), key=os.path.getmtime)
        if not docs:
            continue
        with open(docs[-1], encoding="utf-8") as f:
            out += [s.get("text") or "" for s in (json.load(f) or {}).get("segments") or []]
    return out


def propose(work: str) -> dict:
    """生成 <work>/glossary.propose.md（不联网）。返回 {"path", "context", "asr", "has_context", "asr_lines"}。"""
    ctx_text, _ = read_context(work)
    have = read_tsv(os.path.join(work, "glossary.tsv"))
    segs = asr_texts(work)
    asr_all = "\n".join(segs)
    cands = {w: c for w, c in context_candidates(ctx_text).items() if w not in have}
    kc: dict[str, int] = {}
    for w in _KATA.findall(asr_all):
        kc[w] = kc.get(w, 0) + 1
    hot = sorted(((w, n) for w, n in kc.items() if n >= ASR_MIN and w not in cands and w not in have
                  and not _noise(w)), key=lambda x: (-x[1], x[0]))[:ASR_TOP]

    def asr_ctx(w: str) -> list[str]:
        seen = list(dict.fromkeys(s for s in segs if w in s))
        return [_snip(s, w) for s in seen[:CTX_SNIPPETS]]

    tsv = os.path.join(work, "glossary.tsv")
    L = ["# 词表候选（koelrc glossary 生成，每次运行会重写本文件）", "",
         "工具只负责列候选，哪些是真专名、中文怎么译，要人或 agent 判断。下一步：", "",
         "1. 逐条看下面的候选，挑出作品里的专名（人名、地名、组织、招式、作品特有的词），想好中文译法；"
         "普通词、拟声词、识别错的碎片不要。",
         f"2. 把要的条目写进 `{tsv}`（UTF-8，没有就新建），每行一条，列之间用 Tab 分隔：",
         "   `原文<Tab>译文<Tab>备注<Tab>kind<Tab>source<Tab>常见误识写法`",
         "   只有前两列必填。kind 可写 name（主要角色）、name-minor（次要角色）、place、term、cv（声优，保留原文）；"
         "source 写 work；常见误识写法用 | 分隔（识别器把这个词写成的别的样子，下面的上下文里常能看到）。",
         f"3. 重跑 `koelrc run --work \"{work}\"`（之前用 --until asr 停下的直接重跑即可）。词表会进识别提示词，"
         "改了词表会重新识别（本地运行，不花钱）；已经校对过的轨，词表变了也会重新校对（会重新调用云端模型、重新花钱）。",
         "", "已经在 glossary.tsv 里的词不会再列出来。", ""]
    if not ctx_text and not segs:
        L += ["（没有可用的材料：工作目录里既没有 context.md，也还没有识别结果。"
              f"先运行 `koelrc run --work \"{work}\" --until asr`，或者先写 context.md。）", ""]
    L += [f"## 来自 context.md（{len(cands)} 个）", ""]
    if not ctx_text:
        L += ["（没有 context.md）", ""]
    for w, c in cands.items():
        n_asr = asr_all.count(w)
        L.append(f"- `{w}`：简介里 {c['n']} 次，识别结果里 {n_asr} 次；{c['why']}")
        L += [f"    - 简介：{s}" for s in c["ctx"]] + [f"    - 识别：{s}" for s in asr_ctx(w)]
    L += ["", f"## 识别结果里的高频片假名词（出现 ≥{ASR_MIN} 次，前 {ASR_TOP} 个；{len(hot)} 个）", ""]
    if not segs:
        L += ["（还没有识别结果）", ""]
    for w, n in hot:
        L.append(f"- `{w}`：识别结果里 {n} 次")
        L += [f"    - {s}" for s in asr_ctx(w)]
    path = os.path.join(work, PROPOSE_FILE)
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(L).rstrip() + "\n")
    return {"path": path, "context": len(cands), "asr": len(hot), "has_context": bool(ctx_text),
            "asr_lines": len(segs)}
