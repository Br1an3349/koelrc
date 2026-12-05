"""后处理规则（docs/ARCHITECTURE.md）。当前实现 R0 / R1 / R3 / R5 / R6；只标记和合并，不物理删除。"""
from __future__ import annotations

import os
import re
import unicodedata

HERE = os.path.dirname(os.path.abspath(__file__))
_KANA_KANJI = re.compile(r"[぀-ヿ㐀-鿿]")
_HANGUL = re.compile(r"[가-힯]")
_LATIN_RUN = re.compile(r"[A-Za-z]{8,}")
_COUNTDOWN = re.compile(r"(?:\d{1,3}[\s、。,.…・!！?？~〜ー-]*){1,12}")
_PUNCT = re.compile(r"[\s、。，,．.！!？?…・〜～ー\-「」『』（）()♡♪☆★]+")


def norm(s: str) -> str:
    return _PUNCT.sub("", unicodedata.normalize("NFKC", s)).lower()


# ---- 纯喘息/拟声行判定
_DECOR = re.compile(r"[♡♪♥❤〜～・●■□◆◇※×☆★…”“『』「」【】《》（）()\[\]{}<>]+")
_ONO = set("あいうえおかきくけこさしすせそたちつてとなにぬねのはひふへほまみむめもやゆよらりるれろわをん"
           "がぎぐげござじずぜぞだぢづでどばびぶべぼぱぴぷぺぽぁぃぅぇぉゃゅょっゎーんー")


def _onorm(s: str) -> str:
    s = unicodedata.normalize("NFKC", _DECOR.sub("", s))
    return re.sub(r"[\s.、。,!?！？]+", "", s)


# 呼吸音（母音、ん、っ、ー、は行、小写拗音）+ 日语常见拟声音节
_BREATH = set("あいうえおぁぃぅぇぉんっーはひふへほゃゅょ") | set("ちれろぺじくぷずぬ")


def is_onomatope(t: str) -> bool:
    """纯拟声/呼吸行：无汉字和片假名词、≤14 字、≥80% 的字属于呼吸/拟声音节，且带促音、长音、小写母音或叠字。
    仅要求「全是假名 + 有っー或叠字」会把「いつもこうやって」误判成拟声，所以换成音节占比判据。"""
    n = _onorm(t)
    if not n:
        return True
    if re.search(r"[一-鿿]|[ァ-ン]{2,}", n) or len(n) > 14:
        return False
    if not all(ch in _ONO or ch in _BREATH for ch in n):
        return False
    if sum(ch in _BREATH for ch in n) / len(n) < 0.8:
        return False
    return bool(re.search(r"[っーぁぃぅぇぉ]|(.{1,3})\1", n))  # 叠字或叠音节


def load_blacklist(path: str | None = None) -> list[str]:
    path = path or os.path.join(HERE, "blacklist.txt")
    with open(path, encoding="utf-8") as f:
        return [norm(l) for l in f if l.strip() and not l.startswith("#")]


_END = re.compile(r"[。！？!?…♡♪〜～]$")  # 不含长音「ー」：テー|マ 会被误当句末
_SOFT = re.compile(r"[、，,]$")
# 口语里常见的句末/接续点：在这些词之后断开，译文模型仍能把每行当成完整的意群来译
_PARTICLE = re.compile(r"(ね|よ|よね|わ|けど|けれど|から|ので|て|で|し|が|って|か)$")


def _len(ws: list) -> int:
    return len("".join(w[2] for w in ws).strip())


def _best_break(cur: list, min_chars: int) -> int:
    """cur 已超长：返回切点下标 i（cur[:i+1] 成一行）。优先级：标点 > 句末语气/接续助词 > 词间最长停顿。"""
    cands = [i for i in range(len(cur) - 1) if _len(cur[:i + 1]) >= min_chars]
    if not cands:
        return len(cur) - 2
    for pat in (_END, _SOFT, _PARTICLE):
        hit = [i for i in cands if pat.search(cur[i][2].strip())]
        if hit:
            return hit[-1]
    return max(cands, key=lambda i: (round(cur[i + 1][0] - cur[i][1], 2), i))


def split_segments(segments: list[dict], *, min_chars: int = 6, max_chars: int = 40,
                   gap_s: float = 0.8) -> list[dict]:
    """把长段按词级时间戳切成字幕行：句末标点且已够 min_chars、词间停顿 ≥ gap_s 时断开；
    超过 max_chars 时回溯到最合适的切点（_best_break），不在词中间硬切。
    whisper-ja 在 ≤25 s 的 chunk 上常常整块只出一段，且口语几乎不带标点；
    按长度硬切会切出「電／話」这类碎片，后续翻译容易把两行并成一行，导致行数校验失败。
    """
    out = []
    for s in segments:
        words = s.get("words") or []
        if len(s["text"]) <= max_chars or not words:
            out.append(s)
            continue

        def emit(ws: list) -> None:
            txt = "".join(w[2] for w in ws).strip()
            if txt:
                out.append({**s, "start": ws[0][0], "end": ws[-1][1], "text": txt, "words": list(ws),
                            "split_from": (s["start"], s["end"])})

        cur: list = []
        for k, w in enumerate(words):
            nxt = words[k + 1] if k + 1 < len(words) else None
            cur.append(w)
            if nxt is None:
                break
            n = _len(cur)
            if (n >= min_chars and _END.search(w[2].strip())) or nxt[0] - w[1] >= gap_s:
                emit(cur)
                cur = []
            elif n > max_chars:
                i = _best_break(cur, min_chars)
                emit(cur[:i + 1])
                cur = cur[i + 1:]
        if cur:
            emit(cur)
    return out


def clean(segments: list[dict], tid: str, blacklist: list[str] | None = None) -> list[dict]:
    # R2、R7 未实现；`is_onomatope` 目前没有被 `clean()` 调用。
    bl = blacklist if blacklist is not None else load_blacklist()
    segments = split_segments(segments)
    lines = []
    for i, s in enumerate(segments):
        ln = {"id": f"{tid}-{i:04d}", "start": s["start"], "end": s["end"], "ja": s["text"],
              "src": {"seg": i}, "flags": [], "drop": None}
        n = norm(s["text"])
        if not n:
            ln["drop"] = {"rule": "R0_empty"}
        elif any(b and (n == b or (len(b) >= 6 and b in n)) for b in bl):
            ln["drop"] = {"rule": "R1_blacklist", "detail": s["text"]}
        elif (s.get("avg_logprob") or 0) < -1.0 and (s.get("no_speech_prob") or 0) > 0.6:
            ln["drop"] = {"rule": "R5_low_conf",
                          "detail": f"logprob={s['avg_logprob']} no_speech={s['no_speech_prob']}"}
        elif _COUNTDOWN.fullmatch(unicodedata.normalize("NFKC", s["text"]).strip()):
            ln["flags"].append("countdown")      # 倒数读秒「10……9……」：纯数字也保留
        elif not _KANA_KANJI.search(s["text"]) or _HANGUL.search(s["text"]) or _LATIN_RUN.search(s["text"]):
            ln["drop"] = {"rule": "R6_non_japanese", "detail": s["text"]}
        lines.append(ln)
    _merge_adjacent_dups(lines)
    return lines


def _merge_adjacent_dups(lines: list[dict], min_run: int = 3) -> None:
    """R3：连续 ≥3 行规范化后完全相同 → 合并到第一行，时间取并集，其余行 drop。"""
    live = [l for l in lines if not l["drop"]]
    i = 0
    while i < len(live):
        j = i
        while j + 1 < len(live) and norm(live[j + 1]["ja"]) == norm(live[i]["ja"]):
            j += 1
        if j - i + 1 >= min_run:
            head = live[i]
            head["end"] = max(l["end"] for l in live[i:j + 1])
            head["merged_from"] = [l["id"] for l in live[i + 1:j + 1]]
            head["flags"].append("R3_merged")
            for l in live[i + 1:j + 1]:
                l["drop"] = {"rule": "R3_adjacent_dup", "detail": f"merged into {head['id']}"}
        i = j + 1


def review_md(title: str, lines: list[dict]) -> str:
    out = [f"# review: {title}", ""]
    by: dict[str, list[dict]] = {}
    for l in lines:
        if l["drop"]:
            by.setdefault(l["drop"]["rule"], []).append(l)
        for f in l["flags"]:
            by.setdefault(f, []).append(l)
    if not by:
        out.append("没有规则命中。")
    for rule, ls in sorted(by.items()):
        out.append(f"## {rule}（{len(ls)}）")
        for l in ls:
            d = (l["drop"] or {}).get("detail", "")
            out.append(f"- `{l['id']}` {l['start']:.2f}–{l['end']:.2f} {l['ja']}" + (f" — {d}" if d else ""))
        out.append("")
    return "\n".join(out)
