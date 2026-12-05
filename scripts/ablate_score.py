"""给 ablate_proofread.py 的结果打分：对台本算专名命中、表层/读音 CER、改动行数、改坏率。

用法：python -X utf8 scripts/ablate_score.py --work W --scripts DIR --runs OUT --terms TERMS.txt [--json OUT.json]

口径：
- 专名命中：terms 里每个词，台本出现 n 次，校对后日文里出现次数取 min(·, n)，所有轨相加。
- CER：evaluate.score（norm 后的表层；pykakasi 读音），按轨汇总编辑数再除以总参考长度（evaluate.pooled）。
- 改动行：校对结果带 proofread_changed 的行（只差标点不算）。校对失败的行按规则修正后的文本 ja 计。
- 改坏率（近似）：整轨 ASR 文本和台本做一次 Levenshtein 对齐，按对齐把台本切给每一行，
  得到每行的「参考片段」。ASR 行和参考片段编辑距离为 0 视为「ASR 本来对」；这些行里校对后距离 > 0 的算「改坏」。
  行边界处 ASR 漏掉的台本字不归任何一行。表层、读音两种口径都给。
"""
from __future__ import annotations

import argparse
import json
import os
import statistics as stt
import sys

from rapidfuzz.distance import Levenshtein

from koelrc import evaluate, stage
from koelrc.clean import norm


def ref_map(ref: str, hyp: str) -> tuple[list[int], list[int]]:
    """hyp 每个字 → 对齐到的台本区间 [lo[j], hi[j])。"""
    lo, hi = [0] * len(hyp), [0] * len(hyp)
    for tag, i1, i2, j1, j2 in Levenshtein.opcodes(ref, hyp):
        for j in range(j1, j2):
            if tag in ("equal", "replace"):
                i = i1 + (j - j1)
                lo[j], hi[j] = i, i + 1
            else:  # insert
                lo[j], hi[j] = i1, i1
    return lo, hi


def line_ref(ref: str, hyps: list[str]) -> list[str]:
    cat = "".join(hyps)
    lo, hi = ref_map(ref, cat)
    out, p = [], 0
    for h in hyps:
        if not h:
            out.append("")
            continue
        out.append(ref[lo[p]:max(hi[p + len(h) - 1], lo[p])])
        p += len(h)
    return out


def load_tracks(work: str, scripts: str) -> list[dict]:
    out = []
    for name in sorted(os.listdir(os.path.join(work, "tracks"))):
        key = evaluate.track_key(name)
        rp = os.path.join(scripts, f"{key}.txt")
        kd = stage.load(os.path.join(work, "tracks", name, "41_kana.json"))
        if not key or not os.path.isfile(rp) or not kd:
            continue
        ref = evaluate.script_text(rp)
        kl = kd["lines"]
        t = {"name": name, "ref": ref, "kl": kl}
        rs = norm(ref)
        rr = norm(evaluate.reading(rs))
        asr_s = [norm(l["asr"]) for l in kl]
        asr_r = [norm(evaluate.reading(x)) if x else "" for x in asr_s]
        t["seg_s"], t["seg_r"] = line_ref(rs, asr_s), line_ref(rr, asr_r)
        t["asr_s"], t["asr_r"] = asr_s, asr_r
        out.append(t)
    return out


def score_texts(tracks: list[dict], texts: dict[str, list[str]], terms: list[str], changed: dict | None = None,
                failed: int = 0) -> dict:
    rows, hits, nterm = [], 0, 0
    lines = asr_ok_s = broke_s = asr_ok_r = broke_r = better_s = worse_s = 0
    for t in tracks:
        hy = texts[t["name"]]
        rows.append(evaluate.score(t["ref"], "".join(hy)))
        cat = "".join(hy)
        for term in terms:
            n = t["ref"].count(term)
            if n:
                nterm += n
                hits += min(cat.count(term), n)
        for k, h in enumerate(hy):
            lines += 1
            hs = norm(h)
            hr = norm(evaluate.reading(hs)) if hs else ""
            d0s, d1s = Levenshtein.distance(t["seg_s"][k], t["asr_s"][k]), Levenshtein.distance(t["seg_s"][k], hs)
            d0r, d1r = Levenshtein.distance(t["seg_r"][k], t["asr_r"][k]), Levenshtein.distance(t["seg_r"][k], hr)
            if d0s == 0 and t["asr_s"][k]:
                asr_ok_s += 1
                broke_s += d1s > 0
            if d0r == 0 and t["asr_r"][k]:
                asr_ok_r += 1
                broke_r += d1r > 0
            better_s += d1s < d0s
            worse_s += d1s > d0s
    sf, rd = evaluate.pooled(rows, "surface"), evaluate.pooled(rows, "reading")
    return {"terms": hits, "terms_total": nterm, "surface_cer": round(sf["cer"], 5), "reading_cer": round(rd["cer"], 5),
            "changed": changed, "failed": failed, "lines": lines,
            "asr_ok_surface": asr_ok_s, "broken_surface": broke_s, "asr_ok_reading": asr_ok_r,
            "broken_reading": broke_r, "lines_better_surface": better_s, "lines_worse_surface": worse_s}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True)
    ap.add_argument("--scripts", required=True)
    ap.add_argument("--runs", required=True)
    ap.add_argument("--terms", required=True)
    ap.add_argument("--json")
    a = ap.parse_args()
    terms = [x.strip() for x in open(a.terms, encoding="utf-8") if x.strip() and not x.startswith("#")]
    tracks = load_tracks(a.work, a.scripts)
    res = {"baseline": {}}
    res["baseline"]["asr"] = score_texts(tracks, {t["name"]: [l["asr"] for l in t["kl"]] for t in tracks}, terms)
    res["baseline"]["rule"] = score_texts(tracks, {t["name"]: [l["ja"] for l in t["kl"]] for t in tracks}, terms)
    for v in sorted(os.listdir(a.runs)):
        vd = os.path.join(a.runs, v)
        if not os.path.isdir(vd) or v.startswith("_"):
            continue
        res[v] = {}
        for r in sorted(os.listdir(vd)):
            rd = os.path.join(vd, r)
            if not all(os.path.isfile(os.path.join(rd, f"{t['name']}.json")) for t in tracks):
                continue
            texts, changed, failed = {}, 0, 0
            for t in tracks:
                pd = json.load(open(os.path.join(rd, f"{t['name']}.json"), encoding="utf-8"))
                m = {x["id"]: x for x in pd["lines"]}
                texts[t["name"]] = [(m.get(l["id"]) or {}).get("ja") or l["ja"] for l in t["kl"]]
                changed += sum("proofread_changed" in x["flags"] for x in pd["lines"])
                failed += sum(("proofread_failed" in x["flags"]) or ("proofread_refused" in x["flags"])
                              for x in pd["lines"])
            s = score_texts(tracks, texts, terms, changed, failed)
            up = os.path.join(rd, "usage.json")
            if os.path.isfile(up):
                u = json.load(open(up, encoding="utf-8"))
                usd = [x.get("usd") for x in u["usage"].values()]  # 配置里没填 price 时没有这一项
                s["usd"] = round(sum(usd), 4) if usd and all(v is not None for v in usd) else None
            res[v][r] = s
    keys = ["terms", "surface_cer", "reading_cer", "changed", "failed", "broken_surface", "broken_reading",
            "lines_better_surface", "lines_worse_surface", "usd"]
    print("| 组 | n | " + " | ".join(keys) + " |\n|---|---|" + "---|" * len(keys))
    for v, runs in res.items():
        if v == "baseline":
            for b, s in runs.items():
                print(f"| {b} | 1 | " + " | ".join(str(s.get(k, "")) for k in keys) + " |")
            continue
        if not runs:
            continue
        cells = []
        for k in keys:
            xs = [s[k] for s in runs.values() if s.get(k) is not None]
            if not xs:
                cells.append("")
                continue
            m = stt.mean(xs)
            f = (lambda x: f"{x:.2%}") if "cer" in k else (lambda x: f"{x:.1f}" if isinstance(x, float) else str(x))
            f = (lambda x: f"{x:.3f}") if k == "usd" else f
            cells.append(f"{f(m)} [{f(min(xs))}–{f(max(xs))}]")
        print(f"| {v} | {len(runs)} | " + " | ".join(cells) + " |")
    b = res["baseline"]["asr"]
    print(f"\nASR 本来对的行：表层 {b['asr_ok_surface']} / 读音 {b['asr_ok_reading']}，总行数 {b['lines']}，"
          f"台本专名 {b['terms_total']} 处")
    if a.json:
        json.dump(res, open(a.json, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
