"""词级置信度能否预测 ASR 错误：对照台本，看低概率词落在错误位置的比例，和随机（总体错误率）比。

做法：每轨把送校对的行（41_kana 的行，对应 40_lines 里没被丢的行）按词展开，norm 后逐字拼成 hyp，
和 norm 后的台本做一次 Levenshtein 对齐。hyp 里落在 replace / insert 操作上的字算错字；
一个词只要有一个错字就算「错词」。只剩标点、norm 后为空的词不计。
行级：一行和它对齐到的台本片段（按 ablate_score 的切法）读音不一致算「错行」，用行内最低词概率预测。

用法：python -X utf8 scripts/asr_conf_vs_script.py --work W --scripts DIR --tag whisper-ja-b+asmr.prob [--json OUT]
"""
from __future__ import annotations

import argparse
import json
import os
import sys

from rapidfuzz.distance import Levenshtein

from koelrc import clean, evaluate, stage
from koelrc.clean import norm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ablate_score import line_ref  # noqa: E402


def auc(pos: list[float], neg: list[float]) -> float:
    """P(错的概率 < 对的概率)，平局算一半（Mann-Whitney）。"""
    allv = sorted([(v, 1) for v in pos] + [(v, 0) for v in neg])
    rank, i, rsum = 0, 0, 0.0
    while i < len(allv):
        j = i
        while j < len(allv) and allv[j][0] == allv[i][0]:
            j += 1
        r = (rank + 1 + rank + (j - i)) / 2
        rsum += r * sum(1 for k in range(i, j) if allv[k][1] == 0)  # neg 排名和
        rank += j - i
        i = j
    n1, n0 = len(pos), len(neg)
    u0 = rsum - n0 * (n0 + 1) / 2  # neg 比 pos 大的对数
    return u0 / max(n1 * n0, 1)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True)
    ap.add_argument("--scripts", required=True)
    ap.add_argument("--tag", default="whisper-ja-b+asmr.prob")
    ap.add_argument("--json")
    a = ap.parse_args()
    toks = []   # (prob, err, err_type, track)
    lines = []  # (minprob, reading_err)
    for name in sorted(os.listdir(os.path.join(a.work, "tracks"))):
        tdir = os.path.join(a.work, "tracks", name)
        rp = os.path.join(a.scripts, f"{evaluate.track_key(name)}.txt")
        adoc = stage.load(os.path.join(tdir, f"20_asr.{a.tag}.json"))
        ldoc = stage.load(os.path.join(tdir, "40_lines.json"))
        kd = stage.load(os.path.join(tdir, "41_kana.json"))
        if not (os.path.isfile(rp) and adoc and ldoc and kd):
            continue
        segs = clean.split_segments(adoc["segments"])
        byid = {l["id"]: l for l in ldoc["lines"]}
        ref = norm(evaluate.script_text(rp))
        hyp, owner, words = [], [], []
        line_words = []
        for kl in kd["lines"]:
            s = segs[byid[kl["id"]]["src"]["seg"]]
            ws = []
            for w in s["words"]:
                t = norm(w[2])
                if not t:
                    continue
                words.append(w)
                ws.append(len(words) - 1)
                for ch in t:
                    hyp.append(ch)
                    owner.append(len(words) - 1)
            line_words.append(ws)
        hyp_s = "".join(hyp)
        err = [""] * len(words)  # "" = 全部字都对上；否则记第一个出错的操作类型
        for tag, i1, i2, j1, j2 in Levenshtein.opcodes(ref, hyp_s):
            if tag == "equal":
                continue
            for j in range(j1, j2):
                err[owner[j]] = err[owner[j]] or tag
        for k, w in enumerate(words):
            toks.append((w[3], bool(err[k]), err[k] or "", name))
        # 行级：读音口径
        rr = norm(evaluate.reading(ref))
        asr_r = [norm(evaluate.reading(norm(l["asr"]))) if norm(l["asr"]) else "" for l in kd["lines"]]
        segr = line_ref(rr, asr_r)
        for k, ws in enumerate(line_words):
            if not ws or not asr_r[k]:
                continue
            lines.append((min(words[i][3] for i in ws), Levenshtein.distance(segr[k], asr_r[k]) > 0))
    n = len(toks)
    base = sum(e for _, e, _, _ in toks) / n
    out = {"tokens": n, "token_error_rate": round(base, 4),
           "error_types": {t: sum(1 for x in toks if x[2] == t) for t in ("replace", "insert")},
           "auc_token": round(auc([p for p, e, _, _ in toks if e], [p for p, e, _, _ in toks if not e]), 4),
           "auc_token_replace_only": round(auc([p for p, e, t, _ in toks if t == "replace"],
                                               [p for p, e, _, _ in toks if not e]), 4),
           "thresholds": []}
    for thr in (0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.7):
        low = [e for p, e, _, _ in toks if p < thr]
        nerr = sum(e for _, e, _, _ in toks)
        out["thresholds"].append({"thr": thr, "share_low": round(len(low) / n, 4),
                                  "precision": round(sum(low) / max(len(low), 1), 4),
                                  "lift": round(sum(low) / max(len(low), 1) / base, 2),
                                  "recall": round(sum(low) / max(nerr, 1), 4)})
    lb = sum(e for _, e in lines) / len(lines)
    out["lines"] = {"n": len(lines), "reading_error_rate": round(lb, 4),
                    "auc_minprob": round(auc([p for p, e in lines if e], [p for p, e in lines if not e]), 4),
                    "thresholds": [{"thr": t, "share_low": round(sum(1 for p, _ in lines if p < t) / len(lines), 4),
                                    "precision": round(sum(1 for p, e in lines if p < t and e) /
                                                       max(sum(1 for p, _ in lines if p < t), 1), 4)}
                                   for t in (0.1, 0.2, 0.3, 0.5)]}
    print(json.dumps(out, ensure_ascii=False, indent=1))
    if a.json:
        json.dump(out, open(a.json, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
