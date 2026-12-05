"""测 OpenAI 兼容服务（llama-server）每请求 reasoning_effort 档位对思考长度的影响。

python -X utf8 scripts/effort_sweep.py run   --prompts P.json --out DIR [--levels low,high,xhigh] [--reps 3]
python -X utf8 scripts/effort_sweep.py probe --out DIR      # 每个候选档位发一次极短请求，看服务端接不接受
python -X utf8 scripts/effort_sweep.py summary --out DIR

P.json：{名字: {"system", "user", 可选 "targets": [行号], "asr": [原文]}}。带 targets 的按 koelrc 校对输出解析并检查行号、
统计改动行数。思考/正文 token 数用服务端 /tokenize 对 reasoning_content / content 重新计数（口径：模型自己的分词器）。
seed 两种：fixed（每次同一 seed）和 random（不传 seed，服务端随机）。顺序按 rep → seed → prompt → level 交错，
避免档位和时间段混在一起。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import statistics as st
import sys
import time

import httpx

from koelrc import proofread as P

CANDIDATES = ["(none)", "off", "minimal", "low", "medium", "high", "xhigh", "max"]


def body_for(model, system, user, level, max_tokens, seed):
    b = {"model": model, "max_tokens": max_tokens, "temperature": 1.0, "top_p": 0.95, "top_k": 20, "min_p": 0.0,
         "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}
    if level == "off":
        b["chat_template_kwargs"] = {"enable_thinking": False, "reasoning_effort": "off"}
    elif level != "(none)":
        b["reasoning_effort"] = level
    if seed is not None:
        b["seed"] = seed
    return b


def ntok(c, base, text):
    if not text:
        return 0
    return len(c.post(f"{base}/tokenize", json={"content": text}).json()["tokens"])


def one(c, a, name, pr, level, seed, max_tokens):
    t0 = time.time()
    r = c.post(f"{a.base}/v1/chat/completions", json=body_for(a.model, pr["system"], pr["user"], level, max_tokens, seed))
    row = {"prompt": name, "level": level, "seed": seed, "status": r.status_code, "t": round(time.time() - t0, 2)}
    if r.status_code != 200:
        row["error"] = r.text[:300]
        return row
    d = r.json()
    ch = d["choices"][0]
    msg = ch.get("message") or {}
    rc, ct = msg.get("reasoning_content") or "", msg.get("content") or ""
    u = d.get("usage") or {}
    row.update(finish=ch.get("finish_reason"), completion_tokens=u.get("completion_tokens"),
               prompt_tokens=u.get("prompt_tokens"), reasoning_tokens=ntok(c, a.base, rc),
               content_tokens=ntok(c, a.base, ct), reasoning_chars=len(rc), content_chars=len(ct),
               reasoning_sha=hashlib.sha1(rc.encode()).hexdigest()[:10], content_sha=hashlib.sha1(ct.encode()).hexdigest()[:10],
               decode_tps=(d.get("timings") or {}).get("predicted_per_second"))
    if "targets" in pr:
        try:
            out = P.parse(ct)
            err = P.check(out, pr["targets"])
        except Exception as e:  # noqa: BLE001
            out, err = None, f"{type(e).__name__}: {e}"[:120]
        row["parse_err"] = err
        if not err:
            row["changed"] = sum(P._core(o["ja"]) != P._core(x) for o, x in zip(out, pr["asr"]))
    else:
        row["tail"] = ct.strip().splitlines()[-1][:80] if ct.strip() else ""
    return row


def append(path, row):
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(json.dumps({k: row.get(k) for k in ("prompt", "level", "seed", "status", "finish", "reasoning_tokens",
                                                "content_tokens", "t", "parse_err", "changed")}, ensure_ascii=False),
          flush=True)


def cmd_probe(a):
    os.makedirs(a.out, exist_ok=True)
    pr = {"system": "Answer briefly.", "user": "What is 17*23? Answer with the number only."}
    with httpx.Client(timeout=600) as c:
        for lv in CANDIDATES:
            append(os.path.join(a.out, "probe.jsonl"), one(c, a, "probe", pr, lv, 1, 1024))


def cmd_run(a):
    os.makedirs(a.out, exist_ok=True)
    prompts = json.load(open(a.prompts, encoding="utf-8"))
    levels = a.levels.split(",")
    with httpx.Client(timeout=1800) as c:
        for rep in range(a.reps):
            for smode in ("fixed", "random"):
                for name, pr in prompts.items():
                    for lv in levels:
                        row = one(c, a, name, pr, lv, a.seed if smode == "fixed" else None, a.max_tokens)
                        row.update(rep=rep, seed_mode=smode)
                        append(os.path.join(a.out, "runs.jsonl"), row)


def cmd_summary(a):
    rows = [json.loads(x) for x in open(os.path.join(a.out, "runs.jsonl"), encoding="utf-8")]
    rows = [r for r in rows if r["status"] == 200]
    levels = list(dict.fromkeys(r["level"] for r in rows))
    print("| prompt | seed | level | n | reasoning_tokens 均值 [min–max] | sd | content_tokens 均值 | 耗时 s 均值 | "
          "撞上限 | 解析失败 | 改动行 | 同 seed 结果一致 |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for name in dict.fromkeys(r["prompt"] for r in rows):
        for sm in ("fixed", "random"):
            for lv in levels:
                g = [r for r in rows if r["prompt"] == name and r["seed_mode"] == sm and r["level"] == lv]
                if not g:
                    continue
                rt = [r["reasoning_tokens"] for r in g]
                ct = [r["content_tokens"] for r in g]
                cap = sum(r["finish"] == "length" for r in g)
                pe = sum(bool(r.get("parse_err")) for r in g) if "parse_err" in g[0] else ""
                chg = ",".join(str(r.get("changed", "-")) for r in g) if "parse_err" in g[0] else \
                    " / ".join(r.get("tail", "")[:20] for r in g)
                same = len({(r["reasoning_sha"], r["content_sha"]) for r in g}) == 1 if sm == "fixed" else ""
                print(f"| {name} | {sm} | {lv} | {len(g)} | {st.mean(rt):.0f} [{min(rt)}–{max(rt)}] | "
                      f"{st.pstdev(rt):.0f} | {st.mean(ct):.0f} | {st.mean(r['t'] for r in g):.1f} | {cap} | {pe} | "
                      f"{chg} | {same} |")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "probe", "summary"])
    ap.add_argument("--base", default="http://127.0.0.1:8080", help="OpenAI 兼容服务地址（llama-server 默认端口 8080）")
    ap.add_argument("--model", default="local")
    ap.add_argument("--prompts")
    ap.add_argument("--out", required=True)
    ap.add_argument("--levels", default="low,high,xhigh")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--max-tokens", type=int, default=8000)
    a = ap.parse_args()
    {"run": cmd_run, "probe": cmd_probe, "summary": cmd_summary}[a.cmd](a)
    return 0


if __name__ == "__main__":
    sys.exit(main())
