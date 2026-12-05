"""按已有 ASR 缓存的参数重跑 ASR（带词级概率），同时采样 GPU 显存和耗时。

对每条 <work>/tracks/<轨>/20_asr.<tag>.json：用缓存里记录的 engine / vad / initial_prompt，
在 --audio-root 下按文件名找音频，跑 asr-worker 子进程，结果写到同目录 20_asr.<tag>.prob.json，
并和缓存比对分段文本是否一致。显存用 `nvidia-smi -lms` 采样整卡 memory.used（Windows WDDM 下
拿不到单进程显存），峰值减去启动前基线当作 ASR 进程占用的近似值。

用法：python -X utf8 scripts/asr_rerun_probe.py --work W --audio-root DIR --tag whisper-ja-b+asmr --out OUT.json
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import threading
import time

from koelrc import asr, stage


def sampler(stop: threading.Event, out: list[int]) -> None:
    p = subprocess.Popen(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits", "-lms", "200"],
                         stdout=subprocess.PIPE, text=True)
    try:
        for ln in p.stdout:
            if ln.strip().isdigit():
                out.append(int(ln.strip()))
            if stop.is_set():
                break
    finally:
        p.kill()


def gpu_used() -> int:
    r = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                       capture_output=True, text=True)
    return int(r.stdout.strip().splitlines()[0])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True)
    ap.add_argument("--audio-root", required=True)
    ap.add_argument("--tag", default="whisper-ja-b+asmr")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    audio = {}
    for root, _, files in os.walk(a.audio_root):
        for f in files:
            audio.setdefault(f, os.path.join(root, f))
    rows = []
    for name in sorted(os.listdir(os.path.join(a.work, "tracks"))):
        tdir = os.path.join(a.work, "tracks", name)
        old = stage.load(os.path.join(tdir, f"20_asr.{a.tag}.json"))
        if not old or old.get("audio") not in audio:
            continue
        prm = old["params"]
        src = audio[old["audio"]]
        same_inputs = stage.inputs_hash(stage.file_fingerprint(src), asr.params(prm["engine"], prm["initial_prompt"],
                                                                                 prm["vad"])) == old["inputs_hash"]
        dst = os.path.join(tdir, f"20_asr.{a.tag}.prob.json")
        time.sleep(2)
        base = gpu_used()
        samples: list[int] = []
        stop = threading.Event()
        th = threading.Thread(target=sampler, args=(stop, samples), daemon=True)
        th.start()
        t0 = time.time()
        res = asr.run_subprocess(src, dst + ".raw", prm["engine"], prm["initial_prompt"], prm["vad"])
        wall = time.time() - t0
        stop.set()
        th.join(timeout=5)
        os.remove(dst + ".raw")
        stage.write(dst, "asr", old["inputs_hash"], res, engine=prm["engine"], params=prm, audio=old["audio"])
        ot = [s["text"] for s in old["segments"]]
        nt = [s["text"] for s in res["segments"]]
        has_p = all(len(w) > 3 and w[3] is not None for s in res["segments"] for w in s["words"])
        row = {"track": name, "same_inputs_hash": same_inputs, "duration_s": res["duration"], "wall_s": round(wall, 1),
               "worker_elapsed_s": res["elapsed_s"], "gpu_base_mib": base, "gpu_peak_mib": max(samples or [base]),
               "gpu_delta_mib": max(samples or [base]) - base, "samples": len(samples),
               "segments_same": ot == nt, "n_old": len(ot), "n_new": len(nt), "all_words_have_prob": has_p}
        rows.append(row)
        print(json.dumps(row, ensure_ascii=False), file=sys.stderr, flush=True)
    json.dump(rows, open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
