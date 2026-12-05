"""校对阶段消融：同一批 41_kana 行，按开关组合重复跑云端校对，每次结果单独落盘。

只用主后端（fallback=False），失败就记失败；不给台本。每轮的 token 用量写进 usage.json。

用法（作品目录是 koelrc 的工作目录布局：<work>/tracks/<轨>/41_kana.json）：
  python -X utf8 scripts/ablate_proofread.py --work W --out OUT --variant A --repeats 3 [--no-kana]
      [--low-asr-tag whisper-ja-b+asmr --low-thr 0.5] [--only-keys DIR]

后端：默认用 koelrc 配置文件（KOELRC_CONFIG 等，查找顺序见 koelrc/config.py）里 chain 的第一个，--backend 名字 指定别的。
  配置里的 hints_file（领域提示）照常生效。
--low-*：从 <轨>/20_asr.<tag>.json 的词级概率给每行生成 `low` 标注（低置信字词用 ⟨⟩ 括起）（需要 ASR 已带 probability）。
--only-keys DIR：只跑 DIR 里有 <轨号>.txt 的轨（评测只算有台本的轨，省钱）。
--output full|changed、--prompt-cache：校对输出格式和缓存标记（见 koelrc/proofread.py 的 options）；不给就取配置。
--oai-base URL：不用配置文件，临时造一个 OpenAI 协议后端（如本地 llama-server），写成 <OUT>/<variant>/_ablate.toml
  再经 KOELRC_CONFIG 交给 koelrc。配合 --oai-model、--think off|low|high（off 同时发 enable_thinking=false 和
  reasoning_effort=off，llama-server 带 --reasoning-effort 启动时只发一个会 500）、--json-schema、--max-tokens、
  --system-extra FILE（追加到 system 末尾的文字：就是配置的 hints_file）。采样参数用 Qwen 官方推荐档，经 extra_body 发送。
  每轮开跑前、跑完后各查一次服务端实际加载的模型（/props、/v1/models），记进 config.json 的
  server_before/server_after；--expect-model SUBSTR 给定时，模型路径不含它或前后不一致就判这一轮作废
  （config.json 里 valid=false）并以退出码 3 停下。
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

from koelrc import clean, config as C, evaluate, glossary, pipeline, proofread as P, stage


def line_words(tdir: str, tag: str) -> dict[str, list]:
    """行 id → 该行的词级条目。40_lines 的 src.seg 是 split_segments 之后的下标，这里重做一遍切分来取回 words。"""
    adoc = stage.load(os.path.join(tdir, f"20_asr.{tag}.json"))
    ldoc = stage.load(os.path.join(tdir, "40_lines.json"))
    segs = clean.split_segments(adoc["segments"])
    out = {}
    for l in ldoc["lines"]:
        s = segs[l["src"]["seg"]]
        if s["text"] != l["ja"]:
            raise RuntimeError(f"{l['id']}: split text mismatch, ASR cache and 40_lines disagree")
        out[l["id"]] = s.get("words") or []
    return out


def _toml(v) -> str:
    """够用的 TOML 值序列化（字符串、布尔、数字、表）。"""
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, (int, float)):
        return repr(v)
    if isinstance(v, dict):
        return "{ " + ", ".join(f"{k} = {_toml(x)}" for k, x in v.items()) + " }"
    return json.dumps(str(v), ensure_ascii=False)


def oai_config(path: str, a) -> None:
    """--oai-base：写一个只有一个 openai 协议后端的临时配置文件，并让 koelrc 用它。"""
    if a.think == "off":
        extra = {"chat_template_kwargs": {"enable_thinking": False, "reasoning_effort": "off"},
                 "temperature": 0.7, "top_p": 0.8, "top_k": 20, "min_p": 0.0}
    else:
        extra = {"temperature": 1.0, "top_p": 0.95, "top_k": 20, "min_p": 0.0}
    be = {"protocol": "openai", "model": a.oai_model, "base_url": a.oai_base.rstrip("/") + "/v1",
          "max_tokens": a.max_tokens, "json_schema": a.json_schema, "extra_body": extra}
    if a.think != "off":
        be["effort"] = a.think
    lines = ["[proofread]", 'chain = ["oai"]']
    if a.system_extra:
        lines.append(f"hints_file = {_toml(os.path.abspath(a.system_extra))}")
    lines += ["", "[backend.oai]"] + [f"{k} = {_toml(v)}" for k, v in be.items()]
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    os.environ[C.ENV] = path


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--work", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--variant", required=True)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--start", type=int, default=1, help="第一轮的编号（续跑用）")
    ap.add_argument("--no-kana", action="store_true")
    ap.add_argument("--low-asr-tag")
    ap.add_argument("--low-thr", type=float, default=0.5)
    ap.add_argument("--only-keys")
    ap.add_argument("--backend", default=None, help="配置文件里的后端名（默认 chain 的第一个）；给了 --oai-base 时忽略")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--oai-base", help="OpenAI 兼容服务的根地址（不带 /v1），例如本机 llama-server")
    ap.add_argument("--oai-model", default="local")
    ap.add_argument("--think", default="off")
    ap.add_argument("--json-schema", action="store_true")
    ap.add_argument("--system-extra", help="追加到 system 末尾的文字文件（只配合 --oai-base；用配置里的后端时写进 hints_file）")
    ap.add_argument("--max-tokens", type=int, default=16000)
    ap.add_argument("--expect-model")
    ap.add_argument("--output", choices=list(P.OUTPUTS))
    ap.add_argument("--prompt-cache", action="store_true", default=None)
    a = ap.parse_args()

    if a.system_extra and not a.oai_base:
        ap.error("--system-extra 只能配合 --oai-base；用配置里的后端时，把文件写进配置 [proofread] 的 hints_file")
    if a.oai_base:
        oai_config(os.path.join(os.path.abspath(a.out), a.variant, "_ablate.toml"), a)
        a.backend = "oai"
    bk = P.chain(a.backend)[0]  # 配置有问题在这里就报 ConfigError
    a.backend = bk.name
    gl = glossary.load(os.path.join(a.work, "glossary.tsv"), series=pipeline._series(a.work))
    ctx = P.work_context(a.work, gl, None)
    tracks = []
    for name in sorted(os.listdir(os.path.join(a.work, "tracks"))):
        tdir = os.path.join(a.work, "tracks", name)
        kd = stage.load(os.path.join(tdir, "41_kana.json"))
        if not kd:
            continue
        if a.only_keys and not os.path.isfile(os.path.join(a.only_keys, f"{evaluate.track_key(name)}.txt")):
            continue
        lines = kd["lines"]
        if a.low_asr_tag:
            lw = line_words(tdir, a.low_asr_tag)
            lines = [dict(l, low=P.low_mark(lw[l["id"]], a.low_thr)) for l in lines]
        tracks.append((name, lines))
    low = bool(a.low_asr_tag)
    output, cache = P.options(a.output, a.prompt_cache)
    cfg = {"variant": a.variant, "kana": not a.no_kana, "low": low, "low_thr": a.low_thr if low else None,
           "backend": a.backend, "protocol": bk.conf.protocol, "model": bk.model, "effort": bk.effort,
           "output": output, "prompt_cache": cache,
           "system": P.system_for(not a.no_kana, low, output), "tracks": [n for n, _ in tracks]}
    if a.oai_base:
        cfg.update(oai_base=a.oai_base, think=a.think, json_schema=a.json_schema, max_tokens=a.max_tokens,
                   system_extra=a.system_extra or None, workers=a.workers)

    def server_info() -> dict:
        import httpx
        info = {"at": time.strftime("%Y-%m-%dT%H:%M:%S")}
        try:
            pr = httpx.get(a.oai_base.rstrip("/") + "/props", timeout=30).json()
            info.update(model_path=pr.get("model_path"), alias=pr.get("model_alias"), build=pr.get("build_info"),
                        n_ctx=(pr.get("default_generation_settings") or {}).get("n_ctx"),
                        total_slots=pr.get("total_slots"))
        except Exception as e:  # noqa: BLE001
            info["props_error"] = repr(e)[:200]
        try:
            info["models"] = [m.get("id") for m in httpx.get(a.oai_base.rstrip("/") + "/v1/models", timeout=30).json()["data"]]
        except Exception as e:  # noqa: BLE001
            info["models_error"] = repr(e)[:200]
        return info

    def server_ok(info: dict) -> bool:
        return bool(info.get("model_path")) and (not a.expect_model or a.expect_model in info["model_path"])

    def save_cfg(rdir: str, c: dict) -> None:
        with open(os.path.join(rdir, "config.json"), "w", encoding="utf-8") as f:
            json.dump(c, f, ensure_ascii=False, indent=1)

    for r in range(a.start, a.start + a.repeats):
        rdir = os.path.join(a.out, a.variant, f"r{r}")
        os.makedirs(rdir, exist_ok=True)
        rcfg = dict(cfg)
        if a.oai_base:
            rcfg["server_before"] = server_info()
            if not server_ok(rcfg["server_before"]):
                rcfg["valid"] = False
                save_cfg(rdir, rcfg)
                print(f"[{a.variant} r{r}] server check failed before run: {rcfg['server_before']}", file=sys.stderr)
                return 3
        save_cfg(rdir, rcfg)
        u0 = copy.deepcopy(P.USAGE)
        t0 = time.time()

        def one(nt):
            name, lines = nt
            p = os.path.join(rdir, f"{name}.json")
            if os.path.isfile(p):
                with open(p, encoding="utf-8") as f:
                    return name, json.load(f)["stats"]
            res, meta = P.proofread_track(lines, track=name, ctx=ctx, gl=gl, primary=a.backend,
                                          kana=not a.no_kana, low=low, fallback=False, output=output, cache=cache)
            with open(p, "w", encoding="utf-8") as f:
                json.dump({"lines": res, **meta}, f, ensure_ascii=False, indent=1)
            return name, meta["stats"]
        with ThreadPoolExecutor(max_workers=a.workers) as ex:
            for name, st in ex.map(one, tracks):
                print(f"[{a.variant} r{r}] {name}: {st}", file=sys.stderr, flush=True)
        du = {k: {f: v[f] - u0.get(k, {}).get(f, 0) for f in v} for k, v in P.USAGE.items()}
        du = {k: v for k, v in du.items() if v["calls"]}
        cost = P.usage_cost(du)
        with open(os.path.join(rdir, "usage.json"), "w", encoding="utf-8") as f:
            json.dump({"usage": cost, "elapsed_s": round(time.time() - t0, 1)}, f, indent=1)
        print(f"[{a.variant} r{r}] usage {cost} {time.time() - t0:.0f}s", file=sys.stderr, flush=True)
        if a.oai_base:
            rcfg["server_after"] = server_info()
            keys = ("model_path", "alias", "build", "n_ctx")
            rcfg["valid"] = server_ok(rcfg["server_after"]) and all(
                rcfg["server_before"].get(k) == rcfg["server_after"].get(k) for k in keys)
            save_cfg(rdir, rcfg)
            if not rcfg["valid"]:
                print(f"[{a.variant} r{r}] server changed during run: {rcfg['server_after']}", file=sys.stderr)
                return 3
    return 0


if __name__ == "__main__":
    sys.exit(main())
