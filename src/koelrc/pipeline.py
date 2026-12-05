"""主流水线：asr → clean → R10/R11 → kana → LLM proofread+translate (→ Sakura fallback) → export(LRC + 双语 SRT)。

数据布局：<work>\\tracks\\<音轨主名>\\{20_asr.*,40_lines,41_kana,45_proof.*,50_zh.*,60_final}.json，
<work>\\out\\<音频目录相对作品目录的路径>\\<音轨主名>.lrc / .srt，<work>\\review.md。
音频在音乐库里原地读取，不复制。
"""
from __future__ import annotations

import os
import re
import sys

from . import asr, clean, fixes, glossary, lrc, stage, translate
from .subs import Cue


def _log(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)


def fmt_srt_ts(t: float) -> str:
    ms = int(round(t * 1000))
    h, ms = divmod(ms, 3600000)
    m, ms = divmod(ms, 60000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def asr_stages(items: list[tuple[str, str]], engine: str, vad: str, prompt: str | None,
               force: bool = False) -> list[dict]:
    """items = [(音频, 轨目录)]：跑（或命中缓存）每轨的 ASR，返回和 items 对应的阶段文件内容。

    没命中缓存的轨放进同一个识别子进程（asr.run_many）：模型只加载一次，子进程退出即释放显存。
    每轨识别完立刻写阶段文件，所以中途失败时已完成的轨不受影响；全部做完后有失败的轨才抛 asr.AsrFailed
    （重跑时只补那几轨）。阶段文件和 inputs_hash 与逐轨识别时完全一样。"""
    tag = engine if vad == "builtin" else f"{engine}+{vad}"
    prm = asr.params(engine, prompt, vad)
    docs: list[dict | None] = []
    todo = []  # (下标, 音频, 阶段文件路径, inputs_hash)
    for n, (audio, tdir) in enumerate(items):
        p_asr = os.path.join(tdir, f"20_asr.{tag}.json")
        ih = stage.inputs_hash(stage.file_fingerprint(audio), prm)
        doc = None if force else stage.fresh(p_asr, ih)
        docs.append(doc)
        if doc is None:
            os.makedirs(tdir, exist_ok=True)
            todo.append((n, audio, p_asr, ih))
    if not todo:
        return docs
    _log(f"[asr {tag}] 识别 {len(todo)} 轨" + (f"（另有 {len(items) - len(todo)} 轨用缓存）" if len(todo) < len(items) else "")
         + "，模型只加载一次")

    def started(k: int) -> None:
        _log(f"[asr {tag} {k + 1}/{len(todo)}] {os.path.basename(todo[k][1])}")

    def done(k: int, res: dict) -> None:
        n, audio, p_asr, ih = todo[k]
        docs[n] = stage.write(p_asr, "asr", ih, res, engine=engine, params=prm, audio=os.path.basename(audio))
        os.remove(p_asr + ".raw")
        _log(f"  {len(res['segments'])} 段，音频 {res['duration']:.0f} s，识别用时 {res['elapsed_s']} s")

    got = asr.run_many([(a, p + ".raw") for _, a, p, _ in todo], engine, prompt, vad, on_start=started, on_done=done)
    bad = [(todo[k][1], err) for k, (_, err) in enumerate(got) if err]
    if bad:
        if len(bad) == len(todo) and len({e for _, e in bad}) == 1:  # 全部同一个原因（多半是加载模型就失败了）
            raise asr.AsrFailed(bad[0][1])
        msg = "\n\n".join(f"[{os.path.basename(a)}]\n{e}" for a, e in bad)
        raise asr.AsrFailed(f"本地识别失败：{len(todo)} 轨里有 {len(bad)} 轨没识别成功（其余的结果已保存，重跑只补这几轨）\n\n{msg}")
    return docs


def asr_stage(audio: str, tdir: str, engine: str, vad: str, prompt: str | None, force: bool = False) -> dict:
    """跑（或命中缓存）一轨的 ASR，返回阶段文件内容。多轨请用 asr_stages（模型只加载一次）。"""
    return asr_stages([(audio, tdir)], engine, vad, prompt, force)[0]


def probe_s(path: str) -> float | None:
    """容器里记的时长（秒），不解码；读不到返回 None。"""
    try:
        import av
        with av.open(path) as c:
            if c.duration:
                return c.duration / 1e6
            st = c.streams.audio[0]
            return float(st.duration * st.time_base) if st.duration else None
    except Exception:  # noqa: BLE001
        return None


DUP_TOL_S = 1.0


def dedupe(audios: list[str], tol: float = DUP_TOL_S) -> list[dict]:
    """同一作品的多个版本（有音效/无音效/全版本……）只识别翻译一次。

    判据：去掉变体标记后的音轨名相同（works.variant_key），在不同目录里，且时长差 ≤ tol 秒。
    时长对不上就当不同内容各跑各的；同名不同内容的轨（例：多个目录里都叫 free talk）
    用 `名字~2` 这样的轨目录分开缓存，不再互相覆盖。代表优先选无音效版（识别更准）。
    返回 [{"rep": 代表音频, "name": 轨目录名, "dups": [其余版本的音频]}]，顺序同输入。
    """
    from . import works
    groups: list[dict] = []
    used: set[str] = set()
    for a in audios:
        stem = os.path.splitext(os.path.basename(a))[0]
        # 标记去掉后可能剩空括号：「第2部（轻声水音版）」→「第2部()」，要和「第2部」算同名
        k = re.sub(r"[(\[【（［]\s*[)\]】）］]", "", works.variant_key(stem))
        d, folder = probe_s(a), os.path.dirname(a)
        hit = None
        for g in groups:
            if (g["k"] == k and d is not None and g["d"] is not None and abs(g["d"] - d) <= tol
                    and folder not in g["dirs"]):
                hit = g
                break
        if hit:
            hit["dirs"].add(folder)
            if works._NO_SE.search(folder) and not works._NO_SE.search(os.path.dirname(hit["rep"])):
                hit["dups"].append(hit["rep"])
                hit["rep"] = a
            else:
                hit["dups"].append(a)
            continue
        name, n = stem, 2
        while name in used:
            name, n = f"{stem}~{n}", n + 1
        used.add(name)
        groups.append({"k": k, "d": d, "rep": a, "name": name, "dups": [], "dirs": {folder}})
    return [{"rep": g["rep"], "name": g["name"], "dups": g["dups"]} for g in groups]


def _series(work: str) -> str | None:
    """作品所属系列名（<work>/context.md 前几行的 `series: 名字`），用于加载 glossary/series/<系列名>.tsv。"""
    return glossary.read_context(work)[1]


def read_script(path: str) -> str:
    """台本文件 → 交给校对模型的文本。5 列 TSV（序号、起、止、角色、台词）取台词列，否则整份原文照用。

    至少一半的非空行是 ≥5 列的 Tab 分隔行才算 TSV（容得下零星的表头/备注行，这些行丢掉）。"""
    with open(path, encoding="utf-8-sig", errors="replace") as f:
        raw = f.read()
    rows = [l.split("\t") for l in raw.splitlines() if l.strip()]
    tsv = [c for c in rows if len(c) >= 5]
    if tsv and len(tsv) * 2 >= len(rows):
        return "\n".join(c[4] for c in tsv).strip()
    return raw.strip()


def track_script(script_dir: str | None, stem: str) -> str | None:
    """台本目录里按轨号找 N.txt（`01 xx` → 1.txt，`07-2 xx` → 7-2.txt），返回台本文本；找不到打印一行说明。"""
    if not script_dir:
        return None
    from . import evaluate
    key = evaluate.track_key(stem)
    if not key:
        _log(f"[script] {stem}：轨名开头没有轨号，对不上台本文件，这一轨不带台本")
        return None
    p = os.path.join(script_dir, f"{key}.txt")
    if not os.path.isfile(p):
        _log(f"[script] {stem}：台本目录里没有 {key}.txt，这一轨不带台本")
        return None
    txt = read_script(p)
    if not txt:
        _log(f"[script] {stem}：{key}.txt 是空的，这一轨不带台本")
    return txt or None


def run(work: str, audios: list[str] | None, *, engine: str | None = None, vad: str = "asmr",
        model: str | None = None, keep_loaded: bool = False, force: str = "",
        use_glossary: bool = True, prompt_override: str | None = None,
        proofread_backend: str | None = None, translator: str = "proofread",
        script_dir: str | None = None, from_cache: bool = False, kana: bool = False,
        out_root: str | None = None, until: str | None = None) -> list[dict]:
    """use_glossary=False：只用用户全局表、不做 R10/R11（评测基线）。prompt_override：指定 ASR 提示词（复用旧 ASR 缓存用）。

    engine：None = 取配置文件 [asr] engine（没配时默认 "whisper-ja-b"）。
    proofread_backend：配置文件里的后端名（None = 按配置的 chain）| none（旧流程，不走云端校对，直接 Sakura）。
      配置有错或没配置时在 ASR 之前就抛 config.ConfigError。
    translator：proofread（校对模型顺带翻译，默认）| sakura（只用云端校对日文，中文由本地 Sakura 翻）。
    from_cache：不碰音频，直接用 tracks\\*\\40_lines.json（音频已删、只想重跑校对/翻译时）。
    kana：把平假名读音一并交给校对模型（需要可选依赖 pykakasi）。默认关：对照实验里没有可测的帮助。
    out_root：导出基准目录（works.out_root = 作品目录），out/ 下子目录 = 音频目录相对它的路径，
    和 targets.json 的 local 一一对应，writeback 靠它找文件。不给就按本次音频的公共父目录算（--audio 直接给音频时）。
    until="asr"：跑完识别和清洗就返回（每轨一条简短报告），不查校对配置、不调用任何模型、不导出。
    """
    if until not in (None, "asr"):
        raise ValueError(f"until 只能是 None 或 'asr'，现在是 {until!r}")
    if until == "asr" and from_cache:
        raise ValueError("until='asr' 和 from_cache 不能同时用：from_cache 不跑识别")
    engine = engine or asr.settings().engine
    if proofread_backend == "none":
        translator = "sakura"
    elif until != "asr":  # 先查校对配置（没配/配错/没 key 就在跑 ASR 之前报错），并换成实际的主后端名；只跑识别不用查
        from . import proofread as P
        proofread_backend = P.preflight(proofread_backend)
    gl_path =os.path.join(work, "glossary.tsv")
    if use_glossary:
        work_gl = glossary.read_tsv(gl_path, default_source="work")
        gl = glossary.load(gl_path, series=_series(work))
        prompt = glossary.asr_prompt({**work_gl, **{k: v for k, v in gl.items() if k not in work_gl}})
        rmap = glossary.readings_map(gl)
    else:
        gl, prompt, rmap = glossary.load(None, community=False), None, {}
    if prompt_override is not None:
        prompt = prompt_override or None
    tracks = []
    if from_cache:
        tracks = cached_tracks(work)
    # ---- 阶段 A：ASR（整部作品一个子进程、模型只加载一次，退出即释放显存） + clean
    groups = [] if from_cache else dedupe(audios)
    if len(groups) < len(audios or []):
        _log(f"[dedupe] {len(audios)} 个音频 → {len(groups)} 组（其余是同内容的其他版本，只复制 LRC）")
    tdirs = [os.path.join(work, "tracks", g["name"]) for g in groups]
    docs = asr_stages([(g["rep"], d) for g, d in zip(groups, tdirs)], engine, vad, prompt,
                      force="asr" in force) if groups else []
    for g, tdir, doc in zip(groups, tdirs, docs):
        audio = g["rep"]
        stem = os.path.splitext(os.path.basename(audio))[0]
        p_lines = os.path.join(tdir, "40_lines.json")
        with open(os.path.join(os.path.dirname(clean.__file__), "blacklist.txt"), encoding="utf-8") as f:
            ih2 = stage.inputs_hash(doc["inputs_hash"], "clean-v5", f.read())
        ldoc = None if "clean" in force else stage.fresh(p_lines, ih2)
        if ldoc is None:
            ldoc = stage.write(p_lines, "clean", ih2, {"lines": clean.clean(doc["segments"], stem)})
        tracks.append({"stem": stem, "audio": audio, "dir": tdir, "asr": doc, "lines": ldoc, "dups": g["dups"]})
    if until == "asr":
        return [{"track": t["stem"], "segments": len(t["asr"]["segments"]),
                 "kept": sum(1 for l in t["lines"]["lines"] if not l["drop"]),
                 "dropped": sum(1 for l in t["lines"]["lines"] if l["drop"]),
                 "asr_s": t["asr"].get("elapsed_s"), "duration": t["asr"].get("duration"),
                 "copies": len(t["dups"])} for t in tracks]
    # ---- 阶段 A'：整理送校对的行（kana=True 时附假名读音，CPU）
    for t in tracks:
        live = [dict(l, flags=list(l["flags"])) for l in t["lines"]["lines"] if not l["drop"]]
        t["fix_stats"] = fixes.prefix(live, rmap, use_h=use_glossary)  # R10 读音纠错 + R11 口齿矫正（只改送翻文本，原文留 ja_raw）
        p_k = os.path.join(t["dir"], "41_kana.json")
        ihk = stage.inputs_hash(t["lines"]["inputs_hash"], "kana-v1", kana, [(l["id"], l.get("ja_raw"), l["ja"]) for l in live])
        kd = stage.fresh(p_k, ihk)
        if kd is None:
            from . import proofread
            kd = stage.write(p_k, "kana", ihk, {"lines": proofread.kana_lines(live, kana)}, tool="pykakasi" if kana else None)
        t.update(live=live, kana=kd)
    # ---- 阶段 P：校对 + 翻译（云端大模型）
    if proofread_backend != "none":
        import copy
        import json
        from . import proofread as P
        u0 = copy.deepcopy(P.USAGE)
        _proofread_stage(work, tracks, gl, proofread_backend, force, script_dir, kana)
        du = {k: {f: v[f] - u0.get(k, {}).get(f, 0) for f in v} for k, v in P.USAGE.items()}
        du = {k: v for k, v in du.items() if v["calls"]}
        if du:
            with open(os.path.join(work, "_proof_usage.jsonl"), "a", encoding="utf-8") as f:
                f.write(json.dumps({"at": stage.dt.datetime.now().isoformat(timespec="seconds"),
                                    "backend": proofread_backend, "usage": P.usage_cost(du)}, ensure_ascii=False) + chr(10))
    # ---- 阶段 B：Sakura 翻译。三种用途：旧流程（proofread=none）、translator=sakura、校对失败行的兜底（需 [sakura] enabled=true）
    model = model or translate.model_name()     # 配置 [sakura] model（默认值见 config.SakuraConf）
    mtag = model.replace("sakura-14b-qwen2.5-", "sakura-")
    sakura_on = proofread_backend == "none" or translator == "sakura" or translate.enabled()
    need = []
    for t in tracks:
        live = t["live"]
        if proofread_backend == "none":
            src, suffix = live, ""
        else:
            pr = {r["id"]: r for r in t["proof"]["lines"]}
            if translator == "sakura":  # 校对后的日文交给 Sakura
                src = [dict(l, ja=pr[l["id"]]["ja"] or l["ja"]) for l in live]
                suffix = ".proof"
            else:  # 全部云端后端都失败或拒答仍未译出的行，仅在 [sakura] enabled = true 时交本地 Sakura 兜底
                src = [l for l in live if not pr[l["id"]]["zh"]]
                suffix = ".fallback"
        p_zh = os.path.join(t["dir"], f"50_zh.{mtag}{suffix}.json")
        ih3 = stage.inputs_hash(t["lines"]["inputs_hash"], model, translate.SAMPLING, translate.SYSTEM,
                                sorted((k, list(v)) for k, v in gl.items()), "tr-v2",
                                [(l["id"], l["ja"]) for l in src],
                                (translate.MAX_LINES, translate.MAX_CHARS, translate.OVERLAP))
        zh_doc = (None if "translate" in force else stage.fresh(p_zh, ih3)) if sakura_on else None
        t.update(sk_src=src, p_zh=p_zh, ih3=ih3, zh=zh_doc)
        if sakura_on and t["zh"] is None and src:
            need.append(t)
    if need:
        try:
            mine = translate.ensure_loaded(model)
        except Exception as e:  # noqa: BLE001
            if proofread_backend == "none" or translator == "sakura":
                raise
            # 只是校对失败行的兜底：LM Studio 不可用就不翻，这些行在 LRC 里显示日文，review.md 里列出
            _log(f"[sakura fallback] 不可用，{sum(len(t['sk_src']) for t in need)} 行保持未译：{e}")
            need, mine = [], False
    if need:
        try:
            from concurrent.futures import ThreadPoolExecutor
            with translate.httpx.Client(timeout=600) as c:
                def one(t: dict) -> None:
                    # 一轨之内批与批有上文依赖（OVERLAP），只能顺序；并发放在轨与轨之间，
                    # 让 LM Studio 的 --parallel 槽位同时出字（显存带宽摊到多个请求上）
                    _log(f"[translate] {t['stem']} ({len(t['sk_src'])} lines)")
                    caller = lambda *a, **k: translate.call(*a, client=c, **k)  # noqa: E731
                    res, meta = translate.translate_lines(t["sk_src"], gl, model=model, caller=caller)
                    t["zh"] = stage.write(t["p_zh"], "translate", t["ih3"], {"lines": res, **meta}, model=model)
                    _log(f"  {t['stem']}: {meta['stats']}")
                with ThreadPoolExecutor(max_workers=translate.PARALLEL) as ex:
                    list(ex.map(one, need))
        finally:
            if mine and not keep_loaded:
                translate.unload(model)
    # ---- export
    reports = []
    if from_cache:
        out_root = os.path.join(work, "audio")      # cached_tracks 把 out/ 的相对子目录还原在这下面
    elif out_root is None:
        out_root = out_root_of([a for t in tracks for a in (t["audio"], *t["dups"])])
    for t in tracks:
        zh = {r["id"]: r["zh"] for r in (t["zh"] or {}).get("lines", [])}
        pr = {r["id"]: r for r in (t.get("proof") or {}).get("lines", [])}
        kn = {k["id"]: k for k in t["kana"]["lines"]}
        final = []
        for l in t["live"]:
            p = pr.get(l["id"]) or {}
            ja = p.get("ja") or l["ja"]
            if translator == "sakura" or not p.get("zh"):
                z = zh.get(l["id"])
                by = "sakura" if z else None
            else:
                z, by = p["zh"], p.get("by")
            fl = list(l["flags"]) + list(p.get("flags", [])) + [f"banned:{b}" for b in fixes.banned_hits(z)]
            final.append({"id": l["id"], "start": l["start"], "end": l["end"], "ja": ja,
                          "ja_asr": l.get("ja_raw", l["ja"]),
                          **({"kana": kn[l["id"]]["kana"]} if kn[l["id"]].get("kana") else {}),
                          **({"ja_rule": l["ja"]} if "ja_raw" in l else {}), "zh": z, "zh_by": by, "flags": fl})
        ih_final = stage.inputs_hash(t["ih3"], (t.get("proof") or {}).get("inputs_hash"), translator)
        stage.write(os.path.join(t["dir"], "60_final.json"), "export", ih_final,
                    {"lines": final, "proofread": proofread_backend, "translator": translator})
        cues = [Cue(x["start"], x["end"], x["zh"] or x["ja"]) for x in final]
        lrc_text = lrc.to_lrc(cues)
        lrc_path = None
        for a in [t["audio"], *t["dups"]]:  # 代表 + 同内容的其他版本，各写一份同名 LRC/SRT
            odir = os.path.join(work, "out", _out_sub(a, out_root))
            os.makedirs(odir, exist_ok=True)
            st = os.path.splitext(os.path.basename(a))[0]
            lp = os.path.join(odir, st + ".lrc")
            lrc.write_lrc(lp, lrc_text)
            lrc_path = lrc_path or lp
            with open(os.path.join(odir, st + ".srt"), "w", encoding="utf-8", newline="") as f:
                for n, x in enumerate(final, 1):
                    f.write(f"{n}\r\n{fmt_srt_ts(x['start'])} --> {fmt_srt_ts(x['end'])}\r\n{x['ja']}\r\n{x['zh'] or ''}\r\n\r\n")
        dropped = [l for l in t["lines"]["lines"] if l["drop"]]
        ps = (t.get("proof") or {}).get("stats") or {}
        reports.append({"track": t["stem"], "segments": len(t["asr"]["segments"]), "kept": len(final),
                        "dropped": len(dropped), "untranslated": sum(1 for x in final if not x["zh"]),
                        "proof_changed": sum(1 for x in final if "proofread_changed" in x["flags"]),
                        "proof_failed": sum(1 for x in final if "proofread_failed" in x["flags"]),
                        "proof_refused": sum(1 for x in final if "proofread_refused" in x["flags"]),
                        "proof_fallback_chunks": ps.get("fallback"),
                        "asr_s": t["asr"].get("elapsed_s"), "duration": t["asr"].get("duration"),
                        "fixes": t["fix_stats"], "banned": sum(1 for x in final if any(
                            f.startswith("banned:") for f in x["flags"])), "lrc": lrc_path,
                        "copies": len(t["dups"])})
        t["final"] = final
    with open(os.path.join(work, "review.md"), "w", encoding="utf-8") as f:
        for t in tracks:
            f.write(clean.review_md(t["stem"], t["lines"]["lines"]) + "\n")
            tg = ("R10", "R11", "banned", "proofread_failed", "proofread_refused")
            fx = [x for x in t["final"] if any(g.startswith(tg) for g in x["flags"])]
            if fx:
                f.write(f"## 译前修正 / 禁用词 / 校对失败 / 被拒（{len(fx)}）\n")
                for x in fx:
                    tags = "; ".join(g for g in x["flags"] if g.startswith(tg))
                    f.write(f"- `{x['id']}` {x['ja_asr']} → {x['ja']} | {x['zh']} — {tags}\n")
                f.write("\n")
            att = [a for a in (t["zh"] or {}).get("attempts", []) if a["error"]]
            if att:
                f.write(f"## Sakura 翻译重试（{len(att)}）\n" + "\n".join(f"- 批{a['batch']} {a['how']}: {a['error']}" for a in att) + "\n\n")
            att = [a for a in (t.get("proof") or {}).get("attempts", []) if a["error"]]
            if att:
                f.write(f"## 校对重试/换后端（{len(att)}）\n" + "\n".join(
                    f"- 段{a['chunk']} {a['backend']} {a['how']}: {a['error']}" for a in att) + "\n\n")
    if proofread_backend != "none":
        from . import proofread
        with open(os.path.join(work, "proofread_diff.md"), "w", encoding="utf-8") as f:
            f.write(f"# 校对 diff（{proofread_backend}；ASR 原文 → 校对后 | 中文）\n\n")
            for t in tracks:
                f.write(proofread.diff_md(t["stem"], t["kana"]["lines"], t["proof"]["lines"]))
    return reports


def _lf(s: str) -> str:
    return s.replace("\r\n", "\n")


def out_root_of(audios: list[str]) -> str | None:
    """本次所有音频所在目录的公共父目录；out/ 下的子目录名 = 音频目录相对它的路径。

    所有音频都在同一个目录（或某个音频正好在公共目录里）时，公共目录自己的名字也要留下，
    所以再退一层：单层目录的结果仍是 out/<叶目录名>/，和旧版一致。跨盘符等取不到就返回 None（退回叶目录名）。
    """
    dirs = [os.path.abspath(os.path.dirname(a)) for a in audios]
    if not dirs:
        return None
    try:
        root = os.path.commonpath(dirs)
    except ValueError:
        return None
    if any(os.path.normcase(d) == os.path.normcase(root) for d in dirs):
        root = os.path.dirname(root)
    return root


def _out_sub(audio: str, root: str | None) -> str:
    leaf = os.path.basename(os.path.dirname(audio))
    if root is None:
        return leaf
    try:
        rel = os.path.relpath(os.path.dirname(os.path.abspath(audio)), root)
    except ValueError:
        return leaf
    return leaf if rel == os.curdir or rel.split(os.sep)[0] == os.pardir else rel


def cached_tracks(work: str) -> list[dict]:
    """--from-cache：按 tracks/*/40_lines.json 复原轨表（音频不在也行）。

    输出位置要和上次一致，同内容的其他版本（dedupe 复制过的 LRC）也要一起更新：
    用上次的 60_final.json 重新生成旧 LRC 文本，在 out/ 里找内容完全相同的 .lrc，
    第一个（优先 targets.json 记录的叶目录）当代表，其余当 dups。都找不到才退回 targets.json 推断。
    """
    import glob
    import json
    leaf = {}
    tp = os.path.join(work, "targets.json")
    if os.path.isfile(tp):
        with open(tp, encoding="utf-8") as f:
            targets = json.load(f).get("targets", [])
        for tg in targets:      # 假想路径 <work>/audio/<local>/<音频>：找不到旧 LRC 时也导出到 out/<local>/
            for a in tg.get("audios", []):
                leaf.setdefault(os.path.splitext(os.path.basename(a))[0],
                                os.path.join(work, "audio", *tg.get("local", "_cache").split("/"), a))
    existing = {}
    # out/<任意层子目录>/*.lrc；out/ 根上的散文件不算（写出时一定带子目录）
    for f in sorted(glob.glob(os.path.join(glob.escape(work), "out", "*", "**", "*.lrc"), recursive=True)):
        with open(f, encoding="utf-8", newline="") as fh:
            existing.setdefault(_lf(fh.read()), []).append(f)
    out = []
    for p in sorted(glob.glob(os.path.join(glob.escape(work), "tracks", "*", "40_lines.json"))):
        tdir = os.path.dirname(p)
        stem = os.path.basename(tdir).split("~")[0]
        asr_docs = sorted(glob.glob(os.path.join(glob.escape(tdir), "20_asr.*.json")), key=os.path.getmtime)
        adoc = stage.load(asr_docs[-1]) if asr_docs else {"segments": [], "inputs_hash": ""}
        # out/ 下的相对子目录原样还原到 audio/ 下，run 导出时按 work/audio 取相对路径即可对上
        fake = lambda f: os.path.join(work, "audio", os.path.relpath(os.path.dirname(f), os.path.join(work, "out")),  # noqa: E731
                                      os.path.splitext(os.path.basename(f))[0] + ".wav")
        hits = []
        old = stage.load(os.path.join(tdir, "60_final.json"))
        if old and old.get("lines"):
            txt = lrc.to_lrc([Cue(x["start"], x["end"], x.get("zh") or x["ja"]) for x in old["lines"]])
            hits = list(existing.get(_lf(txt), []))
        want = leaf.get(stem)
        if hits:
            hits.sort(key=lambda f: (not (want and os.path.basename(os.path.dirname(f)) ==
                                          os.path.basename(os.path.dirname(want))
                                          and os.path.splitext(os.path.basename(f))[0] == stem), f))
            audio, dups = fake(hits[0]), [fake(f) for f in hits[1:]]
        else:
            audio, dups = want or os.path.join(work, "audio", "_cache", stem + ".mp3"), []
        out.append({"stem": stem, "audio": audio, "dir": tdir, "asr": adoc, "lines": stage.load(p), "dups": dups,
                    "located": bool(hits)})
    return out


def _batch_track_id(t: dict) -> str:
    """Anthropic Message Batches 的 custom_id 要求匹配 ^[a-zA-Z0-9_-]{1,64}$。
    用音轨缓存目录名生成稳定的安全前缀（加 8 位短哈希防撞名），后续由 batch_requests 拼上 -c{cno}。"""
    import hashlib
    raw = os.path.basename(t["dir"])
    slug = re.sub(r"[^a-zA-Z0-9_-]+", "_", raw).strip("_-")[:24] or "tr"
    h = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:8]
    return f"{slug}_{h}"


def _proofread_stage(work: str, tracks: list[dict], gl: dict, backend: str, force: str,
                     script_dir: str | None, kana: bool = False) -> None:
    from concurrent.futures import ThreadPoolExecutor
    from . import proofread as P
    jobs = []
    bk = P.chain(backend)[0]  # 主后端（backend 已由 run() 换成配置里的实际名字）
    output, cache = P.options()  # 配置 [proofread] output / prompt_cache
    system = P.system_for(kana, output=output)  # 含配置里的领域提示（hints_file）：内容变了缓存失效
    for t in tracks:
        ctx = P.work_context(work, gl, track_script(script_dir, t["stem"]))
        p = os.path.join(t["dir"], f"45_proof.{backend}.json")
        ih = stage.inputs_hash(t["kana"]["inputs_hash"], P.VERSION, system, ctx, bk.model, bk.effort,
                               (P.CHUNK_LINES, P.CTX_BEFORE, P.CTX_AFTER),
                               sorted((k, list(v)) for k, v in gl.items() if v.source == "community"),
                               *P.options_key(output, cache))  # 两个开关取默认值时不进哈希
        doc = None if "proofread" in force else stage.fresh(p, ih)
        prior = None
        if doc and ((doc.get("stats") or {}).get("failed_lines") or (doc.get("stats") or {}).get("refused_lines")):
            # 上次有失败行或拒答未兜底行：只重问那几段，已成功的段沿用；全成功的缓存直接用
            prior, doc = doc.get("lines"), None
        t.update(proof=doc, p_proof=p, ih_proof=ih, ctx=ctx, prior=prior)
        if doc is None and t["live"]:
            jobs.append(t)
        elif doc is None:
            t["proof"] = {"lines": [], "stats": {}, "attempts": [], "inputs_hash": ih}
    if not jobs:
        return
    prefilled: dict[int, dict[int, str]] = {}
    if bk.batchable:  # 主后端配了 batch = true：先走 Message Batches，取回的结果再逐段校验
        id_map: dict[str, int] = {}
        bj = []
        for n, t in enumerate(jobs):
            if t["prior"]:
                continue  # 只补失败段的轨不值得排批处理，走同步
            tid = _batch_track_id(t)
            id_map[tid] = n
            bj.append({"custom_id": tid, "lines": t["kana"]["lines"], "track": t["stem"], "ctx": t["ctx"], "gl": gl})
        state_path = os.path.join(work, "proof_batch.json")
        try:
            bkw = {"force": True} if "proofread" in force else {}
            got = P.run_batch(P.batch_requests(bj, bk, kana, output, cache), state_path, bk, **bkw) if bj else {}
            for cid, text in got.items():
                tid, sep, cn = cid.rpartition("-c")
                if sep and tid in id_map and cn.isdigit() and text is not None:
                    prefilled.setdefault(id_map[tid], {})[int(cn)] = text
        except Exception as e:  # noqa: BLE001
            # 批处理优先，出任何错都改走同步。已经提交的批次先取消，免得同步重做一遍之后它还在后台跑完并计费
            #（Ctrl-C 不走这里：状态文件留着，以相同请求重跑会续接）
            P.abandon_batch(state_path, bk)
            _log(f"[{bk.name}-batch] 批处理失败，改走同步：{e!r}"[:300])

    def one(nt: tuple[int, dict]) -> None:
        n, t = nt
        _log(f"[proofread {backend}] {t['stem']} ({len(t['live'])} lines)")
        res, meta = P.proofread_track(t["kana"]["lines"], track=t["stem"], ctx=t["ctx"], gl=gl,
                                      primary=backend, prefilled=prefilled.get(n), kana=kana,
                                      prior=t["prior"], output=output, cache=cache)
        t["proof"] = stage.write(t["p_proof"], "proofread", t["ih_proof"], {"lines": res, **meta},
                                 backend=backend)
        _log(f"  {t['stem']}: {meta['stats']}")
    with ThreadPoolExecutor(max_workers=4) as ex:  # SDK client 每个后端一个，线程间共用
        list(ex.map(one, enumerate(jobs)))
