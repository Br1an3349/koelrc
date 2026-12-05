"""koelrc 命令行入口。

一键：koelrc sub <作品目录>。分步（排错用）：prepare → run → writeback；status 扫整个音乐库。
作品简介放 <work>/context.md，词表放 <work>/glossary.tsv（候选用 koelrc glossary 生成），都不联网。
"""
from __future__ import annotations

import argparse
import json
import os
import sys

from . import lrc, subs


def cmd_convert(a) -> int:
    cues = subs.load(a.input)
    lrc.write_lrc(a.output, lrc.to_lrc(cues, blank_gap=lrc.GAP_BLANK if a.blank else None))
    print(f"{len(cues)} cues -> {a.output}")
    return 0


def cmd_run(a) -> int:
    from . import pipeline, works
    has_tg = os.path.isfile(os.path.join(a.work, "targets.json"))
    audios = None if a.from_cache else (a.audio or (works.local_audios(a.work) if has_tg else []))
    if not audios and not a.from_cache:
        print("没有音频：先运行 koelrc prepare <作品目录> 生成 targets.json（或用 --audio 直接给音频）；"
              "音频已不在、只想重跑校对/翻译和导出用 --from-cache", file=sys.stderr)
        return 2
    if a.until and a.from_cache:
        print("--until asr 和 --from-cache 不能一起用：--from-cache 不跑识别。", file=sys.stderr)
        return 2
    if a.script_dir and not os.path.isdir(a.script_dir):
        print(f"--script-dir 指的目录不存在：{a.script_dir}", file=sys.stderr)
        return 2
    from .config import ConfigError
    try:  # 校对配置有问题时 pipeline.run 在 ASR 之前就抛 ConfigError：只打印说明，不打 traceback
        reps = pipeline.run(a.work, audios, engine=a.engine, vad=a.vad, keep_loaded=a.keep_loaded,
                            force=a.force or "", proofread_backend=a.proofread, translator=a.translator,
                            script_dir=a.script_dir, from_cache=a.from_cache, kana=a.kana,
                            out_root=works.out_root(a.work) if has_tg and not a.audio else None, until=a.until)
    except ConfigError as e:
        print(f"配置错误：{e}", file=sys.stderr)
        return 2
    if a.until:
        print(json.dumps(reps, ensure_ascii=False, indent=None if a.brief else 1))
        again = f"koelrc run --work \"{a.work}\"" + (" --audio " + " ".join(f"\"{x}\"" for x in a.audio) if a.audio else "")
        print(f"识别和清洗已完成（{len(reps)} 轨），没有调用云端模型。下一步：\n"
              f"  1. koelrc glossary --work \"{a.work}\"  列出专名候选，确认后写进 glossary.tsv"
              f"（也可以在 {a.work} 放 context.md 写作品简介；都是可选的）\n"
              f"  2. {again}  不带 --until 重跑，完成校对翻译和导出。已识别的轨走缓存；"
              "改了 glossary.tsv 会重新识别（本地运行，不花钱）", file=sys.stderr)
        return 0
    if has_tg:
        print(f"下一步：koelrc writeback --work \"{a.work}\" 把 LRC 写回音频旁边（先加 --dry-run 可只看计划）",
              file=sys.stderr)
    if a.brief:
        keys = ("track", "kept", "dropped", "untranslated", "proof_changed", "proof_failed",
                "proof_fallback_chunks", "banned", "asr_s", "duration")
        for r in reps:
            print(json.dumps({k: r.get(k) for k in keys} | {"fixes": r.get("fixes")}, ensure_ascii=False))
    else:
        print(json.dumps(reps, ensure_ascii=False, indent=1))
    return 0


def cmd_status(a) -> int:
    from . import match, works
    lib = os.path.abspath(a.library)
    if not os.path.isdir(lib):
        print(f"找不到音乐库目录 {lib}", file=sys.stderr)
        return 2
    rows = works.status(works.library_paths(lib))
    if a.json:
        print(json.dumps({"library": lib, "works": rows}, ensure_ascii=False, indent=1))
        return 0
    for r in rows:
        if not r["missing_lrc"]:
            print(f"[齐全] {r['top']}（{r['audio']} 个音频都有 LRC）")
            continue
        print(f"[缺 {r['missing_lrc']}/{r['audio']}] {r['top']}")
        for g in r["groups"]:
            if len(g["dirs"]) > 1:
                print(f"    变体组（{len(g['dirs'])} 个目录，同一内容只识别一次）：")
            for d in g["dirs"]:
                name = d["dir"].split("/", 1)[-1] if "/" in d["dir"] else "（作品目录本身）"
                st = f"缺 {d['missing']}/{d['audio']}" if d["missing"] else f"齐全 {d['audio']}"
                pick = "  ← 识别用" if d["recognize_from"] else ""
                print(f"    {'  ' if len(g['dirs']) > 1 else ''}{name}：{st}{pick}")
        if r["convertible"]:
            print(f"    其中 {r['convertible']} 个有现成 vtt/srt，可直接转 LRC，不用识别")
        n = sum(t["tracks"] for t in r["to_recognize"])
        if n:
            print(f"    要识别 {n} 轨")
        if r["work_dir"]:
            print(f"    工作目录 {r['work_dir']}：已导出 {r['exported']} 个 LRC，已写回 {r['written_back']} 个")
    miss = [r for r in rows if r["missing_lrc"]]
    print(f"\n共 {len(rows)} 部作品，{len(miss)} 部缺字幕（合计 {sum(r['missing_lrc'] for r in miss)} 个音频）。")
    if miss:
        print(f"下一步：对缺字幕的作品逐部运行 koelrc sub \"{os.path.join(lib, miss[0]['top'])}\"")
    has_root_audio = any(match.split_ext(f)[1] in match.AUDIO_EXT for f in os.listdir(lib))
    if (not rows and has_root_audio) or works._WORK_ID.search(os.path.basename(lib)):
        parent = os.path.dirname(lib)
        up = f"（例如 \"{parent}\"）" if parent and parent != lib else ""
        print(f"提示：status 的参数应为装有多部作品的音乐库根目录{up}；"
              f"如果 {lib} 是单部作品目录，请直接运行 koelrc sub \"{lib}\"")
    return 0


def _print_prepare(r: dict, dry: bool) -> None:
    pending_conv = bool(r["converted"]) and (dry or not r.get("wrote_converted", True))
    if r["converted"] and not dry and not r.get("wrote_converted", True):
        print(f"有 {len(r['converted'])} 个现成的 vtt/srt 可以直接转成 LRC；按 --no-writeback 这次没有往音乐库里写。"
              "去掉 --no-writeback 重跑，或运行 koelrc prepare，就会转换")
    elif r["converted"]:
        print(f"{'将把' if dry else '已把'} {len(r['converted'])} 个现成的 vtt/srt 转成 LRC（写在音频旁边）")
    for e in r["errors"]:
        print(f"  转换失败：{e['file']}：{e['error']}")
    if not r["to_recognize"]:
        if pending_conv:
            print("没有需要语音识别的音轨（现成的 vtt/srt 转成 LRC 后即齐全）。")
        else:
            print("没有需要识别的音轨：所有音频都已有 LRC。")
        return
    print(f"要识别 {sum(t['tracks'] for t in r['to_recognize'])} 轨：")
    for t in r["to_recognize"]:
        print(f"    {t['tracks']:3d} 轨 ← {t['src']}")
    if not dry:
        print(f"计划已写入 {os.path.join(r['work'], 'targets.json')}")


def _print_writeback(pl: dict, dry: bool) -> None:
    from . import works
    s = works.summarize_writeback(pl)
    if dry:
        print(f"写回计划（--dry-run，没有写任何文件）：新建 {s['new']} 个 LRC，"
              f"覆盖本工具之前写的 {s['overwrite']} 个")
    else:
        print(f"写回完成：新建 {s['new']} 个 LRC，覆盖本工具之前写的 {s['overwrite']} 个")
    for d, n in s["dirs"]:
        print(f"    {n:3d} 个 → {os.path.join(pl['root'], *d.split('/'))}")
    if s["unchanged"]:
        print(f"内容没变、不用重写：{s['unchanged']} 个")
    if s["skipped_human"]:
        print(f"已有不是本工具写的 LRC（人工字幕，或写过之后被改过），没动：{len(s['skipped_human'])} 个")
        for x in s["skipped_human"][:10]:
            print(f"    {x}")
    if s["unmatched"]:
        print(f"按文件名和轨号对不上、没写：{len(s['unmatched'])} 个音频")
        for x in s["unmatched"][:10]:
            print(f"    {x}")
    for d, e in s["errors"]:
        print(f"出错：{d}：{e}")


def _print_extras_hint(work: str) -> None:
    """提示可选的 context.md / glossary.tsv（已经有的不提）。"""
    from .glossary import CONTEXT_FILE
    tips = []
    if not os.path.isfile(os.path.join(work, CONTEXT_FILE)):
        tips.append(f"  {CONTEXT_FILE}：作品简介、角色、设定，自由文本，会原样交给校对模型；首行可写 series: 系列名")
    if not os.path.isfile(os.path.join(work, "glossary.tsv")):
        tips.append("  glossary.tsv：专名词表，每行 原文<Tab>译文；koelrc glossary --work 能列出候选")
    if tips:
        print(f"可选，提高专名准确率：在 {work} 里放\n" + "\n".join(tips))


def cmd_prepare(a) -> int:
    from . import works
    r = works.prepare(a.dir, dry_run=a.dry_run)
    _print_prepare(r, a.dry_run)
    if r["to_recognize"] and not a.dry_run:
        _print_extras_hint(r["work"])
        print(f"下一步：koelrc run --work \"{r['work']}\"，然后 koelrc writeback --work \"{r['work']}\"")
    return 0


def cmd_writeback(a) -> int:
    from . import works
    try:
        _print_writeback(works.writeback(a.work, dry_run=a.dry_run), a.dry_run)
    except RuntimeError as e:
        print(str(e), file=sys.stderr)
        return 2
    return 0


def _sub_failed(step: str, done: str, e: Exception, again: str) -> int:
    msg = str(e).strip() or repr(e)
    print(f"\n出错，停在{step}：{msg}"[:2000], file=sys.stderr)
    print(f"已经完成的：{done}", file=sys.stderr)
    print(f"重跑：{again}", file=sys.stderr)
    return 1


def cmd_sub(a) -> int:
    """一键：准备 → 识别 + 清洗 + 校对翻译 → 写回 → 人话摘要。"""
    from . import pipeline, works
    from .config import ConfigError
    d = os.path.abspath(a.dir)
    try:
        r = works.prepare(d, convert=not a.no_writeback)
    except ConfigError:
        raise
    except Exception as e:  # noqa: BLE001
        return _sub_failed("第 1 步（准备）", "还没有做任何事", e, f"修好后重跑 koelrc sub \"{d}\"")
    _print_prepare(r, False)
    if not r["to_recognize"]:
        return 0
    work = r["work"]
    _print_extras_hint(work)
    sys.stdout.flush()                 # 识别阶段的进度打在 stderr，先把上面的摘要送出去，免得顺序错乱
    conv = f"{len(r['converted'])} 个 vtt/srt 已转成 LRC；" if r["converted"] and r["wrote_converted"] else ""
    try:
        reps = pipeline.run(work, works.local_audios(work), out_root=works.out_root(work))
    except Exception as e:  # noqa: BLE001
        if isinstance(e, ConfigError):    # 校对配置的预检在识别之前：什么都还没跑，没花钱
            print(f"\n停在第 2 步开始之前：校对翻译的配置有问题。\n{e}", file=sys.stderr)
            print(f"已经完成的：第 1 步：{conv}识别计划已写入 {os.path.join(work, 'targets.json')}；"
                  "识别还没开始，没有调用云端模型", file=sys.stderr)
            print(f"重跑：配好后重跑 koelrc sub \"{d}\"", file=sys.stderr)
            return 1
        return _sub_failed("第 2 步（识别 + 校对翻译）", f"第 1 步：{conv}识别计划已写入 {os.path.join(work, 'targets.json')}", e,
                           f"修好后重跑 koelrc sub \"{d}\"。各阶段有缓存：识别完的轨不会重新识别，"
                           "校对翻译完的轨不会再调用云端模型（不会重复花钱），只有中断时正在处理的轨、"
                           "以及上次校对失败的段会重新请求")
    out = os.path.join(work, "out")
    pl = None
    if not a.no_writeback:
        try:
            pl = works.writeback(work)
        except Exception as e:  # noqa: BLE001
            return _sub_failed("第 3 步（写回音乐库）", f"识别和校对翻译都已完成，LRC 在 {out}", e,
                               f"修好后运行 koelrc writeback --work \"{work}\" 即可，不用重新识别，也不会再花钱")
    print("\n—— 完成 ——")
    if pl is not None:
        _print_writeback(pl, False)
    else:
        print(f"按 --no-writeback 没有写回音乐库；LRC 在 {out}")
        print(f"确认后运行 koelrc writeback --work \"{work}\" 写回（先加 --dry-run 可只看计划）")
    un = sum(x.get("untranslated") or 0 for x in reps)
    if un:
        print(f"{un} 行没译出来，LRC 里显示日文原文")
    print(f"抽查文件：{os.path.join(work, 'review.md')}")
    return 0


def cmd_doctor(a) -> int:
    from . import doctor
    return doctor.main(as_json=a.json, test_backend=a.test_backend)


def cmd_asr_worker(a) -> int:
    from . import asr
    return asr.worker(a)


def cmd_eval(a) -> int:
    """对每个配置（engine+vad）跑 ASR（有缓存）→ clean → 与台本比 CER，汇总成表。"""
    from . import clean, evaluate, glossary, pipeline
    try:
        import pykakasi  # noqa: F401
        has_kks = True
    except ImportError:
        has_kks = False
        print("没装 pykakasi，跳过读音 CER（在仓库根目录运行 pip install -e '.[kana]' 可开启）")
    gl_path = os.path.join(a.work, "glossary.tsv")
    wg = glossary.read_tsv(gl_path, default_source="work")
    full = glossary.load(gl_path, series=pipeline._series(a.work))
    prompt = glossary.asr_prompt({**wg, **{k: v for k, v in full.items() if k not in wg}})  # 与 pipeline.run 一致
    configs = [c.split(":") for c in a.configs.split(",")]
    for audio in a.audio:  # 先查台本格式，免得识别跑完才发现
        key = evaluate.track_key(os.path.splitext(os.path.basename(audio))[0])
        ref_path = os.path.join(a.scripts, f"{key}.txt")
        if key and os.path.isfile(ref_path):
            try:
                evaluate.script_text(ref_path)
            except ValueError as e:
                print(e, file=sys.stderr)
                return 2
    results = {}
    for engine, vad in configs:
        tag = engine if vad == "builtin" else f"{engine}+{vad}"
        rows = []
        have = []  # (音频, 轨名, 台本路径)：只评有台本的轨
        for audio in a.audio:
            stem = os.path.splitext(os.path.basename(audio))[0]
            key = evaluate.track_key(stem)
            ref_path = os.path.join(a.scripts, f"{key}.txt")
            if key and os.path.isfile(ref_path):
                have.append((audio, stem, ref_path))
        docs = pipeline.asr_stages([(au, os.path.join(a.work, "tracks", st)) for au, st, _ in have],
                                   engine, vad, prompt)  # 同一配置的各轨共用一个识别子进程
        for (audio, stem, ref_path), doc in zip(have, docs):
            lines = clean.clean(doc["segments"], stem)
            hyp = "".join(l["ja"] for l in lines if not l["drop"])
            sc = evaluate.score(evaluate.script_text(ref_path), hyp)
            rows.append({"track": stem, **sc, "elapsed_s": doc.get("elapsed_s"), "duration": doc.get("duration"),
                         "dropped": sum(1 for l in lines if l["drop"]), "lines": len(lines)})
        dur = sum(r["duration"] or 0 for r in rows)
        el = sum(r["elapsed_s"] or 0 for r in rows)
        results[tag] = {"reading": evaluate.pooled(rows, "reading") if has_kks else None, "surface": evaluate.pooled(rows, "surface"),
                        "rtf_x": round(dur / el, 1) if el else None, "audio_min": round(dur / 60, 1),
                        "dropped": sum(r["dropped"] for r in rows), "lines": sum(r["lines"] for r in rows),
                        "tracks": [{"track": r["track"], "reading_cer": round(r["reading"]["cer"], 4) if r["reading"] else None,
                                    "del": round(r["reading"]["del"], 4) if r["reading"] else None,
                                    "ins": round(r["reading"]["ins"], 4) if r["reading"] else None,
                                    "surface_cer": round(r["surface"]["cer"], 4)} for r in rows]}
    out = os.path.join(a.work, "eval.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=1)
    print(f"{'config':22} {'readCER':>8} {'del':>7} {'ins':>7} {'sub':>7} {'surfCER':>8} {'RTFx':>6} {'drop':>5}")
    for tag, r in results.items():
        rd, sf = r["reading"], r["surface"]
        rtxt = (f"{rd['cer']:8.1%} {rd['del']:7.1%} {rd['ins']:7.1%} {rd['sub']:7.1%}" if rd
                else f"{'-':>8} {'-':>7} {'-':>7} {'-':>7}")
        print(f"{tag:22} {rtxt} {sf['cer']:8.1%} {r['rtf_x']!s:>6} {r['dropped']:5d}")
    print("->", out)
    return 0


def cmd_glossary(a) -> int:
    """从 context.md 和识别结果里列专名候选，写 <work>/glossary.propose.md。不联网。"""
    from . import glossary
    if not os.path.isdir(a.work):
        print(f"找不到工作目录 {a.work}（prepare 或 sub 运行时会打印它的路径）", file=sys.stderr)
        return 2
    r = glossary.propose(a.work)
    if not r["has_context"] and not r["asr_lines"]:
        print(f"还没有材料：{a.work} 里既没有 context.md，也没有识别结果。\n"
              f"先运行 koelrc run --work \"{a.work}\" --until asr（只识别，不花钱），或者先写 context.md，再运行本命令。")
        return 1
    print(f"已写 {r['path']}：来自 context.md 的候选 {r['context']} 个，识别结果里的高频片假名词 {r['asr']} 个"
          f"（识别结果共 {r['asr_lines']} 段）。")
    print(f"下一步：按该文件开头的说明，把确认的专名写进 {os.path.join(a.work, 'glossary.tsv')}，"
          f"再运行 koelrc run --work \"{a.work}\"")
    return 0


def _utf8_stdio() -> None:
    """中文 Windows 上管道接走的 stdout 是 GBK，agent 读到乱码；统一成 UTF-8（流不支持 reconfigure 就跳过）。"""
    for st in (sys.stdout, sys.stderr):
        try:
            st.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError, OSError):
            pass


def main(argv: list[str] | None = None) -> int:
    _utf8_stdio()
    from . import __version__, models
    from .config import DEVICES, ENGINES, ConfigError
    ap = argparse.ArgumentParser(prog="koelrc")
    ap.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sp = ap.add_subparsers(dest="cmd", required=True, metavar="命令")
    x = sp.add_parser("sub", help="一键给一部作品做字幕：准备 → 识别 + 校对翻译 → 把 LRC 写到音频旁边",
                      description="依次执行 prepare、run、writeback。已有 vtt/srt 的音频直接转 LRC；"
                                  "已有 .lrc 的音频（人工字幕）不动；同一内容的多个版本只识别一次。"
                                  "中间文件放在工作目录 <data_dir>/<由作品目录名生成>，运行时会打印出来。"
                                  "data_dir 依次取环境变量 KOELRC_DATA_DIR、配置文件 [paths] data_dir，"
                                  "都没有就是用户数据目录下的 works（koelrc doctor 会打印实际位置）。")
    x.add_argument("dir", help="作品目录（音乐库里的一部作品，里面可以有多层子目录）")
    x.add_argument("--no-writeback", action="store_true", help="只输出到工作目录的 out/，不写回音乐库")
    x.set_defaults(fn=cmd_sub)
    x = sp.add_parser("status", help="扫描本地音乐库：每部作品哪些音频已有字幕、哪些缺、工作目录里有没有产出（只读）")
    x.add_argument("library", help="音乐库根目录（下一级是一个个作品目录）")
    x.add_argument("--json", action="store_true", help="输出 JSON")
    x.set_defaults(fn=cmd_status)
    x = sp.add_parser("prepare", help="分步 1：已有 vtt/srt 当场转 LRC；缺字幕的变体组选代表，写识别计划 targets.json")
    x.add_argument("dir", help="作品目录")
    x.add_argument("--dry-run", action="store_true", help="只打印计划，不写任何文件")
    x.set_defaults(fn=cmd_prepare)
    x = sp.add_parser("run", help="分步 2：识别 → 清洗 → 云端 LLM 校对翻译 → 导出 LRC/SRT 到 <work>/out（不写回音乐库）")
    x.add_argument("--work", required=True, help="作品工作目录（prepare 打印的路径，即 <data_dir>/<作品名>；可放 glossary.tsv 和 context.md）")
    x.add_argument("--audio", nargs="+",
                   help="直接指定音频，不走 targets.json（导出不能用 writeback 写回）；默认取 prepare 准备的音频，原地读取")
    x.add_argument("--brief", action="store_true", help="每轨一行摘要")
    x.add_argument("--engine", default=None, choices=list(ENGINES),
                   help="本地 ASR 模型（默认取配置文件 [asr] engine，未配时为 whisper-ja-b）")
    x.add_argument("--vad", default="asmr", choices=["asmr", "silero", "builtin"], help="人声检测（默认 asmr）")
    x.add_argument("--keep-loaded", action="store_true", help="用过本地 Sakura 后不卸载模型")
    x.add_argument("--force", help="逗号分隔，忽略这些阶段的缓存重做：asr,clean,proofread,translate（proofread 会重新花钱）")
    x.add_argument("--proofread", default=None, metavar="BACKEND",
                   help="校对+翻译用的后端：配置文件里 [backend.名字] 的名字，它排第一、其余按配置的 chain 兜底；"
                        "默认按配置的 chain。none = 不走云端校对，直接本地 Sakura 翻译。"
                        "后端配了 batch = true 就走 Message Batches（配置文件写法见仓库的 examples/config.example.toml）")
    x.add_argument("--translator", default="proofread", choices=["proofread", "sakura"],
                   help="proofread：校对模型顺带翻译（默认）；sakura：中文交给本地 Sakura（离线）")
    x.add_argument("--script-dir",
                   help="台本目录，有就交给校对模型参考专名和句子。文件按轨号命名：1.txt 对应文件名以 01（或 1）开头的轨，"
                        "7-2.txt 对应以 07-2 开头的轨；内容是 UTF-8 普通文本即可，每轨最多用前 20000 字。"
                        "对不上台本文件的轨会打印一行说明")
    x.add_argument("--until", choices=["asr"],
                   help="asr：跑完识别和清洗就停，不调用云端模型、不需要校对配置（先看词表候选再校对时用）")
    x.add_argument("--from-cache", action="store_true",
                   help="不读音频：用 tracks/*/40_lines.json 重跑校对/翻译/导出（音频已移走也行，导出位置和上次一致）")
    x.add_argument("--kana", action="store_true",
                   help="把平假名读音一并交给校对模型（需要先在仓库根目录运行 pip install -e '.[kana]'；实测无明显帮助，默认关）")
    x.set_defaults(fn=cmd_run)
    x = sp.add_parser("writeback", help="分步 3：把 <work>/out 的 LRC 写到音乐库里对应音频旁边（不碰人工字幕）",
                      description="只新建同名 .lrc，或覆盖本工具上次写、之后没被改过的 .lrc；"
                                  "其他已有的 .lrc 一律跳过。同一内容的各个版本目录都会写。")
    x.add_argument("--work", required=True, help="作品工作目录（prepare 打印的路径）")
    x.add_argument("--dry-run", action="store_true", help="只打印要写哪些文件，不写")
    x.set_defaults(fn=cmd_writeback)
    x = sp.add_parser("convert", help="把单个 vtt/srt 字幕转成 LRC"); x.add_argument("input"); x.add_argument("output")
    x.add_argument("--blank", action="store_true", help="长静音处插空行（部分播放器会忽略，默认关）")
    x.set_defaults(fn=cmd_convert)
    x = sp.add_parser("eval")  # 开发者调参用：故意不写 help，不列进 --help
    x.add_argument("--work", required=True)
    x.add_argument("--scripts", required=True, help="台本目录（N.txt）")
    x.add_argument("--audio", nargs="+", required=True)
    x.add_argument("--configs", default="medium:builtin,whisper-ja:silero,whisper-ja:asmr",
                   help="逗号分隔的 engine:vad")
    x.set_defaults(fn=cmd_eval)
    x = sp.add_parser("glossary", help="列专名候选：从 context.md 和识别结果里找，写 <work>/glossary.propose.md（不联网）",
                      description="候选来源：context.md 里『』「」中的短词、带称谓后缀的词、出现两次以上的片假名词；"
                                  "识别结果里出现 ≥3 次的片假名词（前 25 个）。已经在 glossary.tsv 里的不再列。"
                                  "工具只出候选，确认后由人或 agent 写进 glossary.tsv。")
    x.add_argument("--work", required=True, help="作品工作目录（prepare 打印的路径）")
    x.set_defaults(fn=cmd_glossary)
    x = sp.add_parser("doctor", help="检查校对模型配置、目录、本地识别环境（模型文件、显存）和可选的离线兜底（只读，默认不联网）",
                      description="逐项检查并给出怎么修：每个目录的实际位置、配置文件、每个校对后端的 key 和 Python 包、"
                                  "识别依赖、模型文件是否齐全、显存够不够、离线兜底。有 FAIL 项时退出码非零。")
    x.add_argument("--json", action="store_true", help="输出机器可读的 JSON（stdout 只有这一个 JSON 文档）")
    x.add_argument("--test-backend", action="store_true",
                   help="对配置里每个取得到 key 的校对后端发一条极小的真实请求（两句编造的日文），报告通了 / 拒答 / "
                        "不可用 / 技术失败和用时。会联网，可能产生极少量费用")
    x.set_defaults(fn=cmd_doctor)
    # 识别子进程（asr.run_many 起的），用户不直接用：故意不写 help，不列进 --help
    x = sp.add_parser("asr-worker")
    x.add_argument("jobs", help="识别清单 JSON：[{\"audio\": 音频, \"out\": 结果 JSON}]")
    x.add_argument("--engine", required=True, choices=list(models.ENGINE_MODEL))
    x.add_argument("--prompt", default="")
    x.add_argument("--vad", default="builtin", choices=["builtin", "silero", "asmr"])
    x.add_argument("--device", default="cuda", choices=list(DEVICES))
    x.add_argument("--compute-type", default="float16")
    x.add_argument("--batch-size", type=int, default=16)
    x.set_defaults(fn=cmd_asr_worker)
    a = ap.parse_args(argv)
    if a.cmd == "asr-worker":
        return a.fn(a)
    from .asr import AsrFailed
    try:
        return a.fn(a)
    except ConfigError as e:  # 配置文件写错（目录、识别参数等在用到时才读）：只打印说明，不打 traceback
        print(f"配置错误：{e}", file=sys.stderr)
        return 2
    except FileNotFoundError as e:  # 目录、音频或 targets.json 不存在：打印清晰人话，不打 traceback
        msg = str(e) if not isinstance(e.filename, str) else f"找不到文件或目录：{e.filename}"
        print(msg, file=sys.stderr)
        return 2
    except AsrFailed as e:  # 本地识别失败：说明里已有报错原文和怎么修，不打 traceback
        print(str(e), file=sys.stderr)
        return 1
