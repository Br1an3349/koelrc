"""作品级编排：本地音乐库里的作品目录 → 变体分组 → 准备（targets.json）→（pipeline.run）→ 写回音频旁的 LRC。

术语：
- 音乐库（library）：作品目录的父目录。作品（work）：音乐库下的一个作品目录；工作目录在 data_dir() 下。
- 音轨目录：作品里直接装着音频的目录（可能嵌套，如 ［有音效］/［无音效］）。
- 变体组（cluster）：同一作品里「去掉变体标记后同名」的音轨目录，如 ［本篇·有音效］［本篇·无音效］［本篇·音效较小］。
  组内只识别一个代表目录（优先无音效、mp3、非左右反转），生成的 LRC 按同名或唯一轨号分发给组内每个目录。
  对不上的音轨列出来，不猜。
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import os
import posixpath
import re
import shutil
import unicodedata
from collections import defaultdict
from dataclasses import asdict, dataclass, field

from . import match


def data_dir() -> str:
    """工作目录的上级（每部作品一个子目录）：KOELRC_DATA_DIR → 配置 [paths] data_dir → <用户数据目录>/works。"""
    from . import config
    return config.path("data_dir")


_WORK_ID = re.compile(r"(?:RJ|VJ|BJ)\d{6,8}", re.IGNORECASE)
# 变体标记：只用于分组，不用于判断内容。顺序有意义（长的在前）。
# TODO(next-session): externalize variant regex patterns to config
_VARIANT = re.compile(
    r"音效较小|音效小|轻声水音版|有音效|无音效|無音效|无水音|SEなし|SEあり|SE無し|SE有り|NoSE|No SE|"
    r"左右反转|左右反転|本篇|本編|简体|繁体|簡体|繁體|MP3|WAV|FLAC|mp3|wav|flac|[·・\s_\-]")
_NO_SE = re.compile(r"无音效|無音效|SEなし|SE無し|NoSE|No SE|无水音")
_MIRROR = re.compile(r"左右反转|左右反転")


def _now() -> str:
    return dt.datetime.now().isoformat(timespec="seconds")


def work_key(top: str) -> str:
    m = _WORK_ID.search(top)
    if m:
        return m.group(0).upper()
    s = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", unicodedata.normalize("NFKC", top)).strip(" .")
    return s[:60] or "work"


def variant_key(dir_rel: str) -> str:
    """去掉变体标记后的目录路径（作品顶层目录之下的各级）。每一级各自去标记，去完为空的那级丢掉：
    有音效/本篇 与 无音效/本篇 同组；CD1/无音效 与 CD2/无音效 不同组（内容不同，不能互相套用字幕）。
    分错组的代价不对称：该合没合只是多识别一次（后面还有按时长的去重），不该合却合了会配错字幕。"""
    parts = unicodedata.normalize("NFKC", dir_rel).split("/")
    parts = parts[1:] if len(parts) > 1 else parts
    out: list[str] = []
    for x in (_VARIANT.sub("", p) for p in parts):
        if x and (not out or out[-1] != x):  # X［本篇］/X［无音效］：子目录去标记后和父目录同名，算同一级
            out.append(x)
    return "/".join(out)


@dataclass
class TrackDir:
    dir: str                       # 相对音乐库根目录的 posix 路径
    audios: list[str]
    lrc_stems: set[str] = field(default_factory=set)
    subs: list[str] = field(default_factory=list)

    @property
    def missing(self) -> list[str]:
        return [a for a in self.audios if match.split_ext(a)[0] not in self.lrc_stems]


@dataclass
class Cluster:
    key: str
    dirs: list[TrackDir]
    pick: str = ""                 # 代表目录（识别用）

    @property
    def missing(self) -> int:
        return sum(len(d.missing) for d in self.dirs)


def track_dirs(paths: list[str]) -> dict[str, dict[str, TrackDir]]:
    """文件清单 → {顶层作品: {音轨目录: TrackDir}}。根目录下的散文件忽略。"""
    by_dir: dict[str, list[str]] = defaultdict(list)
    for p in paths:
        p = p[2:] if p.startswith("./") else p
        d, n = posixpath.split(p)
        if d:
            by_dir[d].append(n)
    out: dict[str, dict[str, TrackDir]] = defaultdict(dict)
    for d, names in by_dir.items():
        audios = sorted(n for n in names if match.split_ext(n)[1] in match.AUDIO_EXT)
        if not audios:
            continue
        td = TrackDir(d, audios, {match.split_ext(n)[0] for n in names if match.split_ext(n)[1] == ".lrc"},
                      sorted(n for n in names if match.split_ext(n)[1] in (".srt", ".vtt")))
        out[d.split("/")[0]][d] = td
    return out


_EXT_PRI = {".mp3": 0, ".m4a": 1, ".ogg": 2, ".opus": 2, ".flac": 3, ".wav": 4}


def _rank(td: TrackDir):
    """代表目录排序：轨数最多优先（保证覆盖），同轨数时无音效 > mp3 > 非左右反转。"""
    exts = [match.split_ext(a)[1] for a in td.audios]
    mp3 = exts.count(".mp3") >= len(exts) / 2
    return (-len(_stems(td.audios)), 0 if _NO_SE.search(td.dir) else 1, 0 if mp3 else 1,
            1 if _MIRROR.search(td.dir) else 0, td.dir)


def _stems(audios: list[str]) -> dict[str, str]:
    """主名 → 一个音频文件（同名 mp3/wav 并存时取 mp3，体积小）。"""
    out: dict[str, str] = {}
    for a in sorted(audios, key=lambda a: _EXT_PRI.get(match.split_ext(a)[1], 9)):
        out.setdefault(match.split_ext(a)[0], a)
    return out


def _pick(dirs: list[TrackDir]) -> str:
    return sorted(dirs, key=_rank)[0].dir


def clusters(tds: dict[str, TrackDir]) -> list[Cluster]:
    groups: dict[str, list[TrackDir]] = defaultdict(list)
    for td in tds.values():
        groups[variant_key(td.dir)].append(td)
    out = []
    for k, ds in sorted(groups.items()):
        ds = sorted(ds, key=lambda t: t.dir)
        out.append(Cluster(k, ds, _pick(ds)))
    return out


def map_lrc(lrc_stems: list[str], audios: list[str]) -> tuple[dict[str, str], list[str]]:
    """给某个音轨目录的每个音频找一份 LRC：同名优先，否则两边轨号都唯一才配。返回 ({音频主名: lrc 主名}, 对不上的音频)。"""
    by_track: dict[tuple, list[str]] = defaultdict(list)
    for s in lrc_stems:
        t = match.track_no(s)
        if t is not None:
            by_track[t].append(s)
    a_track: dict[tuple, list[str]] = defaultdict(list)
    for a in audios:
        t = match.track_no(match.split_ext(a)[0])
        if t is not None:
            a_track[t].append(a)
    got, miss = {}, []
    lset = set(lrc_stems)
    for a in audios:
        st = match.split_ext(a)[0]
        if st in got:
            continue
        if st in lset:
            got[st] = st
            continue
        t = match.track_no(st)
        if t is not None and len(by_track.get(t, ())) == 1 and len(a_track[t]) == 1:
            got[st] = by_track[t][0]
        elif len(lset) == 1 and len({match.split_ext(x)[0] for x in audios}) == 1:
            got[st] = next(iter(lset))      # 两边都只有一轨（如 ［附赠·有音效］/［附赠·无音效］）
        else:
            miss.append(a)
    return got, miss


# ---------------------------------------------------------------- 状态总览

def library_paths(lib: str) -> list[str]:
    """音乐库根目录 → 库里每个文件相对库根的 posix 路径（第一段是作品目录名）。"""
    out = []
    for d, _, fs in os.walk(lib):
        for f in fs:
            out.append(os.path.relpath(os.path.join(d, f), lib).replace(os.sep, "/"))
    return out


def status(paths: list[str], data: str | None = None) -> list[dict]:
    """路径清单（相对音乐库根目录）→ 每部作品的字幕现状。只读，状态全部从文件现状推出。"""
    data = data or data_dir()
    rows = []
    for top, tds in sorted(track_dirs(paths).items()):
        cs = clusters(tds)
        total = sum(len(d.audios) for d in tds.values())
        miss = sum(c.missing for c in cs)
        conv = match.plan([posixpath.join(d.dir, n) for d in tds.values() for n in d.audios + d.subs
                           + [s + ".lrc" for s in d.lrc_stems]]).todo
        # 要识别的 = 现成 vtt/srt 转完之后仍缺的（和 prepare 的算法一致）
        after = track_dirs([posixpath.join(d.dir, n) for d in tds.values() for n in d.audios]
                           + [posixpath.join(d.dir, s + ".lrc") for d in tds.values() for s in d.lrc_stems]
                           + [posixpath.join(it.dir, it.lrc_name) for it in conv]).get(top, {})
        rec = plan_fetch(after)
        key = work_key(top)
        wd = os.path.join(data, key)
        written = 0
        if os.path.isfile(os.path.join(wd, "push.json")):
            with open(os.path.join(wd, "push.json"), encoding="utf-8") as f:
                written = len(json.load(f).get("files", {}))
        srcs = {t["src"] for t in rec}
        rows.append({"top": top, "key": key, "audio": total, "missing_lrc": miss, "convertible": len(conv),
                     "groups": [{"key": c.key, "missing": c.missing,
                                 "dirs": [{"dir": d.dir, "audio": len(d.audios), "missing": len(d.missing),
                                           "recognize_from": d.dir in srcs} for d in c.dirs]} for c in cs],
                     "to_recognize": [{"src": t["src"], "tracks": len(t["audios"])} for t in rec],
                     "work_dir": os.path.abspath(wd) if os.path.isdir(wd) else None,
                     "exported": len([f for _, _, fs in os.walk(os.path.join(wd, "out")) for f in fs
                                      if f.endswith(".lrc")]) if os.path.isdir(wd) else 0,
                     "written_back": written})
    return rows


# ---------------------------------------------------------------- 待识别计划

def plan_fetch(tds: dict[str, TrackDir], only: list[str] | None = None) -> list[dict]:
    """每个有缺字幕音轨的变体组：按 _rank 依次选源目录，组内每个缺 LRC 的音频由排名最高、能对上的源目录提供。
    一般只有代表目录一个源；某目录有代表目录没有的轨时才加第二个源。
    local = 源目录相对作品目录的 posix 路径（源目录就是作品目录时取作品目录名），也就是导出时 out/ 下的子目录。"""
    targets = []
    for c in clusters(tds):
        if not c.missing or (only and c.key not in only and c.pick not in only):
            continue
        ranked = sorted(c.dirs, key=_rank)
        need: dict[str, set[str]] = defaultdict(set)      # 源目录 → 要识别的主名
        for d in c.dirs:
            left = list(d.missing)
            for s in ranked:
                if not left:
                    break
                m, left = map_lrc(list(_stems(s.audios)), left)
                need[s.dir] |= set(m.values())
        for s in ranked:
            if not need.get(s.dir):
                continue
            st = _stems(s.audios)
            targets.append({"cluster": c.key, "src": s.dir, "local": s.dir.split("/", 1)[-1],
                            "audios": [st[k] for k in sorted(need[s.dir])], "members": [d.dir for d in ranked]})
    return targets


def _save_targets(work: str, top: str, root: str, tg: list[dict]) -> None:
    """targets.json：top = 作品目录名，root = 音乐库（作品目录的父目录）绝对路径。同一变体组以新计划为准。"""
    p = os.path.join(work, "targets.json")
    old = {"targets": []}
    if os.path.isfile(p):
        with open(p, encoding="utf-8") as f:
            old = json.load(f)
    if old.get("root") != root:       # 旧版（音频复制进工作目录）或作品换了位置：旧记录作废
        old = {"targets": []}
    new_c = {t["cluster"] for t in tg}
    keep = [o for o in old["targets"] if o["cluster"] not in new_c]
    with open(p, "w", encoding="utf-8") as f:
        json.dump({"top": top, "root": root, "updated_at": _now(), "targets": keep + tg},
                  f, ensure_ascii=False, indent=1)


def load_targets(work: str) -> dict:
    p = os.path.join(work, "targets.json")
    if not os.path.isfile(p):
        raise FileNotFoundError(f"{p} 不存在：先运行 koelrc prepare <作品目录>")
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def local_audios(work: str) -> list[str]:
    """targets.json 里要识别的音频（音乐库里的原文件，原地读）。旧版 targets.json 没有 root，退回 <work>/audio/ 下的副本。"""
    t = load_targets(work)
    out = []
    for x in t["targets"]:
        if t.get("root"):
            out += [os.path.join(t["root"], *x["src"].split("/"), a) for a in x["audios"]]
        else:
            out += [os.path.join(work, "audio", *x["local"].split("/"), a) for a in x["audios"]]
    return [p for p in out if os.path.isfile(p)]


def out_root(work: str) -> str | None:
    """导出基准目录 = 作品目录：out/ 下的子目录名就是音频目录相对作品目录的路径，和 targets 的 local 一致。"""
    t = load_targets(work)
    return os.path.join(t["root"], t["top"]) if t.get("root") else None


# ---------------------------------------------------------------- 准备（本地作品目录）

def walk_rel(root: str) -> list[str]:
    """本地作品目录 → 以作品目录名开头的 posix 相对路径。"""
    base = os.path.dirname(os.path.abspath(root))
    out = []
    for d, _, fs in os.walk(root):
        for f in fs:
            out.append(os.path.relpath(os.path.join(d, f), base).replace(os.sep, "/"))
    return out


def prepare(root: str, *, data: str | None = None, dry_run: bool = False, convert: bool = True) -> dict:
    """已有 vtt/srt → 当场在作品目录里生成同名 .lrc（已有同名 .lrc 不动）；
    其余缺字幕的变体组 → 选代表目录，把要识别的音频（原文件路径）写进 <data>/<key>/targets.json。不复制音频，不跑 GPU。
    convert=False：不往作品目录里写任何文件（现成字幕先不转），识别计划照常按「转完之后」的状态算并写入 targets.json。"""
    from . import lrc as lrcmod, subs
    data = data or data_dir()
    root = os.path.abspath(root)
    if not os.path.isdir(root):
        raise FileNotFoundError(f"找不到作品目录 {root}")
    base = os.path.dirname(root)
    rel = walk_rel(root)
    top = os.path.basename(root)
    converted, errors = [], []
    for it in match.plan(rel).todo:
        src = os.path.join(base, *it.dir.split("/"), it.source)
        dst = os.path.join(base, *it.dir.split("/"), it.lrc_name)
        if os.path.exists(dst):
            continue
        try:
            cues = subs.load(src)
            if not cues:
                raise ValueError("no cues")
            if not dry_run and convert:
                lrcmod.write_lrc(dst, lrcmod.to_lrc(cues))
            converted.append(posixpath.join(it.dir, it.lrc_name))
        except Exception as e:  # noqa: BLE001
            errors.append({"file": posixpath.join(it.dir, it.source), "error": repr(e)})
    rel = walk_rel(root) if not dry_run and convert else rel + converted
    tds = track_dirs(rel).get(top, {})
    key = work_key(top)
    work = os.path.join(data, key)
    tg = plan_fetch(tds)
    if tg and not dry_run:
        os.makedirs(work, exist_ok=True)
        _save_targets(work, top, base, tg)
    return {"top": top, "root": base, "converted": converted, "errors": errors, "wrote_converted": not dry_run and convert,
            "to_recognize": [{"cluster": t["cluster"], "src": t["src"], "tracks": len(t["audios"])} for t in tg],
            "work": os.path.abspath(work) if tg else None}


# ---------------------------------------------------------------- 写回音乐库

def _sha(p: str) -> str:
    with open(p, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()[:16]


def plan_push(work: str, paths: list[str], root: str | None = None) -> dict:
    """targets.json + out\\ + 音乐库现状（paths：相对库根的 posix 路径）→ 每个音轨目录要新增/覆盖/跳过的 LRC。
    已有同名 .lrc：只有本工具写过（push.json 里有 sha 记录）才覆盖，否则当人工字幕跳过。
    给了 root（库根）时再核对一次磁盘：写过之后被人改过的也当人工字幕跳过。"""
    tg = load_targets(work)
    rec = {"files": {}}
    if os.path.isfile(os.path.join(work, "push.json")):
        with open(os.path.join(work, "push.json"), encoding="utf-8") as f:
            rec = json.load(f)
    top = tg["top"]
    tds = track_dirs(paths).get(top, {})
    live = set(p[2:] if p.startswith("./") else p for p in paths)
    groups = []
    claimed: set[str] = set()          # 同一目标文件只取排名最高的源（targets 按 _rank 顺序写入）
    for t in tg["targets"]:
        odir = os.path.join(work, "out", *t["local"].split("/"))
        stems = sorted(match.split_ext(f)[0] for f in os.listdir(odir) if f.endswith(".lrc")) \
            if os.path.isdir(odir) else []
        for m in t["members"]:
            td = tds.get(m)
            if td is None:
                groups.append({"dir": m, "error": "音乐库里找不到该目录（准备之后被移动或改名了？）"})
                continue
            mp, miss = map_lrc(stems, list(_stems(td.audios).values()))
            new, over, skip, same = [], [], [], []
            for a_stem, l_stem in sorted(mp.items()):
                src = os.path.join(odir, l_stem + ".lrc")
                dev = posixpath.join(m, a_stem + ".lrc")
                if dev in claimed:
                    continue
                claimed.add(dev)
                item = {"src": src, "name": a_stem + ".lrc", "dev": dev}
                if dev not in live:
                    new.append(item)
                elif dev in rec["files"]:
                    if root and _sha(os.path.join(root, *dev.split("/"))) != rec["files"][dev]:
                        skip.append(dev)                    # 本工具写过，之后被人改过
                    elif rec["files"][dev] != _sha(src):
                        over.append(item)
                    else:
                        same.append(dev)                    # 内容没变，不用重写
                else:
                    skip.append(dev)
            groups.append({"dir": m, "new": new, "overwrite": over, "skipped_human": skip, "unchanged": same,
                           "unmatched": [a for a in miss if match.split_ext(a)[0] not in td.lrc_stems]})
    for g in groups:
        if "unmatched" in g:
            g["unmatched"] = [a for a in g["unmatched"]
                              if posixpath.join(g["dir"], match.split_ext(a)[0] + ".lrc") not in claimed]
    return {"top": top, "groups": groups}


def writeback(work: str, *, dry_run: bool = False) -> dict:
    """把 <work>/out 的 LRC 写到音乐库里对应音频旁边（targets.json 记的 root/top）。
    只做两件事：新建同名 .lrc；覆盖本工具上次写、之后没被改过的 .lrc。别的 .lrc 一律不碰。
    每个文件先写临时文件再 os.replace，写完一个记一个 sha 到 push.json。"""
    tg = load_targets(work)
    if not tg.get("root"):
        raise RuntimeError(f"{os.path.join(work, 'targets.json')} 是旧版格式，没有记音乐库位置："
                           "先重新运行 koelrc prepare <作品目录>")
    root = tg["root"]
    wdir = os.path.join(root, tg["top"])
    if not os.path.isdir(wdir):
        raise FileNotFoundError(f"找不到作品目录 {wdir}（准备之后被移动或改名了？重新运行 koelrc prepare）")
    pl = plan_push(work, walk_rel(wdir), root)
    pl.update(root=root, written=0)
    if dry_run:
        return pl
    rec_p = os.path.join(work, "push.json")
    rec = {"files": {}}
    if os.path.isfile(rec_p):
        with open(rec_p, encoding="utf-8") as f:
            rec = json.load(f)
    for g in pl["groups"]:
        for kind in ("new", "overwrite"):
            done = []
            for it in g.get(kind) or []:
                dst = os.path.join(root, *it["dev"].split("/"))
                if kind == "new" and os.path.exists(dst):   # 计划之后才出现的文件：不碰
                    g["skipped_human"].append(it["dev"])
                    continue
                tmp = dst + ".koelrc-tmp"
                shutil.copyfile(it["src"], tmp)
                os.replace(tmp, dst)
                rec["files"][it["dev"]] = _sha(it["src"])
                done.append(it)
                with open(rec_p, "w", encoding="utf-8") as f:
                    json.dump(rec, f, ensure_ascii=False, indent=1)
            if kind in g:
                g[kind] = done
            pl["written"] += len(done)
    return pl


def summarize_writeback(pl: dict) -> dict:
    """写回结果的合计，给命令行打印用。"""
    gs = [g for g in pl["groups"] if "error" not in g]
    return {"new": sum(len(g["new"]) for g in gs), "overwrite": sum(len(g["overwrite"]) for g in gs),
            "unchanged": sum(len(g["unchanged"]) for g in gs),
            "skipped_human": [d for g in gs for d in g["skipped_human"]],
            "unmatched": [posixpath.join(g["dir"], a) for g in gs for a in g["unmatched"]],
            "dirs": [(g["dir"], len(g["new"]) + len(g["overwrite"])) for g in gs if g["new"] or g["overwrite"]],
            "errors": [(g["dir"], g["error"]) for g in pl["groups"] if "error" in g]}


__all__ = ["status", "library_paths", "prepare", "writeback", "plan_push", "summarize_writeback", "local_audios",
           "load_targets", "out_root", "clusters", "track_dirs", "variant_key", "map_lrc", "work_key", "asdict"]
