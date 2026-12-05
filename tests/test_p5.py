import json
import os

from koelrc import works


def P(*xs):
    return list(xs)


LIBRARY = P(
    "DramaA/DramaA［本篇］/01 序.mp3", "DramaA/DramaA［本篇］/02 二.mp3", "DramaA/DramaA［本篇］/05 五.mp3",
    "DramaA/DramaA［本篇］/DramaA［无音效］/05 五.mp3",
    "W/X［有音效］/01 a.mp3", "W/X［有音效］/02 b.mp3", "W/X［有音效］/02 b.wav",
    "W/X［无音效］/01 a.mp3", "W/X［无音效］/02 b.mp3", "W/X［无音效］/01 a.lrc",
    "W/X［特典］/01 t.mp3",
    "W/附赠［附赠·有音效］/bonus SE.mp3", "W/附赠［附赠·无音效］/bonus noSE.mp3",
    "根目录散文件.mp3",
)


def test_variant_key_and_clusters():
    assert works.variant_key("a/X［有音效］") == works.variant_key("b/X［无音效·左右反转］")
    assert works.variant_key("X［本篇］") != works.variant_key("X［特典］")
    # 父目录是变体标记、叶目录是内容：同组；父目录是内容（分碟）、叶目录是变体标记：不同组
    assert works.variant_key("W/有音效/本篇") == works.variant_key("W/无音效/本篇")
    assert works.variant_key("W/CD1/无音效") != works.variant_key("W/CD2/无音效")
    assert works.variant_key("W/CD1/无音效") == works.variant_key("W/CD1/有音效")
    tds = works.track_dirs(LIBRARY)
    assert set(tds) == {"DramaA", "W"}
    cs = {c.key: c for c in works.clusters(tds["W"])}
    assert len(cs) == 3
    x = next(c for c in cs.values() if len(c.dirs) == 2 and "X" in c.pick)
    assert x.pick == "W/X［无音效］"            # 轨数相同时无音效优先
    assert works.work_key("WORK001 示例广播剧（mp3）") == "WORK001 示例广播剧(mp3)"
    assert works.work_key("RJ123456 示例剧集（mp3）") == "RJ123456"
    assert works.work_key("星光学院日常") == "星光学院日常"


def test_plan_fetch_covers_all_tracks_and_dedupes_wav():
    tg = works.plan_fetch(works.track_dirs(LIBRARY)["DramaA"])
    assert len(tg) == 1 and tg[0]["src"] == "DramaA/DramaA［本篇］"   # 轨多的目录优先，不会漏掉本篇独有的轨
    assert tg[0]["audios"] == ["01 序.mp3", "02 二.mp3", "05 五.mp3"]
    w = {t["src"]: t for t in works.plan_fetch(works.track_dirs(LIBRARY)["W"])}
    # X 组：无音效目录缺 02，有音效目录缺 01、02 → 只从无音效拉 01、02，且 02 只拉 mp3
    assert w["W/X［无音效］"]["audios"] == ["01 a.mp3", "02 b.mp3"]
    assert "W/X［有音效］" not in w
    bonus = [t for t in w.values() if "附赠" in t["src"]]
    assert len(bonus) == 1 and len(bonus[0]["audios"]) == 1          # 两边各一轨，互相映射


def test_map_lrc():
    got, miss = works.map_lrc(["01 序章", "02 前奏"], ["01 プロローグ.mp3", "02 前奏曲.wav", "03 x.mp3"])
    assert got == {"01 プロローグ": "01 序章", "02 前奏曲": "02 前奏"} and miss == ["03 x.mp3"]


def test_plan_push_skips_human_and_overwrites_own(tmp_path):
    work = tmp_path / "W"
    out = work / "out" / "X［无音效］"
    out.mkdir(parents=True)
    (out / "01 a.lrc").write_text("[00:00.00]甲\r\n", encoding="utf-8")
    (out / "02 b.lrc").write_text("[00:00.00]乙\r\n", encoding="utf-8")
    tg = works.plan_fetch(works.track_dirs(LIBRARY)["W"])
    json.dump({"top": "W", "targets": tg}, open(work / "targets.json", "w", encoding="utf-8"), ensure_ascii=False)
    paths = LIBRARY + ["W/X［有音效］/02 b.lrc"]       # 目标上已有：无音效/01 a.lrc（人工）、有音效/02 b.lrc（我们推过）
    json.dump({"files": {"W/X［有音效］/02 b.lrc": "old"}}, open(work / "push.json", "w"))
    pl = works.plan_push(str(work), paths)
    g = {x["dir"]: x for x in pl["groups"]}
    assert [i["name"] for i in g["W/X［无音效］"]["new"]] == ["02 b.lrc"]
    assert g["W/X［无音效］"]["skipped_human"] == ["W/X［无音效］/01 a.lrc"]
    assert [i["name"] for i in g["W/X［有音效］"]["new"]] == ["01 a.lrc"]
    assert [i["name"] for i in g["W/X［有音效］"]["overwrite"]] == ["02 b.lrc"]


def test_prepare_converts_and_records_source_paths(tmp_path):
    root = tmp_path / "lib" / "WORK002 测试"
    a = root / "本篇"
    a.mkdir(parents=True)
    (a / "01 x.mp3").write_bytes(b"\0" * 10)
    (a / "01 x.vtt").write_text("WEBVTT\n\n00:00:01.000 --> 00:00:02.000\n你好\n", encoding="utf-8")
    (a / "02 y.mp3").write_bytes(b"\0" * 10)
    data = tmp_path / "subs"
    r = works.prepare(str(root), data=str(data))
    assert r["converted"] == ["WORK002 测试/本篇/01 x.lrc"]
    assert (a / "01 x.lrc").read_text(encoding="utf-8").startswith("[00:01.00]你好")
    assert r["to_recognize"] == [{"cluster": works.variant_key("本篇"), "src": "WORK002 测试/本篇", "tracks": 1}]
    work = data / "WORK002 测试"
    assert not (work / "audio").exists()                               # 不复制音频
    tg = json.load(open(work / "targets.json", encoding="utf-8"))
    assert tg["root"] == str(tmp_path / "lib") and tg["top"] == "WORK002 测试" and tg["targets"][0]["local"] == "本篇"
    assert works.local_audios(str(work)) == [str(a / "02 y.mp3")]      # 原地读
    assert works.out_root(str(work)) == str(root)
    assert not (data / "_queue.jsonl").exists()


def test_dedupe_variants_by_name_and_duration(monkeypatch):
    from koelrc import pipeline
    dur = {"a/DramaB［无音效］/01.x.wav": 600.0, "a/DramaB［本篇］/01.x.wav": 600.4,
           "a/DramaB［有音效］/01.x.wav": 599.8, "a/DramaB［本篇］/02.y.wav": 300.0,
           "a/DramaB［无音效］/02.y.wav": 300.2,
           # 同名不同内容（访谈）：时长差得多 → 各跑各的，轨目录不撞名
           "a/访谈A/free talk.wav": 400.0, "a/访谈B/free talk.wav": 520.0}
    monkeypatch.setattr(pipeline, "probe_s", lambda p: dur[p.replace(os.sep, "/")])
    order = ["a/DramaB［本篇］/01.x.wav", "a/DramaB［无音效］/01.x.wav", "a/DramaB［有音效］/01.x.wav",
             "a/DramaB［本篇］/02.y.wav", "a/DramaB［无音效］/02.y.wav", "a/访谈A/free talk.wav", "a/访谈B/free talk.wav"]
    g = pipeline.dedupe(order)
    assert [x["name"] for x in g] == ["01.x", "02.y", "free talk", "free talk~2"]
    assert g[0]["rep"] == "a/DramaB［无音效］/01.x.wav"          # 无音效版当代表
    assert sorted(g[0]["dups"]) == ["a/DramaB［有音效］/01.x.wav", "a/DramaB［本篇］/01.x.wav"]
    assert g[1]["rep"] == "a/DramaB［无音效］/02.y.wav" and g[1]["dups"] == ["a/DramaB［本篇］/02.y.wav"]
    assert g[2]["dups"] == [] and g[3]["dups"] == []


def test_dedupe_marker_in_track_name_leaves_no_brackets(monkeypatch):
    # 轨名自带「（轻声水音版）」，去标记后不能剩一对空括号
    from koelrc import pipeline
    monkeypatch.setattr(pipeline, "probe_s", lambda p: 2635.7 if "轻声" not in p else 2636.7)
    g = pipeline.dedupe(["w/［本篇］/第2部_空间.mp3", "w/［轻声水音版］/第2部_空间（轻声水音版）.mp3"])
    assert len(g) == 1 and len(g[0]["dups"]) == 1


def test_dedupe_unknown_duration_never_merges(monkeypatch):
    from koelrc import pipeline
    monkeypatch.setattr(pipeline, "probe_s", lambda p: None)
    g = pipeline.dedupe(["x/［无音效］/01.wav", "x/［有音效］/01.wav"])
    assert len(g) == 2 and g[1]["name"] == "01~2"
