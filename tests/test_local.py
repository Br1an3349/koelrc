"""本地闭环：prepare → run（原地读音频）→ writeback 写回音乐库；status 扫库；sub 一键。全部只用 tmp_path 下编造的目录。"""
import json
import os

import pytest

from koelrc import cli, pipeline, works

VTT = "WEBVTT\n\n00:00:01.000 --> 00:00:02.000\n你好\n"


def _touch(p, data=b"\0" * 10):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(data)
    return p


def _library(tmp_path):
    """lib/W：X［有音效］/X［无音效］ 两个变体目录各 2 轨；无音效/01 a.lrc 是人工字幕。"""
    lib = tmp_path / "lib"
    for d in ("X［有音效］", "X［无音效］"):
        for n in ("01 a.mp3", "02 b.mp3"):
            _touch(lib / "W" / d / n)
    (lib / "W" / "X［无音效］" / "01 a.lrc").write_text("[00:00.00]人工\r\n", encoding="utf-8", newline="")
    return lib


def _fake_out(work, text):
    o = work / "out" / "X［无音效］"
    o.mkdir(parents=True, exist_ok=True)
    for n in ("01 a", "02 b"):
        (o / f"{n}.lrc").write_text(f"[00:00.00]{text}{n}\r\n", encoding="utf-8", newline="")


def _rd(p):
    return p.read_bytes().decode("utf-8")


# ---------------------------------------------------------------- writeback
def test_writeback_new_skips_human_and_dry_run(tmp_path):
    lib = _library(tmp_path)
    r = works.prepare(str(lib / "W"), data=str(tmp_path / "data"))
    work = tmp_path / "data" / "W"
    assert r["work"] == str(work)
    _fake_out(work, "甲")
    pl = works.writeback(str(work), dry_run=True)
    s = works.summarize_writeback(pl)
    assert s["new"] == 3 and s["skipped_human"] == ["W/X［无音效］/01 a.lrc"]
    assert not (lib / "W" / "X［有音效］" / "01 a.lrc").exists() and not (work / "push.json").exists()  # dry-run 不落盘
    pl = works.writeback(str(work))
    assert pl["written"] == 3
    assert _rd(lib / "W" / "X［有音效］" / "01 a.lrc") == "[00:00.00]甲01 a\r\n"
    assert _rd(lib / "W" / "X［有音效］" / "02 b.lrc") == "[00:00.00]甲02 b\r\n"
    assert _rd(lib / "W" / "X［无音效］" / "02 b.lrc") == "[00:00.00]甲02 b\r\n"
    assert _rd(lib / "W" / "X［无音效］" / "01 a.lrc") == "[00:00.00]人工\r\n"       # 人工字幕不动
    assert not list(lib.rglob("*.koelrc-tmp"))
    assert len(json.load(open(work / "push.json", encoding="utf-8", newline=""))["files"]) == 3


def test_writeback_overwrites_own_but_not_edited(tmp_path):
    lib = _library(tmp_path)
    works.prepare(str(lib / "W"), data=str(tmp_path / "data"))
    work = tmp_path / "data" / "W"
    _fake_out(work, "甲")
    works.writeback(str(work))
    s = works.summarize_writeback(works.writeback(str(work)))      # 内容没变：什么都不写
    assert s["new"] == 0 and s["overwrite"] == 0 and s["unchanged"] == 3
    edited = lib / "W" / "X［有音效］" / "01 a.lrc"
    edited.write_text("[00:00.00]我改过\r\n", encoding="utf-8", newline="")       # 用户手改了本工具写的文件
    _fake_out(work, "乙")
    s = works.summarize_writeback(works.writeback(str(work)))
    assert s["overwrite"] == 2 and "W/X［有音效］/01 a.lrc" in s["skipped_human"]
    assert _rd(edited) == "[00:00.00]我改过\r\n"
    assert _rd(lib / "W" / "X［有音效］" / "02 b.lrc") == "[00:00.00]乙02 b\r\n"
    assert _rd(lib / "W" / "X［无音效］" / "01 a.lrc") == "[00:00.00]人工\r\n"


def test_writeback_legacy_targets_refused(tmp_path):
    work = tmp_path / "w"
    work.mkdir()
    (work / "targets.json").write_text(json.dumps({"top": "W", "targets": []}), encoding="utf-8", newline="")
    with pytest.raises(RuntimeError, match="prepare"):
        works.writeback(str(work))


# ---------------------------------------------------------------- status
def test_status_states(tmp_path, monkeypatch, capsys):
    lib = tmp_path / "lib"
    _touch(lib / "Done" / "01.mp3")
    (lib / "Done" / "01.lrc").write_text("[00:00.00]x\r\n", encoding="utf-8", newline="")
    _touch(lib / "Vtt" / "01.mp3")
    (lib / "Vtt" / "01.vtt").write_text(VTT, encoding="utf-8", newline="")
    for d in ("A［有音效］", "A［无音效］"):
        _touch(lib / "Todo" / d / "01.mp3")
    data = tmp_path / "data"
    (data / "Todo" / "out" / "A［无音效］").mkdir(parents=True)
    (data / "Todo" / "out" / "A［无音效］" / "01.lrc").write_text("x", encoding="utf-8", newline="")
    rows = {r["top"]: r for r in works.status(works.library_paths(str(lib)), data=str(data))}
    assert rows["Done"]["missing_lrc"] == 0 and rows["Done"]["work_dir"] is None
    assert rows["Vtt"]["missing_lrc"] == 1 and rows["Vtt"]["convertible"] == 1
    assert rows["Vtt"]["to_recognize"] == []                        # 转完 vtt 就齐了，不用识别
    t = rows["Todo"]
    assert t["missing_lrc"] == 2 and len(t["groups"]) == 1 and len(t["groups"][0]["dirs"]) == 2
    assert [d["dir"] for d in t["groups"][0]["dirs"] if d["recognize_from"]] == ["Todo/A［无音效］"]
    assert t["to_recognize"][0]["tracks"] == 1
    assert t["exported"] == 1 and t["written_back"] == 0 and t["work_dir"]
    monkeypatch.setenv("KOELRC_DATA_DIR", str(data))
    assert cli.main(["status", str(lib)]) == 0
    out = capsys.readouterr().out
    assert "[齐全] Done" in out and "[缺 2/2] Todo" in out and "可直接转 LRC" in out and "koelrc sub" in out
    assert cli.main(["status", str(lib), "--json"]) == 0
    assert len(json.loads(capsys.readouterr().out)["works"]) == 3


# ---------------------------------------------------------------- 原地读 + --from-cache 的导出目录
def _stub_backends(monkeypatch, tmp_path):
    from koelrc import proofread as P, stage
    monkeypatch.setattr(pipeline, "probe_s", lambda p: None)
    monkeypatch.setattr(pipeline, "asr_stages", lambda items, *a, **k: [stage.write(
        os.path.join(td, "20_asr.t.json"), "asr", "h0",
        {"segments": [{"start": 0.0, "end": 1.0, "text": "すきです"}]}) for _, td in items])

    def complete(self, system, user, **kw):
        ids = [json.loads(l)["i"] for l in user.splitlines() if l.startswith('{"i"') and not l.endswith("（上下文）")]
        return json.dumps([{"i": i, "ja": "すきです", "zh": "喜欢"} for i in ids], ensure_ascii=False)
    monkeypatch.setattr(P.Backend, "complete", complete)
    cfg = tmp_path / "koelrc.toml"       # 校对后端来自配置文件：给一个不要 key 的本地后端（同 test_debts）
    cfg.write_text('[backend.t]\nprotocol = "openai"\nmodel = "m"\nbase_url = "http://127.0.0.1:9/v1"\n',
                   encoding="utf-8", newline="")
    monkeypatch.setenv("KOELRC_CONFIG", str(cfg))


def _outs(work):
    return sorted(os.path.relpath(p, work / "out").replace(os.sep, "/") for p in map(str, (work / "out").rglob("*.lrc")))


def test_in_place_export_matches_targets_and_from_cache(tmp_path, monkeypatch):
    _stub_backends(monkeypatch, tmp_path)
    lib = tmp_path / "lib"
    _touch(lib / "W" / "Disc" / "无音效" / "01.wav")                # 嵌套两层
    _touch(lib / "W" / "特典" / "02.wav")
    _touch(lib / "W" / "00.wav")                                   # 作品目录本身也有音频
    works.prepare(str(lib / "W"), data=str(tmp_path / "data"))
    work = tmp_path / "data" / "W"
    locals_ = {t["local"] for t in works.load_targets(str(work))["targets"]}
    assert locals_ == {"Disc/无音效", "特典", "W"}
    pipeline.run(str(work), works.local_audios(str(work)), use_glossary=False, out_root=works.out_root(str(work)))
    want = ["Disc/无音效/01.lrc", "W/00.lrc", "特典/02.lrc"]
    assert _outs(work) == want and {o.rsplit("/", 1)[0] for o in want} == locals_
    s = works.summarize_writeback(works.writeback(str(work), dry_run=True))
    assert s["new"] == 3 and not s["unmatched"]                     # 导出 → 写回 一一对上
    pipeline.run(str(work), None, use_glossary=False, from_cache=True)
    assert _outs(work) == want                                      # 按旧 LRC 定位，位置不变
    for p in (work / "out").rglob("*.lrc"):
        p.unlink()
    for p in lib.rglob("*.wav"):                                    # 音频不在了也能重跑
        p.unlink()
    pipeline.run(str(work), None, use_glossary=False, from_cache=True)
    assert _outs(work) == want                                      # 找不到旧 LRC 时按 targets 的 local 导出


# ---------------------------------------------------------------- sub
def test_sub_end_to_end(tmp_path, monkeypatch, capsys):
    _stub_backends(monkeypatch, tmp_path)
    lib = _library(tmp_path)
    (lib / "W" / "特典" / "t.vtt").parent.mkdir(parents=True)
    _touch(lib / "W" / "特典" / "t.mp3")
    (lib / "W" / "特典" / "t.vtt").write_text(VTT, encoding="utf-8", newline="")
    monkeypatch.setenv("KOELRC_DATA_DIR", str(tmp_path / "data"))
    assert cli.main(["sub", str(lib / "W")]) == 0
    out = capsys.readouterr().out
    for d, n in (("X［有音效］", "01 a"), ("X［有音效］", "02 b"), ("X［无音效］", "02 b")):
        assert "喜欢" in _rd(lib / "W" / d / f"{n}.lrc")
    assert _rd(lib / "W" / "X［无音效］" / "01 a.lrc") == "[00:00.00]人工\r\n"
    assert _rd(lib / "W" / "特典" / "t.lrc").startswith("[00:01.00]你好")
    assert "1 个现成的 vtt/srt" in out and "新建 3 个 LRC" in out and "review.md" in out and "人工字幕" in out
    # 再跑一次：都有字幕了，正常结束
    assert cli.main(["sub", str(lib / "W")]) == 0
    assert "没有需要识别的" in capsys.readouterr().out


def test_sub_no_writeback(tmp_path, monkeypatch, capsys):
    _stub_backends(monkeypatch, tmp_path)
    lib = _library(tmp_path)
    monkeypatch.setenv("KOELRC_DATA_DIR", str(tmp_path / "data"))
    assert cli.main(["sub", str(lib / "W"), "--no-writeback"]) == 0
    assert not (lib / "W" / "X［有音效］" / "01 a.lrc").exists()
    assert (tmp_path / "data" / "W" / "out" / "X［无音效］" / "02 b.lrc").is_file()
    assert "koelrc writeback" in capsys.readouterr().out


def test_sub_all_subtitled_is_ok(tmp_path, monkeypatch, capsys):
    lib = tmp_path / "lib"
    _touch(lib / "W" / "01.mp3")
    (lib / "W" / "01.lrc").write_text("[00:00.00]x\r\n", encoding="utf-8", newline="")
    monkeypatch.setenv("KOELRC_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setattr(pipeline, "run", lambda *a, **k: pytest.fail("不该识别"))
    assert cli.main(["sub", str(lib / "W")]) == 0
    assert "没有需要识别的" in capsys.readouterr().out and not (tmp_path / "data").exists()


def test_sub_failure_says_where_it_stopped(tmp_path, monkeypatch, capsys):
    lib = _library(tmp_path)
    monkeypatch.setenv("KOELRC_DATA_DIR", str(tmp_path / "data"))

    def boom(*a, **k):
        raise RuntimeError("没有配置 key")
    monkeypatch.setattr(pipeline, "run", boom)
    assert cli.main(["sub", str(lib / "W")]) == 1
    err = capsys.readouterr().err
    assert "第 2 步" in err and "没有配置 key" in err and "不会重复花钱" in err and "targets.json" in err
    assert not (lib / "W" / "X［有音效］" / "01 a.lrc").exists()


def test_sub_config_error_before_recognition(tmp_path, monkeypatch, capsys):
    from koelrc.config import ConfigError
    lib = _library(tmp_path)
    monkeypatch.setenv("KOELRC_DATA_DIR", str(tmp_path / "data"))

    def boom(*a, **k):
        raise ConfigError("还没配置校对模型")
    monkeypatch.setattr(pipeline, "run", boom)
    assert cli.main(["sub", str(lib / "W")]) == 1
    err = capsys.readouterr().err
    assert "开始之前" in err and "还没配置校对模型" in err and "没有调用云端模型" in err


def test_help_lists_local_commands():
    import subprocess
    import sys
    env = dict(os.environ, PYTHONPATH=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
    out = subprocess.run([sys.executable, "-m", "koelrc", "--help"], capture_output=True, env=env, timeout=60).stdout.decode("utf-8")
    for c in ("sub", "status", "prepare", "run", "writeback"):
        assert c in out
    ver = subprocess.run([sys.executable, "-m", "koelrc", "--version"], capture_output=True, env=env, timeout=60)
    assert ver.returncode == 0 and "koelrc" in ver.stdout.decode("utf-8")
