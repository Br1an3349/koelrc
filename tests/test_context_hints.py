"""作品背景 context.md、领域提示 hints_file、词表候选、run --until asr、普通文本台本、doctor 与配置示例。

全部使用编造的中性内容，不联网（后端一律替换 Backend.complete）。"""
import copy
import json
import os
import tomllib

import pytest

from koelrc import cli, config as C, evaluate, glossary as G, pipeline, proofread as P, stage

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CFG = '[backend.main]\nprotocol = "openai"\nmodel = "m"\nbase_url = "http://127.0.0.1:9/v1"\n'


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    """不读开发机上真实的配置。"""
    monkeypatch.delenv(C.ENV, raising=False)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(C, "user_path", lambda: str(tmp_path / "userdir" / "config.toml"))
    P._ctx_warned.clear()


def use_cfg(tmp_path, monkeypatch, text, name="koelrc.toml"):
    p = tmp_path / "cfgdir" / name
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text, encoding="utf-8")
    monkeypatch.setenv(C.ENV, str(p))
    return p


def good(user):
    tg = [json.loads(l)["i"] for l in user.splitlines() if l.startswith('{"i"') and not l.endswith("（上下文）")]
    return json.dumps([{"i": i, "ja": f"星空{i}", "zh": f"星空{i}"} for i in tg], ensure_ascii=False)


def fake_work(tmp_path, n=3):
    work = tmp_path / "work"
    td = work / "tracks" / "01 x"
    lines = [{"id": f"01 x-{i:04d}", "start": i * 2.0, "end": i * 2.0 + 1, "ja": f"ほしぞら{i}", "src": {},
              "flags": [], "drop": None} for i in range(n)]
    stage.write(str(td / "20_asr.whisper-ja-b+asmr.json"), "asr", "h0", {"segments": [{}] * n})
    stage.write(str(td / "40_lines.json"), "clean", "h1", {"lines": lines})
    return work


# ---------------------------------------------------------------- 1. context.md
def test_context_md_goes_into_prompt_and_series_line_does_not(tmp_path):
    (tmp_path / "context.md").write_text("# 简介\nseries: 星の図書館\n主人公は司書のミナト。\n", encoding="utf-8")
    text, series = G.read_context(str(tmp_path))
    assert series == "星の図書館" and "series" not in text and "司書のミナト" in text
    ctx = P.work_context(str(tmp_path), {})
    assert "## 作品背景" in ctx and "主人公は司書のミナト。" in ctx and "星の図書館" not in ctx
    assert pipeline._series(str(tmp_path)) == "星の図書館"


def test_context_md_series_chinese_colon_and_only_first_lines(tmp_path):
    (tmp_path / "context.md").write_text("系列：灯台の島\n本文\n", encoding="utf-8")
    assert G.read_context(str(tmp_path)) == ("本文", "灯台の島")
    (tmp_path / "context.md").write_text("a\nb\nc\nd\ne\nseries: 遅すぎ\n", encoding="utf-8")
    text, series = G.read_context(str(tmp_path))
    assert series is None and "series: 遅すぎ" in text


def test_context_md_missing_is_fine(tmp_path):
    assert G.read_context(str(tmp_path)) == ("", None)
    assert P.work_context(str(tmp_path), {}) == "" and pipeline._series(str(tmp_path)) is None


def test_context_md_truncated_with_one_notice(tmp_path, capsys):
    (tmp_path / "context.md").write_text("あ" * (G.CONTEXT_MAX + 500), encoding="utf-8")
    ctx = P.work_context(str(tmp_path), {})
    P.work_context(str(tmp_path), {})
    assert ctx.count("あ") == G.CONTEXT_MAX
    assert capsys.readouterr().err.count("只用前") == 1


def test_old_metadata_json_is_ignored(tmp_path):
    (tmp_path / "metadata").mkdir()
    (tmp_path / "metadata" / "product.json").write_text(json.dumps({"series_name": "旧", "work_name": "旧作"}),
                                                        encoding="utf-8")
    assert P.work_context(str(tmp_path), {}) == "" and pipeline._series(str(tmp_path)) is None


def test_prepare_prints_hint_about_context_and_glossary(tmp_path, monkeypatch, capsys):
    from koelrc import works
    work = tmp_path / "w"
    work.mkdir()
    monkeypatch.setattr(works, "prepare", lambda d, dry_run=False: {
        "work": str(work), "converted": [], "errors": [], "to_recognize": [{"tracks": 1, "src": "x"}]})
    assert cli.main(["prepare", str(tmp_path)]) == 0
    out = capsys.readouterr().out
    assert "context.md" in out and "glossary.tsv" in out
    (work / "context.md").write_text("x", encoding="utf-8")
    (work / "glossary.tsv").write_text("a\tb\n", encoding="utf-8")
    cli.main(["prepare", str(tmp_path)])
    assert "可选，提高专名准确率" not in capsys.readouterr().out


# ---------------------------------------------------------------- 2. hints_file
def test_hints_file_relative_to_config_and_appended(tmp_path, monkeypatch):
    use_cfg(tmp_path, monkeypatch, '[proofread]\nhints_file = "hints.md"\n' + CFG)
    (tmp_path / "cfgdir" / "hints.md").write_text("常把「ほしぞら」听成「欲しそら」。\n", encoding="utf-8")
    s = P.system_for()
    assert s.startswith(P.system_prompt()) and s.endswith("常把「ほしぞら」听成「欲しそら」。")
    reqs_sys = P.Backend(C.BackendConf("b", "anthropic", "m", batch=True))
    assert P.batch_requests([{"custom_id": "t0", "lines": [{"id": "a", "start": 0, "end": 1, "asr": "x", "ja": "x",
                                                            "kana": ""}], "track": "t", "ctx": "", "gl": {}}],
                            reqs_sys)[0]["params"]["system"][0]["text"] == s


def test_hints_file_tilde(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    (tmp_path / "h.md").write_text("x", encoding="utf-8")
    cfg = C.parse(tomllib.loads('[proofread]\nhints_file = "~/h.md"\n' + CFG))
    assert cfg.hints_file == str(tmp_path / "h.md")


@pytest.mark.parametrize("line, needle", [('hints_file = "nope.md"', "不存在"), ("hints_file = 3", "hints_file")])
def test_hints_file_errors(tmp_path, monkeypatch, line, needle):
    use_cfg(tmp_path, monkeypatch, f"[proofread]\n{line}\n" + CFG)
    with pytest.raises(C.ConfigError, match=needle):
        P.chain()


def test_no_hints_means_plain_system_prompt(tmp_path, monkeypatch):
    use_cfg(tmp_path, monkeypatch, CFG)
    assert P.system_for() == P.system_prompt() and P.system_for(True, True) == P.system_prompt(True, True)


def test_hints_change_invalidates_proofread_cache(tmp_path, monkeypatch):
    from koelrc import translate
    use_cfg(tmp_path, monkeypatch, '[proofread]\nhints_file = "hints.md"\n' + CFG)
    hints = tmp_path / "cfgdir" / "hints.md"
    hints.write_text("提示一", encoding="utf-8")
    calls = []

    def complete(self, system, user, **kw):
        calls.append(system)
        return good(user)
    monkeypatch.setattr(P.Backend, "complete", complete)
    monkeypatch.setattr(translate, "ensure_loaded", lambda m: (_ for _ in ()).throw(AssertionError("no sakura")))
    work = str(fake_work(tmp_path))
    pipeline.run(work, None, from_cache=True, use_glossary=False)
    pipeline.run(work, None, from_cache=True, use_glossary=False)
    assert len(calls) == 1 and calls[0].endswith("提示一")      # 第二次命中缓存
    hints.write_text("提示二", encoding="utf-8")
    pipeline.run(work, None, from_cache=True, use_glossary=False)
    assert len(calls) == 2 and calls[1].endswith("提示二")


# ---------------------------------------------------------------- 3. glossary 候选
CTX = """series: 星の図書館
主人公は図書館の司書・ミナト。後輩のソラちゃんと一緒に『星詠みの書』を探す。
舞台は「北灯台」。ミナトは少し不器用。ソラちゃんの口癖は「ドキドキ」。お姉ちゃんも登場する。
"""


def test_context_candidates():
    c = G.context_candidates(CTX)
    assert "星詠みの書" in c and c["星詠みの書"]["why"] == G._Q
    assert "北灯台" in c
    assert "ソラ" in c and "ちゃん" in c["ソラ"]["why"]
    assert "ミナト" in c and c["ミナト"]["n"] == 2 and c["ミナト"]["ctx"]
    assert "姉" not in c and "ドキドキ" in c  # 括号里的照列（工具只出候选）；称谓前的普通名词不列


def test_noise_filter():
    assert G._noise("ドキドキ") and G._noise("フフフ") and G._noise("ハイ") and G._noise("ーー") and G._noise("ッァ")
    assert not G._noise("ミナト") and not G._noise("ササキ")


def write_asr(work, track, texts):
    stage.write(str(work / "tracks" / track / "20_asr.whisper-ja-b+asmr.json"), "asr", "h",
                {"segments": [{"start": 0, "end": 1, "text": t} for t in texts]})


def test_propose_writes_file_with_counts_context_and_exclusions(tmp_path):
    work = tmp_path / "w"
    work.mkdir()
    (work / "context.md").write_text(CTX, encoding="utf-8")
    (work / "glossary.tsv").write_text("北灯台\t北灯塔\n", encoding="utf-8")
    write_asr(work, "01 a", ["ミナトさん、こっち", "ルミナスの光", "ルミナスが", "ハイハイ"])
    write_asr(work, "02 b", ["ルミナス！", "ミナトと", "ハイ", "ハイ", "ハイ", "カノン", "カノン"])
    r = G.propose(str(work))
    md = (work / G.PROPOSE_FILE).read_text(encoding="utf-8")
    assert r["path"] == str(work / G.PROPOSE_FILE) and r["asr_lines"] == 11
    assert "`北灯台`" not in md                                    # 已在 glossary.tsv
    assert "`ミナト`：简介里 2 次，识别结果里 2 次" in md
    assert "`ルミナス`：识别结果里 3 次" in md and "ルミナスの光" in md
    assert "`カノン`" not in md and "`ハイ`" not in md              # 不到 3 次 / 停用词
    assert md.count("`ミナト`") == 1                               # 上一类已有的不在高频里重复
    assert "glossary.tsv" in md and "koelrc run --work" in md and "<Tab>" in md


def test_propose_top_n_and_no_context(tmp_path):
    work = tmp_path / "w"
    names = [f"{a}{b}ル" for a in "カキクケコ" for b in "サシスセソタ"]  # 30 个不同的片假名词
    write_asr(work, "01 a", [n for n in names for _ in range(3)])
    r = G.propose(str(work))
    assert r["asr"] == G.ASR_TOP and r["context"] == 0 and not r["has_context"]
    assert "（没有 context.md）" in (work / G.PROPOSE_FILE).read_text(encoding="utf-8")


def test_cli_glossary(tmp_path, capsys):
    work = tmp_path / "w"
    work.mkdir()
    assert cli.main(["glossary", "--work", str(work)]) == 1
    assert "--until asr" in capsys.readouterr().out
    write_asr(work, "01 a", ["ルミナス"] * 3)
    assert cli.main(["glossary", "--work", str(work)]) == 0
    out = capsys.readouterr().out
    assert G.PROPOSE_FILE in out and "下一步" in out
    with pytest.raises(SystemExit):  # 位置参数已去掉
        cli.main(["glossary", "some-id", "--work", str(work)])


# ---------------------------------------------------------------- 4. run --until asr
def fake_asr(audio, tdir, engine, vad, prompt, force=False):
    return {"inputs_hash": "h-" + os.path.basename(audio), "elapsed_s": 1.0, "duration": 10.0,
            "segments": [{"start": 0.0, "end": 1.0, "text": "こんにちは、ミナト"},
                         {"start": 2.0, "end": 3.0, "text": "abc"}]}


def fake_asrs(items, engine, vad, prompt, force=False):
    return [fake_asr(au, td, engine, vad, prompt, force) for au, td in items]


def test_until_asr_needs_no_config_and_stops(tmp_path, monkeypatch):
    monkeypatch.setattr(pipeline, "asr_stages", fake_asrs)
    monkeypatch.setattr(P, "preflight", lambda *a: (_ for _ in ()).throw(AssertionError("preflight")))
    work = tmp_path / "w"
    reps = pipeline.run(str(work), [str(tmp_path / "01 a.wav")], until="asr")
    assert reps == [{"track": "01 a", "segments": 2, "kept": 1, "dropped": 1, "asr_s": 1.0, "duration": 10.0,
                     "copies": 0}]
    assert (work / "tracks" / "01 a" / "40_lines.json").exists()
    assert not (work / "out").exists() and not list(work.rglob("45_proof*")) and not (work / "review.md").exists()


def test_cli_until_asr_prints_next_steps(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(pipeline, "asr_stages", fake_asrs)
    work = tmp_path / "w"
    assert cli.main(["run", "--work", str(work), "--audio", str(tmp_path / "01 a.wav"), "--until", "asr"]) == 0
    cap = capsys.readouterr()
    assert "没有调用云端模型" in cap.err and "koelrc glossary --work" in cap.err and "--audio" in cap.err
    assert "配置错误" not in cap.err and json.loads(cap.out)[0]["track"] == "01 a"
    assert cli.main(["run", "--work", str(work), "--from-cache", "--until", "asr"]) == 2
    with pytest.raises(SystemExit):
        cli.main(["run", "--work", str(work), "--until", "proofread"])


# ---------------------------------------------------------------- 5. 台本
def test_read_script_tsv_and_plain(tmp_path):
    tsv = tmp_path / "1.txt"
    tsv.write_text("# 表头\n1\t0\t1\tA\tこんにちは（笑）\n2\t1\t2\tB\tまたね\n", encoding="utf-8")
    assert pipeline.read_script(str(tsv)) == "こんにちは（笑）\nまたね"
    plain = tmp_path / "2.txt"
    plain.write_text("﻿ミナト：こんにちは\n\nソラ：またね\n", encoding="utf-8")
    assert pipeline.read_script(str(plain)) == "ミナト：こんにちは\n\nソラ：またね"


def test_track_script_matching_and_notices(tmp_path, capsys):
    (tmp_path / "7-2.txt").write_text("普通のテキスト台本", encoding="utf-8")
    (tmp_path / "3.txt").write_text("  \n", encoding="utf-8")
    assert pipeline.track_script(str(tmp_path), "07-2 終章") == "普通のテキスト台本"
    assert pipeline.track_script(str(tmp_path), "01 序章") is None
    assert pipeline.track_script(str(tmp_path), "おまけ") is None
    assert pipeline.track_script(str(tmp_path), "03 x") is None
    assert pipeline.track_script(None, "01 序章") is None
    err = capsys.readouterr().err
    assert "没有 1.txt" in err and "没有轨号" in err and "3.txt 是空的" in err


def test_plain_script_reaches_proofread_prompt(tmp_path, monkeypatch):
    from koelrc import translate
    use_cfg(tmp_path, monkeypatch, CFG)
    sd = tmp_path / "scripts"
    sd.mkdir()
    (sd / "1.txt").write_text("台本にだけある名前：ミナト", encoding="utf-8")
    seen = []
    monkeypatch.setattr(P.Backend, "complete", lambda self, s, u, **kw: seen.append(u) or good(u))
    monkeypatch.setattr(translate, "ensure_loaded", lambda m: (_ for _ in ()).throw(AssertionError("no sakura")))
    pipeline.run(str(fake_work(tmp_path)), None, from_cache=True, use_glossary=False, script_dir=str(sd))
    assert seen and "台本にだけある名前：ミナト" in seen[0]


def test_eval_requires_strict_format(tmp_path, capsys):
    plain = tmp_path / "1.txt"
    plain.write_text("普通の台本\n", encoding="utf-8")
    with pytest.raises(ValueError, match="五列"):
        evaluate.script_text(str(plain))
    rc = cli.main(["eval", "--work", str(tmp_path / "w"), "--scripts", str(tmp_path), "--audio",
                   str(tmp_path / "01 a.wav")])
    assert rc == 2 and "五列" in capsys.readouterr().err


def test_cli_script_dir_must_exist(tmp_path, capsys):
    rc = cli.main(["run", "--work", str(tmp_path), "--audio", str(tmp_path / "a.wav"), "--script-dir",
                   str(tmp_path / "nope")])
    assert rc == 2 and "不存在" in capsys.readouterr().err


# ---------------------------------------------------------------- 6. doctor
def test_doctor_unconfigured(capsys):
    from koelrc import doctor
    assert doctor.check_proofread() is False
    out = capsys.readouterr().out
    assert "[FAIL] 配置文件" in out and "怎么修" in out and "examples/config.example.toml" in out and C.user_path() in out


def test_doctor_reports_chain_keys_and_sdk(tmp_path, monkeypatch, capsys):
    from koelrc import doctor
    use_cfg(tmp_path, monkeypatch, '[proofread]\nchain = ["a", "b"]\n'
            '[backend.a]\nprotocol = "anthropic"\nmodel = "m1"\napi_key_env = "KOELRC_T_DOC"\n'
            '[backend.b]\nprotocol = "openai"\nmodel = "m2"\nbase_url = "http://127.0.0.1:9/v1"\n')
    monkeypatch.delenv("KOELRC_T_DOC", raising=False)
    monkeypatch.setattr(P.Backend, "_make", lambda self: (_ for _ in ()).throw(AssertionError("no client")))
    assert doctor.check_proofread() is True     # b 不需要 key，能用
    out = capsys.readouterr().out
    assert "a → b" in out and "[WARN] [backend.a]" in out and "KOELRC_T_DOC" in out and "不需要（本地服务）" in out
    monkeypatch.setattr(doctor, "_has", lambda m: m != "openai")
    assert doctor.check_proofread() is False
    out = capsys.readouterr().out
    assert "pip install openai" in out and "[FAIL] 能用的后端：一个也没有" in out


def test_doctor_offline_fallback_optional(tmp_path, monkeypatch, capsys):
    from koelrc import doctor, translate
    monkeypatch.setattr(translate, "lms_path", lambda: "/nonexistent/lms")
    monkeypatch.setattr(doctor.shutil, "which", lambda x: None)
    rep = doctor.Report()
    doctor.check_offline(rep)
    assert all(c["status"] != "fail" for c in rep.checks)
    use_cfg(tmp_path, monkeypatch, "[sakura]\nenabled = true\n" + CFG)
    doctor.check_offline()
    out = capsys.readouterr().out
    assert "[WARN]" in out and "[FAIL]" not in out


# ---------------------------------------------------------------- 7. 配置示例
def test_example_config_parses_and_matches_docstring():
    path = os.path.join(ROOT, "examples", "config.example.toml")
    with open(path, "rb") as f:
        data = tomllib.load(f)
    doc = C.__doc__
    a = doc.index("```toml") + 7
    assert data == tomllib.loads(doc[a: doc.index("```", a)])
    with pytest.raises(C.ConfigError):
        C.parse(data, path)
    filled = copy.deepcopy(data)
    filled["backend"]["main"]["model"] = "claude-haiku-4-5-20251001"
    cfg = C.parse(filled, path)
    assert cfg.chain == ("main",) and cfg.hints_file == ""
    assert cfg.asr.engine == "whisper-ja-b" and cfg.sakura.enabled is False


def test_hints_example_exists_and_usable(tmp_path, monkeypatch):
    h = os.path.join(ROOT, "examples", "hints.example.md")
    use_cfg(tmp_path, monkeypatch, f"[proofread]\nhints_file = {json.dumps(h)}\n" + CFG)
    assert "常把" in P.system_for()


def test_series_name_allows_dots_and_colons_but_not_paths():
    """系列名只拦能跳出 series 目录的写法；标题里常见的省略号、冒号照常可用。"""
    from koelrc.config import ConfigError
    for ok in ("星の図書館", "あの...の話", "a..b", "Re:Zero", "：全角"):
        assert G._check_series(f" {ok} ") == ok
    for bad in ("", "  ", ".", "..", "../x", "a/b", "a" + chr(92) + "b", ".." + chr(92) + "x"):
        with pytest.raises(ConfigError):
            G._check_series(bad)
    if os.name == "nt":
        with pytest.raises(ConfigError):
            G._check_series("C:x")


def test_doctor_warns_where_keys_go(tmp_path, monkeypatch, capsys):
    """没写 key 来源时：局域网免 key 服务照常能用但给提醒；默认环境变量里的 key 要发给非官方地址时，写明发给谁。"""
    from koelrc import doctor
    use_cfg(tmp_path, monkeypatch, """[proofread]
chain = ["lan", "relay", "off", "ant"]
[backend.lan]
protocol = "openai"
model = "m"
base_url = "http://192.168.1.20:8080/v1"
[backend.relay]
protocol = "openai"
model = "m"
base_url = "https://user:pw@relay.example/v1?t=1"
[backend.off]
protocol = "openai"
model = "m"
[backend.ant]
protocol = "anthropic"
model = "m"
base_url = "https://relay.example/anthropic"
""")
    for v in ("OPENAI_API_KEY", "OPENAI_BASE_URL", "ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "ANTHROPIC_BASE_URL"):
        monkeypatch.delenv(v, raising=False)
    monkeypatch.setattr(P.Backend, "_make", lambda self: (_ for _ in ()).throw(AssertionError("no client")))

    def rows():
        rep = doctor.Report()
        doctor.check_proofread(rep)
        capsys.readouterr()
        return {c["id"]: c for c in rep.checks}

    r = rows()
    lan = r["proofread.backend.lan.key"]
    assert lan["status"] == "warn" and "免 key" in lan["message"] and lan["data"]["keyless"] is True
    assert r["proofread.backend.relay.key"]["data"].get("keyless") is True
    assert "会被跳过" in r["proofread.backend.off.key"]["message"]   # 官方地址没有 key：不能用
    assert "发给" not in r["proofread.backend.ant.key"]["message"]
    assert r["proofread.usable"]["data"]["usable"] == ["lan", "relay", "ant"]

    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test")
    r = rows()
    relay = r["proofread.backend.relay.key"]
    assert relay["status"] == "warn" and relay["data"]["sent_to"] == "https://relay.example"
    assert "OPENAI_API_KEY 里的 key 会发给 https://relay.example" in relay["message"] and "pw" not in relay["message"]
    assert r["proofread.backend.lan.key"]["data"]["sent_to"] == "http://192.168.1.20:8080"
    assert r["proofread.backend.off.key"]["status"] == "ok"           # 官方地址用默认环境变量：正常
    assert r["proofread.backend.ant.key"]["data"]["sent_to"] == "https://relay.example"
    assert "sk-" not in json.dumps(list(r.values()), ensure_ascii=False)
