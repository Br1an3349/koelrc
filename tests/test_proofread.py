import json

import pytest

from koelrc import config as C, glossary, proofread as P

# 测试用的两个假后端（不联网：所有测试都注入 caller 或替换 Backend.complete）
TEST_CONFIG = """
[proofread]
chain = ["main", "backup"]

[backend.main]
protocol = "anthropic"
model = "test-anthropic-model"
api_key_env = "KOELRC_TEST_KEY_MAIN"
effort = "low"
price = [0.1, 0.5]

[backend.backup]
protocol = "openai"
model = "test-openai-model"
base_url = "http://127.0.0.1:9/v1"
api_key_env = "KOELRC_TEST_KEY_BACKUP"
"""


@pytest.fixture(autouse=True)
def two_backends(tmp_path_factory, monkeypatch):
    p = tmp_path_factory.mktemp("cfg") / "koelrc.toml"
    p.write_text(TEST_CONFIG, encoding="utf-8")
    monkeypatch.setenv(C.ENV, str(p))
    monkeypatch.setenv("KOELRC_TEST_KEY_MAIN", "test-key")
    monkeypatch.setenv("KOELRC_TEST_KEY_BACKUP", "test-key")


def mk(n, start=0.0):
    return [{"id": f"t-{i:04d}", "start": start + i * 2.0, "end": start + i * 2.0 + 1.5,
             "asr": f"みさき{i}", "ja": f"みさき{i}", "kana": f"みさき{i}"} for i in range(n)]


def good(user, fix=lambda i: f"美咲{i}"):
    """从 user prompt 里找出要输出的行号，按规矩回答。"""
    tg = [json.loads(l)["i"] for l in user.splitlines() if l.startswith('{"i"') and not l.endswith("（上下文）")]
    return json.dumps([{"i": i, "ja": fix(i), "zh": f"美咲{i}"} for i in tg], ensure_ascii=False)


def test_kana_lines_keeps_asr_and_reading():
    pytest.importorskip("pykakasi")
    src = [{"id": "a", "start": 0, "end": 1, "ja": "美咲", "ja_raw": "ミサキ"}]
    kl = P.kana_lines(src, with_kana=True)
    assert kl[0]["asr"] == "ミサキ" and kl[0]["ja"] == "美咲" and kl[0]["kana"] == "みさき"


def test_kana_lines_default_needs_no_pykakasi(monkeypatch):
    monkeypatch.setattr(P, "kana", lambda t: (_ for _ in ()).throw(AssertionError("kana() must not be called")))
    kl = P.kana_lines([{"id": "a", "start": 0, "end": 1, "ja": "美咲", "ja_raw": "ミサキ"}])
    assert kl[0]["asr"] == "ミサキ" and kl[0]["ja"] == "美咲" and kl[0]["kana"] == ""


def test_happy_path_aligned_and_diff():
    calls = []

    def caller(b, s, u):
        calls.append(b.name)
        return good(u)
    res, meta = P.proofread_track(mk(10), track="t", ctx="", gl={}, primary="backup", caller=caller)
    assert [r["ja"] for r in res] == [f"美咲{i}" for i in range(10)]
    assert all(r["by"] == "backup" and "proofread_changed" in r["flags"] for r in res)
    assert calls == ["backup"] and meta["stats"]["first_try_ok"] == 1
    assert "→ **美咲0**" in P.diff_md("t", mk(10), res)


def test_context_lines_not_requested():
    seen = []
    lines = mk(70)

    def caller(b, s, u):
        seen.append(u)
        return good(u)
    res, _ = P.proofread_track(lines, track="t", ctx="", gl={}, caller=caller, chunk_lines=60)
    assert len(seen) == 2 and all(r["zh"] for r in res)
    assert "i=60…69 共 10 行" in seen[1] and '{"i": 52,' in seen[1]  # 前 8 行作上下文


def test_dropped_line_retried_then_split():
    n = {"c": 0}

    def caller(b, s, u):
        n["c"] += 1
        out = json.loads(good(u))
        if len(out) > 3:  # 大段总是漏一行，拆小后才对
            out = out[:-1]
        return json.dumps(out, ensure_ascii=False)
    res, meta = P.proofread_track(mk(6), track="t", ctx="", gl={}, caller=caller)
    assert all(r["zh"] for r in res)
    errs = [a for a in meta["attempts"] if a["error"]]
    assert errs[0]["how"] == "chunk" and errs[1]["how"] == "retry" and "line_ids" in errs[0]["error"]


def test_refusal_switches_to_fallback():
    calls = []

    def caller(b, s, u):
        calls.append(b.name)
        if b.name == "main":
            raise P.Refused("primary refusal")
        return good(u)
    res, meta = P.proofread_track(mk(5), track="t", ctx="", gl={}, primary="main", caller=caller)
    assert calls == ["main", "backup"]  # 不在主后端重试/拆半，直接切备用后端
    assert all(r["by"] == "backup" and r["zh"] and "proofread_refused" not in r["flags"] for r in res)
    assert meta["stats"]["refused_lines"] == 0 and meta["stats"]["fallback"] == 1
    assert meta["attempts"][0]["error"].startswith("refused:")


def test_refusal_text_without_json_switches_backend():
    calls = []

    def caller(b, s, u):
        calls.append(b.name)
        return "抱歉，我无法协助处理这类内容。" if b.name == "main" else good(u)
    res, meta = P.proofread_track(mk(3), track="t", ctx="", gl={}, primary="main", caller=caller)
    assert calls == ["main", "backup"]
    assert all(r["by"] == "backup" and r["zh"] for r in res)
    assert meta["stats"]["fallback"] == 1


def test_techfail_switches_backend():
    def caller(b, s, u):
        if b.name == "main":
            raise P.TechFail("primary empty output")
        return good(u)
    res, meta = P.proofread_track(mk(5), track="t", ctx="", gl={}, primary="main", caller=caller)
    assert all(r["by"] == "backup" for r in res) and meta["stats"]["fallback"] == 1


def test_refused_mid_split_switches_backend():
    calls = []

    def caller(b, s, u):
        calls.append(b.name)
        if b.name == "main":
            out = json.loads(good(u))
            if len(out) > 3:
                return json.dumps(out[:-1], ensure_ascii=False)  # 大段漏行 → 拆半
            raise P.Refused("refused on smaller piece")
        return good(u)
    res, meta = P.proofread_track(mk(6), track="t", ctx="", gl={}, primary="main", caller=caller)
    assert all(r["by"] == "backup" and r["zh"] for r in res)
    assert meta["stats"]["fallback"] == 1


def test_unavailable_backend_skipped_for_rest_of_track():
    calls = []

    def caller(b, s, u):
        calls.append(b.name)
        if b.name == "backup":
            raise P.Unavailable("402 insufficient_balance")
        return good(u)
    res, _ = P.proofread_track(mk(70), track="t", ctx="", gl={}, primary="backup", caller=caller, chunk_lines=30)
    assert calls.count("backup") == 1 and all(r["by"] == "main" for r in res)


def test_all_backends_fail_marks_lines():
    def caller(b, s, u):
        raise P.TechFail("timeout")
    res, meta = P.proofread_track(mk(4), track="t", ctx="", gl={}, caller=caller)
    assert all("proofread_failed" in r["flags"] and r["zh"] is None for r in res)
    assert meta["stats"]["failed_lines"] == 4


def test_missing_key_skips_backend(monkeypatch):
    monkeypatch.setattr(P.Backend, "available", lambda self: self.name == "main")
    res, meta = P.proofread_track(mk(2), track="t", ctx="", gl={}, primary="backup", caller=lambda b, s, u: good(u))
    assert all(r["by"] == "main" for r in res)
    assert any(a["error"] == "no api key" for a in meta["attempts"])


def test_batch_prefill_used_and_bad_result_falls_back():
    lines = mk(70)
    first = P.proofread_track(lines, track="t", ctx="", gl={}, caller=lambda b, s, u: good(u), chunk_lines=60)
    # 用同样的切段拿到段 0 的正确回答；段 1 给个坏结果
    u0 = P.build_user("", "t", [dict(l, i=k) for k, l in enumerate(lines)][:64], set(range(60)), [])
    pre = {0: good(u0), 1: "[]"}
    calls = []

    def caller(b, s, u):
        calls.append(b.name)
        return good(u)
    res, meta = P.proofread_track(lines, track="t", ctx="", gl={}, primary="main", caller=caller,
                                  prefilled=pre, chunk_lines=60)
    assert [r["by"] for r in res[:60]] == ["main-batch"] * 60
    assert all(r["by"] == "main" for r in res[60:]) and calls == ["main"]
    assert first[0][0]["ja"] == res[0]["ja"]


def test_message_text_refusal_and_thinking():
    with pytest.raises(P.Refused):
        P.message_text({"stop_reason": "refusal", "content": []})
    with pytest.raises(P.TechFail):  # 只有 thinking 没正文：空输出，算技术失败
        P.message_text({"stop_reason": "end_turn", "content": [{"type": "thinking", "thinking": ""}]})
    assert P.message_text({"stop_reason": "end_turn", "content": [
        {"type": "thinking", "thinking": "x"}, {"type": "text", "text": " [1] "}]}) == "[1]"


def test_parse_and_check():
    assert P.parse('```json\n[{"i":0,"ja":"a","zh":"b"}]\n```') == [{"i": 0, "ja": "a", "zh": "b"}]
    assert P.check([{"i": 0, "ja": "a", "zh": "あいうえおか"}], [0]).startswith("untranslated")
    assert P.check([{"i": 0, "ja": "a", "zh": "啊"}, {"i": 2, "ja": "a", "zh": "啊"}], [0, 1]).startswith("line_ids")
    assert P.check([{"i": 0, "ja": "a", "zh": ""}], [0]).startswith("empty")
    assert P.check([{"i": 0, "ja": "a", "zh": "嗯…"}], [0]) is None


def test_chunks_break_on_silence():
    lines = mk(30) + mk(30, start=200)
    assert [len(c) for c in P.chunks(lines, 60)] == [30, 30]
    assert [len(c) for c in P.chunks(mk(130), 60)] == [60, 60, 10]


def test_work_context_skips_community(tmp_path):
    E = glossary.Entry
    gl = {"美咲": E("美咲", "主角", "name", "work", ("ミサキ",)), "魔導杖": E("魔导杖", "", "generic", "community")}
    ctx = P.work_context(str(tmp_path), gl, "台本の行")
    assert "美咲\t美咲\t主角\tname\tミサキ" in ctx and "魔導杖" not in ctx and "台本の行" in ctx


def test_batch_requests_ids():
    bk = P.Backend(C.BackendConf("b", "anthropic", "test-batch-model", effort="low", batch=True))
    reqs = P.batch_requests([{"custom_id": "t0", "lines": mk(70), "track": "x", "ctx": "", "gl": {}}], bk)
    assert [r["custom_id"] for r in reqs] == ["t0-c0", "t0-c1"]
    prm = reqs[0]["params"]
    assert prm["model"] == "test-batch-model" and prm["output_config"] == {"effort": "low"}
    assert "temperature" not in prm                # 缓存标记默认开：system 是一个带 cache_control 的文本块，文字不变
    assert [b["text"] for b in prm["system"]] == [P.system_prompt()] and prm["system"][0]["cache_control"]
    with pytest.raises(P.ConfigError):  # 没开 batch 的后端不能走批处理
        P.batch_requests([], P.chain()[0])


def _fake_work(tmp_path, n=5):
    from koelrc import stage
    td = tmp_path / "tracks" / "01 x"
    lines = [{"id": f"01 x-{i:04d}", "start": i * 2.0, "end": i * 2.0 + 1, "ja": f"すき{i}", "src": {},
              "flags": [], "drop": None} for i in range(n)]
    stage.write(str(td / "20_asr.whisper-ja-b+asmr.json"), "asr", "h0", {"segments": [{}] * n})
    stage.write(str(td / "40_lines.json"), "clean", "h1", {"lines": lines})
    return str(tmp_path)


def test_pipeline_from_cache_with_fallback(tmp_path, monkeypatch):
    from koelrc import pipeline, translate
    work = _fake_work(tmp_path)

    def complete(self, system, user, **kw):
        if self.name != "main":
            raise P.Unavailable("402")
        return good(user)
    monkeypatch.setattr(P.Backend, "complete", complete)
    monkeypatch.setattr(translate, "ensure_loaded", lambda m: (_ for _ in ()).throw(AssertionError("no sakura")))
    reps = pipeline.run(work, None, from_cache=True, use_glossary=False, proofread_backend="backup")
    assert reps[0]["kept"] == 5 and reps[0]["untranslated"] == 0 and reps[0]["proof_fallback_chunks"] == 1
    fin = json.load(open(tmp_path / "tracks" / "01 x" / "60_final.json", encoding="utf-8"))
    assert {x["zh_by"] for x in fin["lines"]} == {"main"} and fin["lines"][0]["ja_asr"] == "すき0"
    assert "kana" not in fin["lines"][0]  # 读音默认关闭
    lrc_files = list((tmp_path / "out").rglob("*.lrc"))
    assert len(lrc_files) == 1 and "美咲0" in lrc_files[0].read_text(encoding="utf-8")
    assert (tmp_path / "proofread_diff.md").exists()


def _enable_sakura(tmp_path, monkeypatch):
    p = tmp_path / "sakura_on.toml"
    p.write_text(TEST_CONFIG + "\n[sakura]\nenabled = true\n", encoding="utf-8")
    monkeypatch.setenv(C.ENV, str(p))


def test_pipeline_all_fail_without_sakura_keeps_japanese(tmp_path, monkeypatch):
    from koelrc import pipeline, translate
    work = _fake_work(tmp_path, 3)
    monkeypatch.setattr(P.Backend, "complete", lambda self, s, u, **kw: (_ for _ in ()).throw(P.TechFail("x")))
    # 默认 sakura.enabled = false：不会去拉起 LM Studio，未译行直接保留日文
    monkeypatch.setattr(translate, "ensure_loaded", lambda m: (_ for _ in ()).throw(AssertionError("sakura disabled")))
    reps = pipeline.run(work, None, from_cache=True, use_glossary=False)
    assert reps[0]["proof_failed"] == 3 and reps[0]["untranslated"] == 3
    assert "校对失败" in (tmp_path / "review.md").read_text(encoding="utf-8")


def test_pipeline_sakura_fallback_only_failed_lines(tmp_path, monkeypatch):
    from koelrc import pipeline, translate
    _enable_sakura(tmp_path, monkeypatch)
    work = _fake_work(tmp_path, 3)
    monkeypatch.setattr(P.Backend, "complete", lambda self, s, u, **kw: (_ for _ in ()).throw(P.TechFail("x")))
    monkeypatch.setattr(translate, "ensure_loaded", lambda m: False)
    seen = []

    def tl(lines, gl, model=None, caller=None):
        seen.append([l["id"] for l in lines])
        return [{"id": l["id"], "zh": "喜欢", "flags": [], "batch": 0} for l in lines], {"stats": {}, "attempts": []}
    monkeypatch.setattr(translate, "translate_lines", tl)
    reps = pipeline.run(work, None, from_cache=True, use_glossary=False)
    assert seen == [["01 x-0000", "01 x-0001", "01 x-0002"]] and reps[0]["untranslated"] == 0
    assert (tmp_path / "tracks" / "01 x" / "50_zh.sakura-v1.0.fallback.json").exists()


def test_prior_reuses_ok_chunks_and_reasks_failed_only():
    lines = mk(130)  # 3 段：60 / 60 / 10
    prior = [{"id": l["id"], "ja": f"美咲{i}", "zh": f"旧{i}", "by": "main", "flags": ["proofread_changed"]}
             for i, l in enumerate(lines)]
    for i in range(60, 120):  # 中间一段上次失败
        prior[i] = {"id": lines[i]["id"], "ja": None, "zh": None, "by": None, "flags": ["proofread_failed"]}
    seen = []

    def caller(b, s, u):
        seen.append(u)
        return good(u)
    res, meta = P.proofread_track(lines, track="t", ctx="", gl={}, caller=caller, prior=prior)
    assert len(seen) == 1 and "i=60…119" in seen[0]
    assert res[0]["zh"] == "旧0" and res[125]["zh"] == "旧125" and res[60]["zh"] == "美咲60"
    assert res[60]["flags"] == ["proofread_changed"]  # 上次的失败标记不带过来
    assert meta["stats"]["reused"] == 2 and meta["stats"]["failed_lines"] == 0
    # 行表对不上（换了输入）就整轨重问
    seen.clear()
    P.proofread_track(lines[:10], track="t", ctx="", gl={}, caller=caller, prior=prior)
    assert len(seen) == 1


def test_pipeline_rerun_only_reasks_failed_chunk(tmp_path, monkeypatch):
    from koelrc import pipeline, translate
    work = _fake_work(tmp_path, 130)
    monkeypatch.setattr(translate, "ensure_loaded", lambda m: (_ for _ in ()).throw(RuntimeError("LM Studio down")))
    calls = []

    def flaky(self, system, user, **kw):
        if "i=60…119" in user:
            raise P.TechFail("x")
        return good(user)
    monkeypatch.setattr(P.Backend, "complete", flaky)
    reps = pipeline.run(work, None, from_cache=True, use_glossary=False)
    assert reps[0]["proof_failed"] == 60

    def ok(self, system, user, **kw):
        calls.append(user)
        return good(user)
    monkeypatch.setattr(P.Backend, "complete", ok)
    reps = pipeline.run(work, None, from_cache=True, use_glossary=False)
    assert len(calls) == 1 and "i=60…119" in calls[0]
    assert reps[0]["proof_failed"] == 0 and reps[0]["untranslated"] == 0
    # 第三次：全成功的缓存直接用，一次都不问
    calls.clear()
    pipeline.run(work, None, from_cache=True, use_glossary=False)
    assert calls == []


def test_pipeline_refused_falls_back_to_fallback_then_sakura(tmp_path, monkeypatch):
    """主后端拒答时自动切备用后端兜底；显式开启 [sakura] enabled = true 时全部云端拒答送本地 Sakura 兜底。"""
    from koelrc import pipeline, translate
    work = _fake_work(tmp_path, 3)
    calls = []

    def complete_fb_ok(self, s, u, **kw):
        calls.append(self.name)
        if self.name == "main":
            raise P.Refused("primary refusal")
        return good(u)
    monkeypatch.setattr(P.Backend, "complete", complete_fb_ok)
    monkeypatch.setattr(translate, "ensure_loaded", lambda m: (_ for _ in ()).throw(AssertionError("sakura not needed")))
    reps = pipeline.run(work, None, from_cache=True, use_glossary=False)
    assert calls == ["main", "backup"]
    assert reps[0]["proof_refused"] == 0 and reps[0]["untranslated"] == 0 and reps[0]["proof_fallback_chunks"] == 1
    lrc_text = next((tmp_path / "out").rglob("*.lrc")).read_text(encoding="utf-8")
    assert "美咲0" in lrc_text

    # 开启 [sakura] enabled = true 且全部云端均拒答时，交本地 Sakura 兜底
    _enable_sakura(tmp_path, monkeypatch)
    monkeypatch.setattr(P.Backend, "complete", lambda self, s, u, **kw: (_ for _ in ()).throw(P.Refused("all refused")))
    monkeypatch.setattr(translate, "ensure_loaded", lambda m: False)
    monkeypatch.setattr(translate, "translate_lines",
                        lambda lines, gl, model=None, caller=None: (
                            [{"id": l["id"], "zh": "喜欢兜底", "flags": [], "batch": 0} for l in lines],
                            {"stats": {}, "attempts": []}))
    reps2 = pipeline.run(work, None, from_cache=True, use_glossary=False, force="proofread,translate")
    assert reps2[0]["proof_refused"] == 3 and reps2[0]["untranslated"] == 0
    assert "喜欢兜底" in next((tmp_path / "out").rglob("*.lrc")).read_text(encoding="utf-8")


def test_batch_refused_entry_skips_sync_primary_and_uses_fallback():
    lines = mk(5)
    calls = []

    def caller(b, s, u):
        calls.append(b.name)
        return good(u)
    res, meta = P.proofread_track(lines, track="t", ctx="", gl={}, primary="main", caller=caller,
                                  prefilled={0: P.REFUSED_MARK + "main-batch refusal (None)"})
    assert calls == ["backup"]
    assert all(r["by"] == "backup" and r["zh"] and "proofread_refused" not in r["flags"] for r in res)
    assert meta["stats"]["fallback"] == 1


def test_default_backend_follows_config():
    import inspect
    from koelrc import pipeline
    assert inspect.signature(pipeline.run).parameters["proofread_backend"].default is None
    assert [b.name for b in P.chain()] == ["main", "backup"]
    assert [b.name for b in P.chain("main")] == ["main", "backup"]
    assert [b.name for b in P.chain("backup")] == ["backup", "main"]
    with pytest.raises(P.ConfigError, match="main-batch"):
        P.chain("main-batch")


def test_usage_recorded(tmp_path, monkeypatch):
    from koelrc import pipeline
    work = _fake_work(tmp_path, 3)

    def complete(self, s, u, **kw):
        P.add_usage(self.name, {"input_tokens": 1000, "output_tokens": 200})
        return good(u)
    monkeypatch.setattr(P.Backend, "complete", complete)
    pipeline.run(work, None, from_cache=True, use_glossary=False)
    rec = json.loads((tmp_path / "_proof_usage.jsonl").read_text(encoding="utf-8").splitlines()[-1])
    assert rec["usage"]["main"]["input"] == 1000 and rec["usage"]["main"]["usd"] == round((1000 * 0.1 + 200 * 0.5) / 1e6, 4)


def test_prose_without_json_is_refusal():
    with pytest.raises(P.Refused):
        P.parse("抱歉，根据安全政策我不能校对或翻译这段请求，请确认上下文。")
    with pytest.raises(ValueError):
        P.parse("oops")


def test_check_allows_kana_names_from_source():
    assert P.check([{"i": 0, "ja": "CV・佐藤さくら", "zh": "CV・佐藤さくら"}], [0]) is None
    assert P.check([{"i": 0, "ja": "田中ゆいです", "zh": "我是田中ゆい。"}], [0]) is None
    assert P.check([{"i": 0, "ja": "3・2・1", "zh": "3・2・1"}], [0]) is None
    assert P.check([{"i": 0, "ja": "気持ちいい", "zh": "きもちいいよね"}], [0]).startswith("untranslated")


def test_check_rejects_translation_written_into_ja():
    src = ["今日はとても良い天気ですね"]
    zh = "今天天气真的很好呢"
    assert P.check([{"i": 0, "ja": zh, "zh": zh}], [0], src).startswith("ja not japanese")
    assert P.check([{"i": 0, "ja": src[0], "zh": zh}], [0], src) is None
    assert P.check([{"i": 0, "ja": zh, "zh": zh}], [0]) is None  # 不给原句就不查
    # 假名写的专名改成汉字是正常校对；原句本来就没假名的也不查
    assert P.check([{"i": 0, "ja": "佐藤美咲！", "zh": "佐藤美咲！"}], [0], ["さとうみさき！"]) is None
    assert P.check([{"i": 0, "ja": "一二三四五六七", "zh": "一二三四五六七"}], [0], ["一二三四五六七"]) is None


def test_translation_in_ja_is_retried():
    n = {"c": 0}
    lines = [{"id": f"t-{i:04d}", "start": i * 2.0, "end": i * 2.0 + 1.5, "asr": "今日はとても良い天気ですね",
              "ja": "今日はとても良い天気ですね", "kana": ""} for i in range(3)]

    def caller(b, s, u):
        n["c"] += 1
        ja = "今天天气真的很好呢" if n["c"] == 1 else "今日はとても良い天気ですね"
        return good(u, fix=lambda i: ja)
    res, meta = P.proofread_track(lines, track="t", ctx="", gl={}, caller=caller)
    assert [r["ja"] for r in res] == ["今日はとても良い天気ですね"] * 3
    assert "ja not japanese" in meta["attempts"][0]["error"] and meta["attempts"][1]["error"] is None


# ---- 消融开关（kana / low / fallback）
def test_system_prompt_default_unchanged_and_variants():
    assert P.system_prompt(kana=True) == P.SYSTEM
    nk = P.system_prompt()  # 默认不带读音
    assert nk == P.system_prompt(kana=False) and "kana" not in nk and "读音" not in nk
    lo = P.system_prompt(kana=True, low=True)
    assert "low" in lo and "kana" in lo
    assert "low" in P.system_prompt(kana=False, low=True) and "kana" not in P.system_prompt(kana=False, low=True)


def test_build_user_switches():
    items = [dict(l, i=k, low="⟨みさ⟩き0" if k == 0 else "") for k, l in enumerate(mk(2))]
    rows = lambda u: [json.loads(x.split("（")[0]) for x in u.splitlines() if x.startswith('{"i"')]  # noqa: E731
    d = rows(P.build_user("", "t", items, {0, 1}, []))
    assert all("kana" not in r and "low" not in r for r in d)  # 默认不带读音
    d = rows(P.build_user("", "t", items, {0, 1}, [], kana=True))
    assert all("kana" in r and "low" not in r for r in d)
    d = rows(P.build_user("", "t", items, {0, 1}, [], kana=False, low=True))
    assert all("kana" not in r for r in d) and d[0]["low"] == "⟨みさ⟩き0" and "low" not in d[1]


def test_low_mark_brackets_runs():
    w = [[0, 1, "い", 0.9], [1, 2, "き", 0.2], [2, 3, "落", 0.3], [3, 4, "と", 0.95], [4, 5, "す。", 0.1], [5, 6, "x"]]
    assert P.low_mark(w, 0.5) == "い⟨き落⟩と⟨す⟩。x"
    assert P.low_mark(w, 0.05) == ""


def test_no_fallback_uses_only_primary():
    seen = []

    def caller(b, s, u):
        seen.append(b.name)
        raise P.TechFail("down")
    res, meta = P.proofread_track(mk(3), track="t", ctx="", gl={}, primary="main", caller=caller, fallback=False)
    assert set(seen) == {"main"} and meta["stats"]["failed_lines"] == 3


def test_kana_off_prompt_reaches_caller():
    got = {}

    def caller(b, s, u):
        got["s"], got["u"] = s, u
        return good(u)
    P.proofread_track(mk(2), track="t", ctx="", gl={}, caller=caller, kana=False)
    assert got["s"] == P.system_prompt(kana=False) and '"kana"' not in got["u"]
