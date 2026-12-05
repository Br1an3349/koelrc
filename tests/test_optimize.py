"""识别模型只加载一次（asr_stages / run_many）、校对输出格式开关、提示词缓存排布开关。"""
import json
import os

import pytest

from koelrc import asr, pipeline, stage


# ---------------------------------------------------------------- A. 一部作品一个识别子进程
def _audios(tmp_path, names):
    out = []
    for n in names:
        p = tmp_path / "lib" / f"{n}.wav"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(n.encode() * 10)
        out.append(str(p))
    return out


def _fake_transcribe(seen):
    def f(audio, engine, prompt, vad, s, model=None):
        seen.append(os.path.basename(audio))
        if "bad" in audio:
            raise RuntimeError("something broke")
        return {"duration": 2.0, "segments": [{"start": 0.0, "end": 1.0, "text": os.path.basename(audio)}],
                "elapsed_s": 0.1}
    return f


def test_asr_stages_one_worker_cache_and_force(tmp_path, monkeypatch, inproc_worker, capsys):
    seen = []
    monkeypatch.setattr(asr, "transcribe", _fake_transcribe(seen))
    auds = _audios(tmp_path, ["01 a", "02 b", "03 c"])
    items = [(a, str(tmp_path / "w" / "tracks" / os.path.splitext(os.path.basename(a))[0])) for a in auds]
    docs = pipeline.asr_stages(items, "whisper-ja-b", "asmr", "提示")
    assert inproc_worker["calls"] == 1 and inproc_worker["loads"] == ["whisper-ja-b"] and len(seen) == 3
    tag = "20_asr.whisper-ja-b+asmr.json"
    for (a, d), doc in zip(items, docs):
        on_disk = stage.load(os.path.join(d, tag))
        assert on_disk == doc and doc["segments"][0]["text"] == os.path.basename(a)
        # inputs_hash 和逐轨识别时的算法完全一样（已有缓存不失效）
        assert doc["inputs_hash"] == stage.inputs_hash(stage.file_fingerprint(a), asr.params("whisper-ja-b", "提示", "asmr"))
        assert not os.path.exists(os.path.join(d, tag + ".raw"))
    err = capsys.readouterr().err
    assert "识别 3 轨" in err and "[asr whisper-ja-b+asmr 2/3] 02 b.wav" in err
    # 再跑：全命中缓存，不起子进程
    assert pipeline.asr_stages(items, "whisper-ja-b", "asmr", "提示") == docs and inproc_worker["calls"] == 1
    # 删掉一轨的缓存：只补这一轨
    os.remove(os.path.join(items[1][1], tag))
    seen.clear()
    pipeline.asr_stages(items, "whisper-ja-b", "asmr", "提示")
    assert seen == ["02 b.wav"] and inproc_worker["calls"] == 2
    assert "另有 2 轨用缓存" in capsys.readouterr().err
    # force：全部重做，仍是一个子进程
    seen.clear()
    pipeline.asr_stages(items, "whisper-ja-b", "asmr", "提示", force=True)
    assert len(seen) == 3 and inproc_worker["calls"] == 3


def test_asr_stages_failure_keeps_finished_tracks(tmp_path, monkeypatch, inproc_worker):
    seen = []
    monkeypatch.setattr(asr, "transcribe", _fake_transcribe(seen))
    auds = _audios(tmp_path, ["01 a", "02 bad", "03 c"])
    items = [(a, str(tmp_path / "w" / os.path.splitext(os.path.basename(a))[0])) for a in auds]
    with pytest.raises(RuntimeError) as e:
        pipeline.asr_stages(items, "whisper-ja-b", "asmr", None)
    msg = str(e.value)
    assert msg.startswith("本地识别失败：3 轨里有 1 轨没识别成功") and "[02 bad.wav]" in msg and "something broke" in msg
    tag = "20_asr.whisper-ja-b+asmr.json"
    assert os.path.isfile(os.path.join(items[0][1], tag)) and os.path.isfile(os.path.join(items[2][1], tag))
    assert not os.path.exists(os.path.join(items[1][1], tag))
    # 修好之后重跑：只补失败的那轨
    seen.clear()
    monkeypatch.setattr(asr, "transcribe", lambda *a, **k: {"duration": 2.0, "segments": [], "elapsed_s": 0.1})
    pipeline.asr_stages(items, "whisper-ja-b", "asmr", None)
    assert inproc_worker["calls"] == 2


def test_asr_stages_same_failure_everywhere_reports_once(tmp_path, monkeypatch, inproc_worker):
    monkeypatch.setattr(asr, "load_model", lambda e, s: (_ for _ in ()).throw(RuntimeError("CUDA driver missing")))
    auds = _audios(tmp_path, ["01 a", "02 b"])
    with pytest.raises(RuntimeError) as e:
        pipeline.asr_stages([(a, str(tmp_path / "w" / str(n))) for n, a in enumerate(auds)], "whisper-ja-b", "asmr", None)
    assert str(e.value).startswith("本地识别失败：RuntimeError: CUDA driver missing") and "轨里有" not in str(e.value)


def test_run_until_asr_uses_one_worker_for_whole_work(tmp_path, monkeypatch, inproc_worker):
    seen = []
    monkeypatch.setattr(asr, "transcribe", _fake_transcribe(seen))
    monkeypatch.setattr(pipeline, "probe_s", lambda p: None)
    auds = _audios(tmp_path, ["01 a", "02 b"])
    reps = pipeline.run(str(tmp_path / "w"), auds, until="asr", use_glossary=False)
    assert [r["track"] for r in reps] == ["01 a", "02 b"] and inproc_worker["calls"] == 1
    assert all((tmp_path / "w" / "tracks" / r["track"] / "40_lines.json").exists() for r in reps)


# ---------------------------------------------------------------- B/C 共用
from koelrc import config as C, proofread as P  # noqa: E402

CFG = """
[proofread]
chain = ["a", "o"]
{extra}
[backend.a]
protocol = "anthropic"
model = "test-anthropic-model"
api_key_env = "KOELRC_TEST_KEY_A"

[backend.o]
protocol = "openai"
model = "test-openai-model"
base_url = "http://127.0.0.1:9/v1"
json_schema = true
"""


def use(tmp_path, monkeypatch, extra=""):
    p = tmp_path / "cfg" / "koelrc.toml"
    p.parent.mkdir(exist_ok=True)
    p.write_text(CFG.replace("{extra}", extra), encoding="utf-8")
    monkeypatch.setenv(C.ENV, str(p))
    monkeypatch.setenv("KOELRC_TEST_KEY_A", "test-key")


def lines(n):
    return [{"id": f"t-{i:04d}", "start": i * 2.0, "end": i * 2.0 + 1.5, "asr": f"みさきちゃん{i}",
             "ja": f"みさきちゃん{i}", "kana": ""} for i in range(n)]


def targets_of(user):
    return [json.loads(l)["i"] for l in user.splitlines() if l.startswith('{"i"') and not l.endswith("（上下文）")]


# ---------------------------------------------------------------- B. 只输出改过的日文
def test_changed_prompt_and_defaults(tmp_path, monkeypatch):
    use(tmp_path, monkeypatch)
    assert P.options() == ("full", True)                      # 缓存标记默认开，输出格式默认是老做法
    assert P.options_key("full", False) == () == P.options_key("full", True)   # 缓存标记不进哈希：文字没变
    assert P.options_key("changed", False) == P.options_key("changed", True) != ()
    full, ch = P.system_prompt(), P.system_prompt(output="changed")
    assert full == P.system_prompt(output="full") and "ja 原样照抄 asr" in full and "ja 原样照抄" not in ch
    assert "没有改动的行不要给 ja" in ch and '{"i": 行号, "zh": "中文译文"}' in ch
    with pytest.raises(ValueError):
        P.system_prompt(output="diff")
    use(tmp_path, monkeypatch, 'output = "changed"\nprompt_cache = true\n')
    assert P.options() == ("changed", True) and P.options("full", False) == ("full", False)


def test_changed_config_errors(tmp_path, monkeypatch):
    for extra, msg in (('output = "diff"', "output"), ("prompt_cache = 1", "prompt_cache")):
        use(tmp_path, monkeypatch, extra + "\n")
        with pytest.raises(C.ConfigError, match=msg):
            C.load()


def test_fill_ja_and_check_stay_strict():
    tg, src = [3, 4, 5], ["あいう", "かきく", "さしす"]
    out = P.fill_ja([{"i": 3, "zh": "甲"}, {"i": 4, "ja": "", "zh": "乙"}, {"i": 5, "ja": "さしず", "zh": "丙"}], tg, src)
    assert [o["ja"] for o in out] == ["あいう", "かきく", "さしず"] and P.check(out, tg, src) is None
    # 行号、空译文、未译、译文写进 ja：和 full 一样严格
    assert P.check(P.fill_ja([{"i": 3, "zh": "甲"}, {"i": 5, "zh": "丙"}], tg, src), tg, src).startswith("line_ids")
    assert P.check(P.fill_ja([{"i": 3, "zh": ""}, {"i": 4, "zh": "乙"}, {"i": 5, "zh": "丙"}], tg, src), tg, src)
    assert P.check(P.fill_ja([{"i": 3, "zh": "あいうえおか"}, {"i": 4, "zh": "乙"}, {"i": 5, "zh": "丙"}], tg, src),
                   tg, src).startswith("untranslated")
    bad = [{"i": 3, "ja": "我喜欢你真的非常喜欢", "zh": "甲"}, {"i": 4, "zh": "乙"}, {"i": 5, "zh": "丙"}]
    assert P.check(P.fill_ja(bad, tg, src), tg, src).startswith("ja not japanese")
    assert P.fill_ja("oops", tg, src) == "oops" and P.fill_ja([1, None, {"i": [3]}], tg, src) == [1, None, {"i": [3]}]
    # full 模式没有补齐：缺 ja 照旧判错
    assert P.check([{"i": 3, "zh": "甲"}, {"i": 4, "zh": "乙"}, {"i": 5, "zh": "丙"}], tg, src).startswith("empty field")


def test_proofread_track_changed_output(tmp_path, monkeypatch):
    use(tmp_path, monkeypatch, 'output = "changed"\n')
    seen = []

    def caller(b, system, user):
        seen.append(system)
        tg = targets_of(user)
        return json.dumps([{"i": i, "zh": f"美咲{i}", **({"ja": f"美咲ちゃん{i}"} if i == 1 else {})} for i in tg],
                          ensure_ascii=False)
    ls = lines(4)
    res, meta = P.proofread_track(ls, track="t", ctx="", gl={}, caller=caller)
    assert [r["ja"] for r in res] == ["みさきちゃん0", "美咲ちゃん1", "みさきちゃん2", "みさきちゃん3"]
    assert [("proofread_changed" in r["flags"]) for r in res] == [False, True, False, False]
    assert all(r["zh"] for r in res) and meta["stats"]["first_try_ok"] == 1 and "不要给 ja" in seen[0]
    # 显式参数优先于配置：full 模式下同样的回答缺 ja → 判错重试、拆半，最后失败
    res, meta = P.proofread_track(ls, track="t", ctx="", gl={}, caller=caller, output="full", fallback=False)
    assert all("proofread_failed" in r["flags"] for r in res)


def test_schema_changed_makes_ja_optional():
    full, ch = P.line_schema([0, 1]), P.line_schema([0, 1], "changed")
    assert full["prefixItems"][0]["required"] == ["i", "ja", "zh"] and ch["prefixItems"][0]["required"] == ["i", "zh"]
    b = P.Backend(C.BackendConf(name="o", protocol="openai", model="m", json_schema=True))
    p = b.params("S", "U", [0, 1], output="changed")
    assert p["response_format"]["json_schema"]["schema"]["prefixItems"][1]["required"] == ["i", "zh"]


# ---------------------------------------------------------------- C. 缓存标记
def test_anthropic_cache_markers_keep_text():
    b = P.Backend(C.BackendConf(name="a", protocol="anthropic", model="m"))
    plain = b.params("SYS", "CTX\n\n## 音轨：t\n逐行")
    assert plain["system"] == "SYS" and plain["messages"][0]["content"] == "CTX\n\n## 音轨：t\n逐行"
    p = b.params("SYS", "CTX\n\n## 音轨：t\n逐行", cache_prefix="CTX")
    assert p["system"] == [{"type": "text", "text": "SYS", "cache_control": {"type": "ephemeral"}}]
    blocks = p["messages"][0]["content"]
    assert blocks[0] == {"type": "text", "text": "CTX", "cache_control": {"type": "ephemeral"}}
    assert "cache_control" not in blocks[1] and "".join(x["text"] for x in blocks) == "CTX\n\n## 音轨：t\n逐行"
    # 没有作品背景和词表：只给系统提示词打标记，user 保持一整块
    p = b.params("SYS", "\n\n## 音轨：t\n逐行", cache_prefix="")
    assert p["system"][0]["cache_control"] and p["messages"][0]["content"] == "\n\n## 音轨：t\n逐行"


def test_openai_cache_flag_changes_nothing():
    b = P.Backend(C.BackendConf(name="o", protocol="openai", model="m"))
    assert b.params("SYS", "CTX\n\nrest", cache_prefix="CTX") == b.params("SYS", "CTX\n\nrest")


def test_proofread_track_passes_cache_prefix(tmp_path, monkeypatch):
    use(tmp_path, monkeypatch, "prompt_cache = true\n")
    got = []

    def complete(self, system, user, *, targets=None, output="full", cache_prefix=None):
        got.append((self.name, cache_prefix, user.startswith(cache_prefix or ""), output))
        return json.dumps([{"i": i, "ja": "みさきちゃん", "zh": "美咲"} for i in targets], ensure_ascii=False)
    monkeypatch.setattr(P.Backend, "complete", complete)
    P.proofread_track(lines(3), track="t", ctx="## 作品背景\n简介", gl={})
    assert got == [("a", "## 作品背景\n简介", True, "full")]
    got.clear()
    P.proofread_track(lines(3), track="t", ctx="## 作品背景\n简介", gl={}, cache=False)
    assert got[0][1] is None


def test_batch_requests_carry_options(tmp_path, monkeypatch):
    use(tmp_path, monkeypatch, 'output = "changed"\nprompt_cache = true\n')
    b = P.Backend(C.BackendConf(name="a", protocol="anthropic", model="m", batch=True))
    reqs = P.batch_requests([{"custom_id": "t0", "lines": lines(3), "track": "t", "ctx": "CTX", "gl": {}}], b)
    pr = reqs[0]["params"]
    assert "不要给 ja" in pr["system"][0]["text"] and pr["messages"][0]["content"][0]["text"] == "CTX"


def test_usage_cost_with_cache_prices(tmp_path, monkeypatch):
    use(tmp_path, monkeypatch)
    p = tmp_path / "cfg" / "koelrc.toml"
    p.write_text(p.read_text(encoding="utf-8").replace('api_key_env = "KOELRC_TEST_KEY_A"',
                                                       'api_key_env = "KOELRC_TEST_KEY_A"\nprice = [1.0, 10.0, 0.1, 1.25]'),
                 encoding="utf-8")
    u = {"a": {"calls": 1, "input": 1_000_000, "output": 100_000, "cache_read": 2_000_000, "cache_write": 400_000}}
    assert P.usage_cost(u)["a"]["usd"] == round(1.0 + 1.0 + 0.2 + 0.5, 4)
    p.write_text(p.read_text(encoding="utf-8").replace("price = [1.0, 10.0, 0.1, 1.25]", "price = [1.0, 10.0, 0.1]"),
                 encoding="utf-8")
    with pytest.raises(C.ConfigError, match="price"):
        C.load()


def test_pipeline_hash_unchanged_by_default_and_switches(tmp_path, monkeypatch):
    use(tmp_path, monkeypatch)
    monkeypatch.setattr(pipeline, "probe_s", lambda p: None)
    monkeypatch.setattr(pipeline, "asr_stages", lambda items, *a, **k: [stage.write(
        os.path.join(td, "20_asr.t.json"), "asr", "h0",
        {"segments": [{"start": 0.0, "end": 1.0, "text": "すきです"}]}) for _, td in items])
    seen = []

    def complete(self, system, user, *, targets=None, output="full", cache_prefix=None):
        seen.append((output, cache_prefix))
        return json.dumps([{"i": i, "zh": "喜欢", **({"ja": "すきです"} if output == "full" else {})}
                           for i in targets], ensure_ascii=False)
    monkeypatch.setattr(P.Backend, "complete", complete)
    work, audio = tmp_path / "w", str(tmp_path / "01 a.wav")
    pipeline.run(str(work), [audio], use_glossary=False)
    doc = stage.load(str(work / "tracks" / "01 a" / "45_proof.a.json"))
    kd = stage.load(str(work / "tracks" / "01 a" / "41_kana.json"))
    bk = P.chain("a")[0]
    old = stage.inputs_hash(kd["inputs_hash"], P.VERSION, P.system_for(False), P.work_context(str(work), {}, None),
                            bk.model, bk.effort, (P.CHUNK_LINES, P.CTX_BEFORE, P.CTX_AFTER), [])
    assert doc["inputs_hash"] == old and seen == [("full", "")]     # 默认值：哈希和加开关之前的算法一样（缓存标记默认开）
    pipeline.run(str(work), [audio], use_glossary=False)
    assert len(seen) == 1                                            # 命中缓存
    use(tmp_path, monkeypatch, "prompt_cache = false\n")
    pipeline.run(str(work), [audio], use_glossary=False)
    assert len(seen) == 1                                            # 关掉缓存标记不让已校对的轨重新校对
    use(tmp_path, monkeypatch, 'output = "changed"\n')
    pipeline.run(str(work), [audio], use_glossary=False)
    doc2 = stage.load(str(work / "tracks" / "01 a" / "45_proof.a.json"))
    assert doc2["inputs_hash"] != old and seen[-1] == ("changed", "")
    assert doc2["lines"][0]["ja"] == "すきです" and doc2["lines"][0]["zh"] == "喜欢"


def test_explain_failure_ignores_source_lines_in_traceback():
    tb = ('Traceback (most recent call last):\n  File "x/asr.py", line 99, in decode\n'
          '    c = av.open(path, mode="r", metadata_errors="ignore")\n'
          "av.error.InvalidDataError: [Errno 1094995529] Invalid data found when processing input\n")
    msg = asr.explain_failure(tb)
    assert msg.startswith("本地识别失败：av.error.InvalidDataError") and "怎么修" not in msg
    chained = ("Traceback (most recent call last):\n  File \"x\", line 1\nTypeError: open() got an unexpected keyword "
               "argument 'metadata_errors'\n\nDuring handling of the above exception, another exception occurred:\n\n"
               + tb)
    assert "怎么修" not in asr.explain_failure(chained)
    assert "constraints-known-good" in asr.explain_failure(chained.split("\n\nDuring")[0])  # 真不兼容时照样认得出


def test_cli_prints_asr_failure_without_traceback(tmp_path, monkeypatch, inproc_worker, capsys):
    from koelrc import cli
    monkeypatch.setattr(asr, "transcribe", _fake_transcribe([]))
    monkeypatch.setattr(pipeline, "probe_s", lambda p: None)
    auds = _audios(tmp_path, ["01 a", "02 bad"])
    rc = cli.main(["run", "--work", str(tmp_path / "w"), "--audio", *auds, "--until", "asr"])
    err = capsys.readouterr().err
    assert rc == 1 and "Traceback (most recent call last)" not in err.split("—— 报错末尾原文 ——")[0]
    assert "本地识别失败：2 轨里有 1 轨没识别成功" in err
