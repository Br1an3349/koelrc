"""数据与模型目录解析、[asr] 与 [sakura] 配置、模型完整性检查、doctor 诊断及识别子进程测试。

全部不联网、不需要识别依赖和显卡：识别、nvidia-smi、校对后端都用替身。"""
import json
import os
import tomllib
from dataclasses import replace

import pytest

from koelrc import asr, cli, doctor, fixes, glossary, models as M, stage, translate, vad, works
from koelrc import config as C
from koelrc import proofread as P


@pytest.fixture(autouse=True)
def _small_weights(monkeypatch):
    """权重大小下限缩到 KB 级，测试里不用造 GB 级的文件（Windows 上截断出来的文件会真的占盘）。"""
    for name in ("WHISPER_JA", "ASMR_VAD", "MEDIUM"):
        monkeypatch.setattr(M, name, replace(getattr(M, name), min_bytes=4096))


def use_cfg(tmp_path, monkeypatch, text, name="c.toml"):
    p = tmp_path / name
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text, encoding="utf-8")
    monkeypatch.setenv(C.ENV, str(p))
    return p


def clear_path_env(monkeypatch):
    for env, _ in C.PATHS.values():
        monkeypatch.delenv(env, raising=False)


# ---------------------------------------------------------------- 1. 目录
def test_paths_default_to_user_data_dir(tmp_path, monkeypatch):
    clear_path_env(monkeypatch)
    monkeypatch.chdir(tmp_path)
    root = C.user_data_root()
    assert C.resolve_path("data_dir") == (os.path.join(root, "works"), "默认")
    assert works.data_dir() == os.path.join(root, "works")
    assert glossary.glossary_dir() == os.path.join(root, "glossary")
    assert glossary.global_tsv() == os.path.join(root, "glossary", "global.tsv")
    assert glossary.series_dir() == os.path.join(root, "glossary", "series")
    assert fixes.banned_path() == os.path.join(root, "glossary", "banned_words.txt")
    assert asr.engine_dir("whisper-ja-b") == os.path.join(root, "models", "whisper-ja-1.5B-ct2")
    assert vad.asmr_onnx() == os.path.join(root, "models", "asmr-vad-onnx", "model.onnx")


REAL_ROOT = C.user_data_root  # conftest 的夹具会把它换成临时目录；import 时先留一份真的


def test_real_default_root_is_platformdirs():
    import platformdirs
    assert REAL_ROOT() == platformdirs.user_data_dir("koelrc", appauthor=False)


def test_paths_from_config_relative_and_tilde(tmp_path, monkeypatch):
    clear_path_env(monkeypatch)
    home = tmp_path / "home"
    monkeypatch.setenv("USERPROFILE", str(home))
    monkeypatch.setenv("HOME", str(home))
    cfg = use_cfg(tmp_path, monkeypatch, '[paths]\ndata_dir = "w"\nmodels_dir = "~/m"\nglossary_dir = ""\n',
                  name="conf/c.toml")
    monkeypatch.chdir(tmp_path)          # 相对路径按配置文件所在目录算，不按当前目录
    assert works.data_dir() == str(cfg.parent / "w")
    assert C.resolve_path("models_dir") == (os.path.abspath(str(home / "m")), "配置文件 [paths] models_dir")
    assert C.resolve_path("glossary_dir")[1] == "默认"           # 空字符串 = 用默认值


def test_env_beats_config_and_changes_take_effect(tmp_path, monkeypatch):
    clear_path_env(monkeypatch)
    use_cfg(tmp_path, monkeypatch, f'[paths]\nmodels_dir = {json.dumps(str(tmp_path / "cfgm"))}\n')
    assert asr.engine_dir("medium") == str(tmp_path / "cfgm" / "faster-whisper-medium")
    monkeypatch.setenv("KOELRC_MODELS_DIR", str(tmp_path / "envm"))       # 不是 import 时定死的
    assert asr.engine_dir("medium") == str(tmp_path / "envm" / "faster-whisper-medium")
    assert C.resolve_path("models_dir")[1] == "环境变量 KOELRC_MODELS_DIR"
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("KOELRC_DATA_DIR", "rel")                          # 环境变量里的相对路径按当前目录算
    assert works.data_dir() == str(tmp_path / "rel")


def test_prepare_uses_data_dir_not_cwd(tmp_path, monkeypatch):
    monkeypatch.setenv("KOELRC_DATA_DIR", str(tmp_path / "data"))
    lib = tmp_path / "lib" / "W"
    lib.mkdir(parents=True)
    (lib / "01.mp3").write_bytes(b"x")
    monkeypatch.chdir(lib)
    r = works.prepare(str(lib))
    assert r["work"] == str(tmp_path / "data" / "W")


def test_glossary_dir_layout_from_env(tmp_path, monkeypatch):
    g = tmp_path / "g"
    (g / "series").mkdir(parents=True)
    (g / "global.tsv").write_text("学園祭\t学园祭\t\tgeneric\tuser\n", encoding="utf-8")
    (g / "series" / "S.tsv").write_text("美咲\t美咲\t\tname\tofficial\n", encoding="utf-8")
    monkeypatch.setenv("KOELRC_GLOSSARY_DIR", str(g))
    gl = glossary.load(None, series="S", community=False)
    assert gl["学園祭"].zh == "学园祭" and "美咲" in gl


def test_bad_paths_section_is_config_error(tmp_path, monkeypatch, capsys):
    clear_path_env(monkeypatch)
    use_cfg(tmp_path, monkeypatch, '[paths]\nwork_dir = "x"\n')
    with pytest.raises(C.ConfigError, match="work_dir"):
        works.data_dir()
    lib = tmp_path / "lib" / "W"
    lib.mkdir(parents=True)
    (lib / "01.mp3").write_bytes(b"x")
    assert cli.main(["prepare", str(lib)]) == 2           # 命令行只打印说明，不打 traceback
    err = capsys.readouterr().err
    assert "配置错误" in err and "work_dir" in err and "Traceback" not in err


# ---------------------------------------------------------------- 2. [asr]
def test_asr_section_parse_and_validate(tmp_path, monkeypatch):
    use_cfg(tmp_path, monkeypatch, '[asr]\ndevice = "cpu"\ncompute_type = "int8"\nbatch_size = 4\nengine = "medium"\n')
    assert asr.settings() == C.AsrConf(device="cpu", compute_type="int8", batch_size=4, engine="medium")
    for bad, word in (('device = "gpu"', "device"), ("batch_size = 0", "batch_size"), ("batch_size = true", "batch_size"),
                      ('compute_type = ""', "compute_type"), ('engine = "large"', "engine"), ("beam = 3", "beam")):
        with pytest.raises(C.ConfigError, match=word):
            C.parse(tomllib.loads("[asr]\n" + bad))
    assert C.Config(None).asr == C.AsrConf(device="cuda", compute_type="float16", batch_size=16, engine="whisper-ja-b")


GOLD_B = "3b2ff00fa06a45a8"   # 加 [asr] 之前的 params() 在这组输入上的哈希：默认值下必须完全一样
GOLD = "0a3351d0a5b047cb"


def test_default_asr_settings_keep_old_cache_hash():
    assert stage.inputs_hash("fp", asr.params("whisper-ja-b", "美咲", "asmr")) == GOLD_B
    assert stage.inputs_hash("fp", asr.params("whisper-ja", None, "builtin")) == GOLD
    assert "runtime" not in asr.params("whisper-ja-b", None, "asmr")


def test_non_default_asr_settings_change_hash():
    h = lambda s, e="whisper-ja-b": stage.inputs_hash("fp", asr.params(e, "美咲", "asmr", s))  # noqa: E731
    assert h(C.AsrConf()) == GOLD_B
    assert h(C.AsrConf(compute_type="int8_float16")) != GOLD_B
    assert h(C.AsrConf(device="cpu")) != GOLD_B
    assert h(C.AsrConf(batch_size=8)) != GOLD_B
    # 不成批的引擎用不到 batch_size，改它不该让缓存失效
    assert h(C.AsrConf(batch_size=8), "whisper-ja") == h(C.AsrConf(), "whisper-ja")
    assert asr.params("whisper-ja-b", None, "asmr", C.AsrConf(compute_type="int8"))["runtime"] == {"compute_type": "int8"}


def test_vram_table_shape():
    assert asr.VRAM_GB[("float16", 16)] == 12.5 and asr.VRAM_GB[("int8_float16", 8)] < asr.VRAM_GB[("float16", 8)]
    assert all(isinstance(k[0], str) and isinstance(k[1], int) and v > 0 for k, v in asr.VRAM_GB.items())


# ---------------------------------------------------------------- 3. 子进程：参数和目录都传过去
def test_run_subprocess_passes_settings_and_paths(tmp_path, monkeypatch, capsys, inproc_worker):
    clear_path_env(monkeypatch)
    use_cfg(tmp_path, monkeypatch, f'[paths]\nmodels_dir = {json.dumps(str(tmp_path / "m"))}\n'
                                   '[asr]\ndevice = "cpu"\ncompute_type = "int8"\nbatch_size = 4\n')
    got = []
    monkeypatch.setattr(asr, "transcribe", lambda audio, engine, prompt, vad_, s, model=None: got.append(
        (audio, engine, prompt, vad_, s, model)) or {"duration": 1.0, "segments": [], "elapsed_s": 0.1})
    monkeypatch.setattr(asr, "_cpu_warned", False)
    asr.run_subprocess("a.wav", str(tmp_path / "o.json"), "whisper-ja-b", "-前缀", "asmr")
    asr.run_subprocess("a.wav", str(tmp_path / "o.json"), "whisper-ja-b", None, "asmr")
    cmd, env = inproc_worker["cmd"], inproc_worker["env"]
    assert got[0] == (os.path.abspath("a.wav"), "whisper-ja-b", "-前缀", "asmr",
                      C.AsrConf(device="cpu", compute_type="int8", batch_size=4), "MODEL")
    assert got[1][2] is None                                     # 空提示词在子进程里还原成 None
    assert "--device=cpu" in cmd and "--compute-type=int8" in cmd and "--batch-size=4" in cmd
    assert env["KOELRC_MODELS_DIR"] == str(tmp_path / "m")
    assert env["KOELRC_DATA_DIR"] == C.path("data_dir") and env["KOELRC_GLOSSARY_DIR"] == C.path("glossary_dir")
    assert capsys.readouterr().err.count("非常慢") == 1          # CPU 提示只打一次
    assert not os.path.exists(cmd[cmd.index("asr-worker") + 1])  # 识别清单用完即删


def test_run_many_loads_model_once_and_isolates_failures(tmp_path, monkeypatch, inproc_worker):
    # 一部作品一个子进程、模型只加载一次；中间一轨出错不影响前后的轨，失败说明按轨给出
    def fake(audio, engine, prompt, vad_, s, model=None):
        if "bad" in audio:
            raise RuntimeError("CUDA failed with error out of memory")
        return {"duration": 1.0, "segments": [{"text": os.path.basename(audio)}], "elapsed_s": 0.1}
    monkeypatch.setattr(asr, "transcribe", fake)
    jobs = [(f"{n}.wav", str(tmp_path / f"{n}.json")) for n in ("a", "bad", "c")]
    (tmp_path / "c.json.err").write_text("上次留下的", encoding="utf-8")
    order = []
    res = asr.run_many(jobs, "whisper-ja-b", None, "asmr", on_start=lambda k: order.append(("start", k)),
                       on_done=lambda k, r: order.append(("done", k)))
    assert inproc_worker["calls"] == 1 and inproc_worker["loads"] == ["whisper-ja-b"]
    assert [r["segments"][0]["text"] if r else None for r, _ in res] == ["a.wav", None, "c.wav"]
    assert res[0][1] is None and res[1][1].startswith("本地识别失败：RuntimeError: CUDA failed") and "显存不够" in res[1][1]
    assert order == [("start", 0), ("done", 0), ("start", 1), ("start", 2), ("done", 2)]
    assert not list(tmp_path.glob("*.err"))


def test_run_many_reports_crash_for_unfinished_tracks(tmp_path, monkeypatch, inproc_worker):
    # 加载模型就失败（整个子进程退出）：每轨都拿到同一条说明，带「怎么修」
    monkeypatch.setattr(asr, "load_model", lambda e, s: (_ for _ in ()).throw(
        RuntimeError("Library cublas64_12.dll is not found or cannot be loaded")))
    res = asr.run_many([("a.wav", str(tmp_path / "a.json")), ("b.wav", str(tmp_path / "b.json"))], "whisper-ja-b", None)
    assert all(r is None for r, _ in res) and res[0][1] == res[1][1] and "nvidia-cublas-cu12" in res[0][1]
    with pytest.raises(RuntimeError, match="本地识别失败"):
        asr.run_subprocess("a.wav", str(tmp_path / "a.json"), "whisper-ja-b", None)


def test_asr_worker_hidden_from_help(capsys):
    with pytest.raises(SystemExit):
        cli.main(["--help"])
    out = capsys.readouterr().out
    assert "asr-worker" not in out and "doctor" in out


# ---------------------------------------------------------------- 4. 模型身份证
def test_model_specs_facts():
    assert M.WHISPER_JA.repo == "TransWithAI/whisper-ja-1.5B-ct2" and M.WHISPER_JA.dirname == "whisper-ja-1.5B-ct2"
    assert M.WHISPER_JA.files == ("model.bin", "config.json", "tokenizer.json", "vocabulary.json",
                                  "preprocessor_config.json")
    assert "没有声明协议" in M.WHISPER_JA.license
    assert M.ASMR_VAD.repo == "TransWithAI/Whisper-Vad-EncDec-ASMR-onnx" and M.ASMR_VAD.files == ("model.onnx",)
    assert M.ASMR_VAD.license.startswith("MIT")
    assert M.MEDIUM.repo == "Systran/faster-whisper-medium" and M.MEDIUM.dirname == "faster-whisper-medium"
    assert M.MEDIUM.files == ("model.bin", "config.json", "tokenizer.json", "vocabulary.txt")
    assert M.MEDIUM.license.startswith("MIT") and not M.MEDIUM.required
    assert M.MEDIUM.min_bytes < M.MEDIUM.exact_bytes
    assert {e: s.key for e, s in M.ENGINE_MODEL.items()} == {"whisper-ja-b": "whisper-ja", "whisper-ja": "whisper-ja",
                                                            "medium": "medium"}


def _fill(d, spec, size=None, skip=()):
    d.mkdir(parents=True, exist_ok=True)
    for f in spec.files:
        if f not in skip:
            with open(d / f, "wb") as fh:
                if f == spec.weights:
                    fh.truncate(size if size is not None else spec.min_bytes)   # 稀疏文件，不真的占空间
                else:
                    fh.write(b"{}")


def test_model_inspect_states(tmp_path, monkeypatch):
    monkeypatch.setenv("KOELRC_MODELS_DIR", str(tmp_path))
    s = M.ASMR_VAD
    assert M.inspect(s)["state"] == "missing_dir"
    d = tmp_path / s.dirname
    d.mkdir()
    assert M.inspect(s) == {"path": str(d), "missing": ["model.onnx"], "weights_bytes": None, "state": "incomplete"}
    _fill(d, s, size=134)                                        # Git LFS 指针那么大
    assert M.inspect(s)["state"] == "too_small"
    _fill(d, s)
    assert M.inspect(s)["state"] == "ok"
    w = M.WHISPER_JA
    _fill(tmp_path / w.dirname, w, skip=("vocabulary.json",))
    r = M.inspect(w)
    assert r["state"] == "incomplete" and r["missing"] == ["vocabulary.json"]


# ---------------------------------------------------------------- 5. doctor：模型、显存、--json、--test-backend
def _no_gpu(monkeypatch):
    monkeypatch.setattr(doctor, "_gpus", lambda: (None, "找不到 nvidia-smi"))


def _gpu(monkeypatch, total, free):
    monkeypatch.setattr(doctor, "_gpus", lambda: ([{"name": "Fake GPU", "total_gb": total, "free_gb": free}], ""))


def _checks(rep):
    return {c["id"]: c for c in rep.checks}


def test_doctor_model_rows_tell_agent_what_to_do(tmp_path, monkeypatch):
    monkeypatch.setenv("KOELRC_MODELS_DIR", str(tmp_path))
    _no_gpu(monkeypatch)
    _fill(tmp_path / M.ASMR_VAD.dirname, M.ASMR_VAD, size=10)
    rep = doctor.Report()
    assert doctor.check_asr(rep) is False
    c = _checks(rep)
    w, v = c["asr.model.whisper-ja"], c["asr.model.asmr-vad"]
    assert w["status"] == "fail" and w["data"]["state"] == "missing_dir" and "目录不存在" in w["message"]
    assert v["status"] == "fail" and v["data"]["state"] == "too_small" and "Git LFS" in v["message"]
    for x in (w["fix"], w["data"]["path"]):
        assert str(tmp_path / "whisper-ja-1.5B-ct2") in x
    assert "TransWithAI/whisper-ja-1.5B-ct2" in w["fix"] and "preprocessor_config.json" in w["fix"]
    assert "没有声明协议" in w["fix"] and "由用户决定" in w["fix"]
    assert w["data"]["repo"] == "TransWithAI/whisper-ja-1.5B-ct2" and len(w["data"]["required_files"]) == 5
    if "asr.model.medium" in c:
        assert c["asr.model.medium"]["status"] == "ok" and c["asr.model.medium"]["data"]["installed"] is False
    _fill(tmp_path / M.WHISPER_JA.dirname, M.WHISPER_JA, skip=("tokenizer.json",))
    rep = doctor.Report()
    doctor.check_asr(rep)
    w = _checks(rep)["asr.model.whisper-ja"]
    assert w["data"]["state"] == "incomplete" and w["data"]["missing"] == ["tokenizer.json"] and "缺文件" in w["message"]


def test_doctor_all_models_present(tmp_path, monkeypatch):
    monkeypatch.setenv("KOELRC_MODELS_DIR", str(tmp_path))
    _gpu(monkeypatch, 16.0, 14.0)
    monkeypatch.setattr(doctor, "_has", lambda m: True)
    monkeypatch.setattr(doctor, "_decode_check", lambda: "")
    monkeypatch.setattr(doctor, "_find_cublas", lambda: "x/cublas64_12.dll")
    for k in ("WHISPER_JA", "ASMR_VAD"):          # 测试里造的权重文件只有下限那么大，不核对精确字节数
        monkeypatch.setattr(M, k, replace(getattr(M, k), exact_bytes=0))
    for s in (M.WHISPER_JA, M.ASMR_VAD):
        _fill(tmp_path / s.dirname, s)
    rep = doctor.Report()
    assert doctor.check_asr(rep) is True
    assert all(c["status"] == "ok" for c in rep.checks), [c for c in rep.checks if c["status"] != "ok"]


def test_doctor_medium_engine_needs_no_whisper_ja(tmp_path, monkeypatch):
    m_dir = tmp_path / "models"
    monkeypatch.setenv("KOELRC_MODELS_DIR", str(m_dir))
    use_cfg(tmp_path, monkeypatch, '[asr]\nengine = "medium"\n')
    _gpu(monkeypatch, 16.0, 14.0)
    monkeypatch.setattr(doctor, "_has", lambda m: True)
    monkeypatch.setattr(doctor, "_decode_check", lambda: "")
    monkeypatch.setattr(doctor, "_find_cublas", lambda: "x/cublas64_12.dll")
    for k in ("MEDIUM", "ASMR_VAD"):              # 造的权重文件只有下限那么大，不核对精确字节数
        monkeypatch.setattr(M, k, replace(getattr(M, k), exact_bytes=0))
    for s in (M.MEDIUM, M.ASMR_VAD):
        _fill(m_dir / s.dirname, s)
    rep = doctor.Report()
    assert doctor.check_asr(rep) is True
    assert all(c["status"] != "fail" for c in rep.checks)


def test_doctor_medium_engine_missing_model_says_where_to_get_it(tmp_path, monkeypatch):
    m_dir = tmp_path / "models"
    monkeypatch.setenv("KOELRC_MODELS_DIR", str(m_dir))
    use_cfg(tmp_path, monkeypatch, '[asr]\nengine = "medium"\n')
    _gpu(monkeypatch, 16.0, 14.0)
    monkeypatch.setattr(doctor, "_has", lambda m: True)
    monkeypatch.setattr(doctor, "_decode_check", lambda: "")
    monkeypatch.setattr(doctor, "_find_cublas", lambda: "x/cublas64_12.dll")
    _fill(m_dir / M.MEDIUM.dirname, M.MEDIUM, skip=("tokenizer.json",))
    rep = doctor.Report()
    assert doctor.check_asr(rep) is False
    m = _checks(rep)["asr.model.medium"]
    assert m["status"] == "fail" and m["data"]["state"] == "incomplete" and m["data"]["missing"] == ["tokenizer.json"]
    assert "Systran/faster-whisper-medium" in m["fix"] and "vocabulary.txt" in m["fix"] and "MIT" in m["fix"]


@pytest.mark.parametrize("total,free,status,word", [(16.0, 14.0, "ok", "够"), (16.0, 6.0, "warn", "别的程序占着"),
                                                    (8.0, 7.5, "fail", "总共只有")])
def test_vram_verdict(total, free, status, word):
    st, msg, fix, need = doctor.vram_verdict(C.AsrConf(), total, free)
    assert (st, need) == (status, 12.5) and word in msg
    if status == "fail":
        assert "batch_size" in fix and "compute_type" in fix and "device" in fix and "[asr]" in fix


def test_vram_verdict_unmeasured_combo():
    st, msg, fix, need = doctor.vram_verdict(C.AsrConf(batch_size=12), 16.0, 14.0)
    assert st == "warn" and need is None and "没有" in msg and "实测数据" in msg and "float16/16" in msg


def test_doctor_gpu_missing_depends_on_device(tmp_path, monkeypatch):
    _no_gpu(monkeypatch)
    rep = doctor.Report()
    doctor.check_asr(rep)
    g = _checks(rep)["asr.gpu"]
    assert g["status"] == "fail" and "device" in g["fix"] and "cpu" in g["fix"]
    use_cfg(tmp_path, monkeypatch, '[asr]\ndevice = "cpu"\n')
    rep = doctor.Report()
    doctor.check_asr(rep)
    c = _checks(rep)
    assert c["asr.gpu"]["status"] == "ok" and c["asr.settings"]["status"] == "warn" and "非常慢" in c["asr.settings"]["message"]
    assert "int8" in c["asr.settings"]["fix"] and "asr.vram" not in c


def test_doctor_json_shape_and_exit_code(tmp_path, monkeypatch, capsys):
    _no_gpu(monkeypatch)
    monkeypatch.setattr(translate, "lms_path", lambda: "/nonexistent/lms")
    monkeypatch.setattr(doctor.shutil, "which", lambda x: None)
    assert cli.main(["doctor", "--json"]) == 1
    out = capsys.readouterr().out
    d = json.loads(out)                                           # stdout 只有一个 JSON 文档
    assert d["ok"] is False and d["verdict"] == "not_ready" and d["counts"]["fail"] >= 1 and d["test_backend"] is False
    ids = [c["id"] for c in d["checks"]]
    assert len(ids) == len(set(ids))
    for c in d["checks"]:
        assert set(c) == {"id", "group", "status", "title", "message", "fix", "data"}
        assert c["status"] in ("ok", "warn", "fail") and c["group"] in doctor.GROUPS
    for i in ("paths.data_dir", "paths.models_dir", "paths.glossary_dir", "proofread.config", "asr.packages",
              "asr.settings", "asr.model.whisper-ja", "asr.model.asmr-vad", "asr.gpu"):
        assert i in ids
    assert any(c["group"] == "offline" and c["status"] != "fail" for c in d["checks"])
    by = {c["id"]: c for c in d["checks"]}
    assert by["paths.models_dir"]["data"]["path"] == C.path("models_dir")
    assert by["proofread.config"]["data"]["expected_path"] == C.user_path()


def test_doctor_human_output_and_ok_exit(tmp_path, monkeypatch, capsys):
    use_cfg(tmp_path, monkeypatch, '[backend.t]\nprotocol = "openai"\nmodel = "m"\nbase_url = "http://127.0.0.1:9/v1"\n')
    monkeypatch.setenv("KOELRC_MODELS_DIR", str(tmp_path / "m"))
    for s in (M.WHISPER_JA, M.ASMR_VAD):
        _fill(tmp_path / "m" / s.dirname, s)
    _gpu(monkeypatch, 16.0, 14.0)
    monkeypatch.setattr(doctor, "_has", lambda m: True)
    monkeypatch.setattr(doctor, "_decode_check", lambda: "")
    monkeypatch.setattr(doctor, "_find_cublas", lambda: "x/cublas64_12.dll")
    monkeypatch.setattr(translate, "lms_path", lambda: "/nonexistent/lms")
    monkeypatch.setattr(doctor.shutil, "which", lambda x: None)
    monkeypatch.setattr(P.Backend, "complete", lambda *a, **k: pytest.fail("默认 doctor 不能发请求"))
    assert cli.main(["doctor"]) == 0
    out = capsys.readouterr().out
    assert "== 目录" in out and "== 本地识别" in out and "结论：可以跑" in out and "[FAIL]" not in out
    assert len(out.splitlines()) < 40                              # 一屏内看得完


def _two_backends(tmp_path, monkeypatch):
    use_cfg(tmp_path, monkeypatch, '[proofread]\nchain = ["a", "b", "c"]\n'
            '[backend.a]\nprotocol = "openai"\nmodel = "m1"\nbase_url = "http://127.0.0.1:9/v1"\n'
            '[backend.b]\nprotocol = "openai"\nmodel = "m2"\nbase_url = "http://127.0.0.1:9/v1"\n'
            '[backend.c]\nprotocol = "openai"\nmodel = "m3"\napi_key_env = "KOELRC_T_NOKEY"\n')
    monkeypatch.delenv("KOELRC_T_NOKEY", raising=False)


def test_doctor_test_backend_reports_each(tmp_path, monkeypatch):
    _two_backends(tmp_path, monkeypatch)
    calls = []

    def complete(self, system, user, targets=None):
        calls.append(self.name)
        assert system == P.system_for() and targets == [0, 1] and "今日はいい天気ですね。" in user
        if self.name == "a":
            return json.dumps([{"i": 0, "ja": "今日はいい天気ですね。", "zh": "今天天气真好啊。"},
                               {"i": 1, "ja": "駅まで一緒に歩きましょうか。", "zh": "一起走到车站吧？"}], ensure_ascii=False)
        raise P.Refused("b refusal (policy)")
    monkeypatch.setattr(P.Backend, "complete", complete)
    rep = doctor.Report()
    assert doctor.check_proofread(rep, test_backend=True) is True
    c = _checks(rep)
    assert calls == ["a", "b"]                                     # c 没 key：不发请求
    assert c["proofread.backend.a.live"]["status"] == "ok" and c["proofread.backend.a.live"]["data"]["result"] == "ok"
    assert isinstance(c["proofread.backend.a.live"]["data"]["seconds"], float)
    assert c["proofread.backend.b.live"]["data"]["result"] == "refused" and "拒答" in c["proofread.backend.b.live"]["message"]
    assert c["proofread.live"]["status"] == "ok" and c["proofread.live"]["data"]["usable"] == ["a"]


@pytest.mark.parametrize("exc,kind", [(P.Unavailable("HTTP 401"), "unavailable"), (P.TechFail("timeout"), "techfail"),
                                      (RuntimeError("HTTP 400"), "techfail")])
def test_doctor_test_backend_failures(tmp_path, monkeypatch, exc, kind):
    _two_backends(tmp_path, monkeypatch)

    def complete(self, *a, **k):
        raise exc
    monkeypatch.setattr(P.Backend, "complete", complete)
    rep = doctor.Report()
    assert doctor.check_proofread(rep, test_backend=True) is False   # 一个都没通：fail
    c = _checks(rep)
    assert c["proofread.backend.a.live"]["data"]["result"] == kind and c["proofread.live"]["status"] == "fail"


def test_probe_bad_format_is_techfail(monkeypatch):
    b = P.Backend(C.BackendConf("x", "openai", "m", base_url="http://127.0.0.1:9/v1"))
    monkeypatch.setattr(P.Backend, "complete", lambda *a, **k: '[{"i": 0, "ja": "a", "zh": "b"}]')
    kind, secs, detail = doctor.probe_backend(b)
    assert kind == "techfail" and "格式" in detail


def test_doctor_help_mentions_cost(capsys):
    with pytest.raises(SystemExit):
        cli.main(["doctor", "--help"])
    out = capsys.readouterr().out
    assert "--json" in out and "--test-backend" in out and "费用" in out and "真实请求" in out


# ---------------------------------------------------------------- 6. [sakura]
def test_sakura_from_config_and_env(tmp_path, monkeypatch):
    monkeypatch.delenv("KOELRC_LMS_URL", raising=False)
    monkeypatch.delenv("KOELRC_LOCAL_MODEL", raising=False)
    assert C.Config(None).sakura.enabled is False
    assert translate.base_url() == "http://127.0.0.1:12306" and translate.model_name() == "sakura-14b-qwen2.5-v1.0"
    assert translate.port() == "12306"
    use_cfg(tmp_path, monkeypatch, '[sakura]\nenabled = true\nbase_url = "http://127.0.0.1:1234/"\nmodel = "my-sakura"\n'
                                   f'lms = {json.dumps(str(tmp_path / "lms.exe"))}\n')
    assert C.current().sakura.enabled is True
    assert translate.base_url() == "http://127.0.0.1:1234" and translate.port() == "1234"
    assert translate.model_name() == "my-sakura" and translate.lms_path() == str(tmp_path / "lms.exe")
    monkeypatch.setenv("KOELRC_LOCAL_MODEL", "env-model")
    assert translate.model_name() == "env-model"
    with pytest.raises(C.ConfigError, match="enabled"):
        C.parse(tomllib.loads('[sakura]\nenabled = "yes"\n'))
    with pytest.raises(C.ConfigError, match="port"):
        C.parse(tomllib.loads('[sakura]\nport = 1\n'))


def test_sakura_call_uses_configured_url_and_model(tmp_path, monkeypatch):
    use_cfg(tmp_path, monkeypatch, '[sakura]\nbase_url = "http://127.0.0.1:1234"\nmodel = "my-sakura"\n')
    seen = {}

    class Fake:
        def post(self, url, json):
            seen.update(url=url, model=json["model"])
            return type("R", (), {"raise_for_status": lambda s: None,
                                  "json": lambda s: {"choices": [{"message": {"content": "好"}}]}})()
    assert translate.call(["a"], [], client=Fake()) == "好"
    assert seen == {"url": "http://127.0.0.1:1234/v1/chat/completions", "model": "my-sakura"}


def test_doctor_offline_uses_configured_model(tmp_path, monkeypatch):
    use_cfg(tmp_path, monkeypatch, '[sakura]\nenabled = true\nmodel = "my-sakura"\n')
    lms = tmp_path / "lms.exe"
    lms.write_bytes(b"")
    monkeypatch.setattr(translate, "lms_path", lambda: str(lms))
    monkeypatch.setattr(doctor, "_run", lambda cmd: "not running" if "status" in cmd else "sakura-other")
    monkeypatch.setattr(translate, "loaded_models", lambda: [])
    rep = doctor.Report()
    doctor.check_offline(rep)
    m = _checks(rep)["offline.model"]
    assert m["status"] == "warn" and "my-sakura" in m["title"]


# ---------------------------------------------------------------- 7. 配置示例
def test_example_config_has_optional_sections_with_defaults():
    path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "examples", "config.example.toml")
    text = open(path, encoding="utf-8").read()
    data = tomllib.loads(text)
    assert data["paths"] == {} and data["asr"] == {} and data["sakura"] == {}    # 可选项都是注释掉的
    for k in ("data_dir", "models_dir", "glossary_dir", 'engine = "whisper-ja-b"', 'device = "cuda"',
              'compute_type = "float16"', "batch_size = 16", "enabled = false",
              'base_url = "http://127.0.0.1:12306"', 'model = "sakura-14b-qwen2.5-v1.0"'):
        assert k in text
    data["backend"]["main"]["model"] = "claude-haiku-4-5-20251001"
    cfg = C.parse(data, path)
    assert cfg.asr == C.AsrConf() and cfg.sakura == C.SakuraConf() and cfg.paths == {}


def test_doctor_warns_when_env_overrides_base_url(tmp_path, monkeypatch):
    # 配置里没写 base_url 时 SDK 会用环境变量里的地址，回显时脱敏路径和查询串
    p = tmp_path / "c.toml"
    p.write_text('[backend.a]\nprotocol = "anthropic"\nmodel = "m"\napi_key_env = "K_A"\n'
                 '[backend.b]\nprotocol = "anthropic"\nmodel = "m"\napi_key_env = "K_A"\nbase_url = "https://example.invalid"\n',
                 encoding="utf-8")
    monkeypatch.setenv("KOELRC_CONFIG", str(p))
    monkeypatch.setenv("K_A", "x")
    monkeypatch.setenv("ANTHROPIC_BASE_URL", "https://u:secret@proxy.example.invalid:8443/v1/private-tok?key=123")
    rep = doctor.Report()
    doctor.check_proofread(rep)
    by = {c["id"]: c for c in rep.checks}
    row = by["proofread.backend.a.base_url"]
    assert row["status"] == "warn" and "proxy.example.invalid" in row["message"]
    assert "secret" not in json.dumps(row) and "private-tok" not in json.dumps(row) and "123" not in json.dumps(row)
    assert "proofread.backend.b.base_url" not in by


def test_doctor_decode_and_cublas_checks(monkeypatch, tmp_path):
    # 包都装了但一解码就报错（faster-whisper 与 av 版本不兼容）、Windows 上找不到 cuBLAS：都要判失败并给出修法
    monkeypatch.setattr(doctor, "_has", lambda m: True)
    monkeypatch.setattr(doctor, "_decode_check", lambda: "TypeError: open() got an unexpected keyword argument 'metadata_errors'")
    monkeypatch.setattr(doctor, "_find_cublas", lambda: None)
    monkeypatch.setattr(doctor.os, "name", "nt")
    rep = doctor.Report()
    assert doctor.check_asr(rep) is False
    by = {c["id"]: c for c in rep.checks}
    assert by["asr.decode"]["status"] == "fail" and "constraints" in by["asr.decode"]["fix"]
    assert by["asr.cublas"]["status"] == "fail" and "nvidia-cublas-cu12" in by["asr.cublas"]["fix"]


def test_vram_verdict_fails_when_nothing_fits_free_memory():
    # 卡够大，但被别的程序占满：不能再说「可以跑」
    st, msg, fix, need = doctor.vram_verdict(C.AsrConf(), 16.0, 0.5)
    assert st == "fail" and "现在跑不了" in msg and "不要硬跑" in fix


def test_model_size_mismatch_is_warned(tmp_path, monkeypatch):
    from koelrc import models as M
    monkeypatch.setenv("KOELRC_MODELS_DIR", str(tmp_path))
    d = tmp_path / M.ASMR_VAD.dirname
    d.mkdir()
    (d / "model.onnx").write_bytes(b"\0" * (M.ASMR_VAD.min_bytes + 1))    # 过了下限，但不是核对过的大小
    r = M.inspect(M.ASMR_VAD)
    assert r["state"] == "ok" and r["size_mismatch"] is True
    rep = doctor.Report()
    doctor._model_row(rep, M.ASMR_VAD)
    assert rep.checks[0]["status"] == "warn" and str(M.ASMR_VAD.exact_bytes) in rep.checks[0]["message"]


def test_explain_failure_gives_hint_and_last_line():
    msg = asr.explain_failure("Traceback ...\n  File x\nRuntimeError: Library cublas64_12.dll is not found or cannot be loaded\n")
    assert msg.startswith("本地识别失败：RuntimeError: Library cublas64_12.dll") and "nvidia-cublas-cu12" in msg
    assert "怎么修" not in asr.explain_failure("ValueError: something else")
    assert "constraints-known-good.txt" in asr.explain_failure("TypeError: open() got an unexpected keyword argument 'metadata_errors'")


def test_worker_env_includes_pip_installed_gpu_libs(tmp_path, monkeypatch, inproc_worker):
    monkeypatch.setattr(asr, "transcribe", lambda *a, **k: {"duration": 1.0, "segments": [], "elapsed_s": 0.1})
    monkeypatch.setattr(asr, "gpu_lib_dirs", lambda: ["LIBDIR_A", "LIBDIR_B"])
    asr.run_subprocess("a.wav", str(tmp_path / "o.json"), "whisper-ja-b", None)
    var = "PATH" if os.name == "nt" else "LD_LIBRARY_PATH"
    assert inproc_worker["env"][var].split(os.pathsep)[:2] == ["LIBDIR_A", "LIBDIR_B"]


def test_sub_no_writeback_does_not_touch_library(tmp_path, monkeypatch):
    # --no-writeback：现成的 vtt 不转、音乐库里不出现新文件；识别计划仍按「转完之后」算
    from koelrc import works
    lib = tmp_path / "lib" / "W"
    lib.mkdir(parents=True)
    (lib / "01 a.mp3").write_bytes(b"x")
    (lib / "01 a.mp3.vtt").write_text("WEBVTT\n\n00:00:01.000 --> 00:00:02.000\n你好\n", encoding="utf-8")
    (lib / "02 b.mp3").write_bytes(b"x")
    before = sorted(p.name for p in lib.iterdir())
    r = works.prepare(str(lib), data=str(tmp_path / "data"), convert=False)
    assert sorted(p.name for p in lib.iterdir()) == before
    assert r["converted"] and r["wrote_converted"] is False
    assert sum(t["tracks"] for t in r["to_recognize"]) == 1      # 只有 02 要识别
    r2 = works.prepare(str(lib), data=str(tmp_path / "data"))
    assert r2["wrote_converted"] is True and (lib / "01 a.lrc").exists()


def test_decode_reads_wav_as_mono_float32(tmp_path):
    # koelrc 自己解码（不经 faster-whisper 的 decode_audio），所以 PyAV 18 和 19 都能用
    pytest.importorskip("av")
    import wave
    import numpy as np
    p = tmp_path / "t.wav"
    with wave.open(str(p), "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes((np.full((16000, 2), 8192, dtype=np.int16)).tobytes())
    wav = asr.decode(str(p))
    assert wav.dtype == np.float32 and len(wav) == 16000 and abs(float(wav.mean()) - 0.25) < 0.01
