"""工程债务清理的回归测试：key 查找顺序、HTTP 客户端关闭、懒加载单例加锁、out/ 目录碰撞。"""
import json
import os
import threading

import pytest

from koelrc import evaluate, pipeline, proofread as P, translate


# ---------------------------------------------------------------- Backend.key
# 现在每个后端只有一个 api_key_env + 一个 api_key_file（来自配置），原「第二个环境变量名」的测试已删。
def _backend(tmp_path, content=None):
    from koelrc import config as C
    kf = tmp_path / "key.txt"
    if content is not None:
        kf.write_text(content, encoding="utf-8")
    return P.Backend(C.BackendConf("t", "openai", "m", api_key_env="KOELRC_TEST_KEY_A", api_key_file=str(kf)))


def test_key_prefers_environment_over_file(tmp_path, monkeypatch):
    monkeypatch.setenv("KOELRC_TEST_KEY_A", " env-key \n")
    assert _backend(tmp_path, "file-key").key() == "env-key"


def test_key_falls_back_to_file(tmp_path, monkeypatch):
    monkeypatch.delenv("KOELRC_TEST_KEY_A", raising=False)
    assert _backend(tmp_path, "file-key\n").key() == "file-key"


def test_key_missing_raises(tmp_path, monkeypatch):
    monkeypatch.delenv("KOELRC_TEST_KEY_A", raising=False)
    b = _backend(tmp_path)
    with pytest.raises(P.Unavailable):
        b.key()
    assert not b.available()


def test_no_winreg_lookup():
    assert not hasattr(P, "_user_env")


# ---------------------------------------------------------------- httpx.Client 关闭
class _Resp:
    status_code = 200
    headers: dict = {}
    text = ""

    def __init__(self, data):
        self._d = data

    def json(self):
        return self._d

    def raise_for_status(self):
        pass


class _FakeClient:
    made: list = []

    def __init__(self, *a, **k):
        self.closed = False
        _FakeClient.made.append(self)

    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.close()

    def close(self):
        self.closed = True

    def post(self, *a, **k):
        return _Resp({"content": [{"type": "text", "text": "ok"}], "choices": [{"message": {"content": "ok"}}]})


# 校对后端已不再用 httpx.Client（改用 SDK client：每个后端一个、长期复用），
# 原 test_backend_send_closes_own_client_only 已删；「client 只建一次」见 test_providers.py。


def test_translate_call_closes_own_client_only(monkeypatch):
    monkeypatch.setattr(translate.httpx, "Client", _FakeClient)
    _FakeClient.made.clear()
    assert translate.call(["a"], []) == "ok"
    assert len(_FakeClient.made) == 1 and _FakeClient.made[0].closed
    mine = _FakeClient()
    assert translate.call(["a"], [], client=mine) == "ok" and not mine.closed


# ---------------------------------------------------------------- 懒加载单例只初始化一次
@pytest.mark.parametrize("mod, fn", [(P, "kana"), (evaluate, "reading")])
def test_kks_lazy_init_once_under_threads(monkeypatch, mod, fn):
    import sys
    import time
    import types
    n = []

    class K:
        def convert(self, t):
            return [{"hira": t}]

    def factory():
        n.append(1)
        time.sleep(0.05)  # 拉长初始化窗口，没锁就会有多个线程进来
        return K()

    monkeypatch.setitem(sys.modules, "pykakasi", types.SimpleNamespace(kakasi=factory))
    monkeypatch.setattr(mod, "_kks", None)
    ts = [threading.Thread(target=getattr(mod, fn), args=("あ",)) for _ in range(8)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    assert len(n) == 1


# ---------------------------------------------------------------- 导出目录
def test_out_root_single_dir_keeps_leaf_name(tmp_path):
    a = [str(tmp_path / "x" / "无音效" / f"{i}.wav") for i in (1, 2)]
    root = pipeline.out_root_of(a)
    assert {pipeline._out_sub(p, root) for p in a} == {"无音效"}


def test_out_root_sibling_dirs_unchanged(tmp_path):
    a = [str(tmp_path / "w" / d / "01.wav") for d in ("有音效", "无音效")]
    root = pipeline.out_root_of(a)
    assert [pipeline._out_sub(p, root) for p in a] == ["有音效", "无音效"]


def test_out_root_same_leaf_gets_distinct_subdirs(tmp_path):
    a = [str(tmp_path / "w" / cd / "无音效" / "01.wav") for cd in ("CD1", "CD2")]
    root = pipeline.out_root_of(a)
    subs = [pipeline._out_sub(p, root) for p in a]
    assert subs == [os.path.join("CD1", "无音效"), os.path.join("CD2", "无音效")]


def test_out_root_empty_and_fallback():
    assert pipeline.out_root_of([]) is None
    assert pipeline._out_sub(os.path.join("a", "b", "x.wav"), None) == "b"


def _run_export(tmp_path, monkeypatch, audios):
    from koelrc import stage
    monkeypatch.setattr(pipeline, "probe_s", lambda p: None)            # 不合并：每个音频各自一轨
    monkeypatch.setattr(pipeline, "asr_stages", lambda items, *a, **k: [stage.write(
        os.path.join(td, "20_asr.t.json"), "asr", "h0",
        {"segments": [{"start": 0.0, "end": 1.0, "text": "すきです"}]}) for _, td in items])

    def complete(self, system, user, **kw):
        ids = [json.loads(l)["i"] for l in user.splitlines() if l.startswith('{"i"') and not l.endswith("（上下文）")]
        return json.dumps([{"i": i, "ja": "すきです", "zh": "喜欢"} for i in ids], ensure_ascii=False)
    monkeypatch.setattr(P.Backend, "complete", complete)
    cfg = tmp_path / "koelrc.toml"  # 校对后端现在来自配置文件：给一个不要 key 的本地后端
    cfg.write_text('[backend.t]\nprotocol = "openai"\nmodel = "m"\nbase_url = "http://127.0.0.1:9/v1"\n',
                   encoding="utf-8")
    monkeypatch.setenv("KOELRC_CONFIG", str(cfg))
    work = tmp_path / "work"
    work.mkdir()
    pipeline.run(str(work), audios, use_glossary=False)
    return work


def test_export_same_leaf_dirs_do_not_overwrite(tmp_path, monkeypatch):
    a = [str(tmp_path / "src" / cd / "无音效" / "01.wav") for cd in ("CD1", "CD2")]
    work = _run_export(tmp_path, monkeypatch, a)
    got = sorted(os.path.relpath(p, work / "out").replace(os.sep, "/") for p in map(str, (work / "out").rglob("*.lrc")))
    assert got == ["CD1/无音效/01.lrc", "CD2/无音效/01.lrc"]


def test_export_single_dir_path_unchanged(tmp_path, monkeypatch):
    a = [str(tmp_path / "src" / "无音效" / "01.wav")]
    work = _run_export(tmp_path, monkeypatch, a)
    assert (work / "out" / "无音效" / "01.lrc").is_file()


def test_cached_tracks_scans_nested_out(tmp_path):
    from koelrc import lrc, stage
    from koelrc.subs import Cue
    work = tmp_path
    td = work / "tracks" / "01"
    lines = [{"id": "01-0000", "start": 0.0, "end": 1.0, "ja": "すき", "src": {}, "flags": [], "drop": None}]
    stage.write(str(td / "20_asr.t.json"), "asr", "h0", {"segments": [{}]})
    stage.write(str(td / "40_lines.json"), "clean", "h1", {"lines": lines})
    stage.write(str(td / "60_final.json"), "export", "h2", {"lines": [{"start": 0.0, "end": 1.0, "ja": "すき", "zh": "喜欢"}]})
    d = work / "out" / "CD1" / "无音效"
    d.mkdir(parents=True)
    lrc.write_lrc(str(d / "01.lrc"), lrc.to_lrc([Cue(0.0, 1.0, "喜欢")]))
    t = pipeline.cached_tracks(str(work))[0]
    assert t["located"]
    assert os.path.normpath(t["audio"]) == os.path.normpath(str(work / "audio" / "CD1" / "无音效" / "01.wav"))


# ---------------------------------------------------------------- 管道输出编码 / eval 缺 pykakasi
def test_help_is_utf8_when_piped():
    import subprocess
    import sys
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONIOENCODING", "PYTHONUTF8")}
    env["PYTHONPATH"] = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
    r = subprocess.run([sys.executable, "-m", "koelrc", "--help"], capture_output=True, env=env, timeout=60)
    out = r.stdout.decode("utf-8")  # 解不开会直接抛错
    assert r.returncode == 0 and "字幕转成 LRC" in out and "eval" not in out


def test_score_skips_reading_without_pykakasi(monkeypatch):
    import builtins
    real = builtins.__import__

    def fake(name, *a, **k):
        if name == "pykakasi":
            raise ImportError(name)
        return real(name, *a, **k)

    monkeypatch.setattr(evaluate, "_kks", None)
    monkeypatch.setattr(builtins, "__import__", fake)
    sc = evaluate.score("今日は晴れ", "今日は雨")
    assert sc["reading"] is None and sc["surface"]["cer"] > 0
    assert evaluate.pooled([sc], "reading") is None
    assert evaluate.pooled([sc], "surface")["ref"] > 0


def test_asr_worker_keeps_cwd_and_finds_package(tmp_path, monkeypatch, inproc_worker):
    # 识别子进程必须沿用调用方的当前目录；模型目录另经环境变量传绝对路径
    from koelrc import asr
    monkeypatch.setattr(asr, "transcribe", lambda *a, **k: {"duration": 1.0, "segments": [], "elapsed_s": 0.1})
    asr.run_subprocess("a.wav", str(tmp_path / "o.json"), "whisper-ja-b", None)
    assert "cwd" not in inproc_worker
    assert os.path.dirname(os.path.dirname(asr.__file__)) in inproc_worker["env"]["PYTHONPATH"].split(os.pathsep)