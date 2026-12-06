"""校对后端这一层：配置加载、两个 SDK 适配（请求参数、响应和异常归类）、Message Batches、未配置时的报错。

全部用假的 SDK client，不联网。"""
import json
import threading
import time
from types import SimpleNamespace

import anthropic
import httpx2
import openai
import pytest

from koelrc import config as C, proofread as P


# ---------------------------------------------------------------- 工具
REAL_USER_PATH = C.user_path  # 下面的夹具会把它换掉


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    """不读开发机上真实的配置：清掉 KOELRC_CONFIG，换到空目录，用户配置目录指到不存在的文件。"""
    monkeypatch.delenv(C.ENV, raising=False)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(C, "user_path", lambda: str(tmp_path / "userdir" / "config.toml"))
    P.USAGE.clear()


def write_cfg(path, text, monkeypatch=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    if monkeypatch is not None:
        monkeypatch.setenv(C.ENV, str(path))
    return str(path)


def conf(**kw):
    kw.setdefault("name", "b")
    kw.setdefault("protocol", "anthropic")
    kw.setdefault("model", "test-model")
    return C.BackendConf(**kw)


class R:
    """假的 SDK 响应对象：只需要 to_dict()。"""

    def __init__(self, d):
        self.d = d

    def to_dict(self):
        return self.d


def amsg(text="[1]", stop="end_turn", usage=None, **kw):
    content = [{"type": "thinking", "thinking": ""}] + ([{"type": "text", "text": text}] if text else [])
    return {"content": content, "stop_reason": stop, "usage": usage or {"input_tokens": 10, "output_tokens": 5}, **kw}


def ochat(content="[1]", finish="stop", usage=None, **msg):
    return {"choices": [{"finish_reason": finish, "message": {"role": "assistant", "content": content, **msg}}],
            "usage": usage or {"prompt_tokens": 10, "completion_tokens": 5}}


def status_err(sdk, code, body=None):
    req = httpx2.Request("POST", "http://test.invalid/v1/x")
    body = body if body is not None else {"error": {"type": "api_error", "message": "boom"}}
    return sdk.APIStatusError(f"Error code: {code} - {body}", response=httpx2.Response(code, request=req, json=body),
                              body=body)


def timeout_err(sdk):
    return sdk.APITimeoutError(request=httpx2.Request("POST", "http://test.invalid/v1/x"))


class FakeSDKClient:
    """两个 SDK client 的最小替身。script：按顺序取的回答（dict = 正常响应，Exception = 抛出）。"""
    made: list = []

    def __init__(self, script=None, retries=None, **kw):
        time.sleep(0.02)  # 拉长构造窗口：没锁就会建出多个
        self.kw, self.retries = kw, retries if retries is not None else kw.get("max_retries")
        self.script = script if script is not None else FakeSDKClient.script
        self.calls = []
        FakeSDKClient.made.append(self)
        self.messages = SimpleNamespace(stream=self._stream, batches=None)
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def with_options(self, **kw):
        c = object.__new__(FakeSDKClient)
        c.__dict__.update(self.__dict__, retries=kw.get("max_retries"))
        c.messages = SimpleNamespace(stream=c._stream, batches=None)
        c.chat = SimpleNamespace(completions=SimpleNamespace(create=c._create))
        return c

    def _next(self, params):
        self.calls.append((self.retries, params))
        x = self.script.pop(0)
        if isinstance(x, Exception):
            raise x
        return R(x)

    def _stream(self, **params):
        me = self

        class Ctx:
            def __enter__(self):
                return SimpleNamespace(get_final_message=lambda: me._next(params))

            def __exit__(self, *a):
                return False
        return Ctx()

    def _create(self, **params):
        return self._next(params)


@pytest.fixture
def fake_sdk(monkeypatch):
    FakeSDKClient.made = []
    FakeSDKClient.script = []
    monkeypatch.setattr(anthropic, "Anthropic", FakeSDKClient)
    monkeypatch.setattr(openai, "OpenAI", FakeSDKClient)
    return FakeSDKClient


# ---------------------------------------------------------------- 配置：查找顺序
MIN = '[backend.x]\nprotocol = "openai"\nmodel = "m"\n'


def test_find_order(tmp_path, monkeypatch):
    assert C.find() is None and C.load() == C.Config(None)
    user = write_cfg(tmp_path / "userdir" / "config.toml", MIN)
    assert C.find() == user
    local = write_cfg(tmp_path / "koelrc.toml", MIN)
    assert C.find() == str(tmp_path / "koelrc.toml") == local
    env = write_cfg(tmp_path / "elsewhere" / "my.toml", MIN, monkeypatch)
    assert C.find() == env
    assert C.load().backends["x"].model == "m"


def test_env_pointing_to_missing_file(tmp_path, monkeypatch):
    monkeypatch.setenv(C.ENV, str(tmp_path / "nope.toml"))
    with pytest.raises(C.ConfigError, match="nope.toml"):
        C.find()


def test_user_path_is_config_toml():
    import os
    import platformdirs
    assert REAL_USER_PATH() == os.path.join(platformdirs.user_config_dir("koelrc", appauthor=False), "config.toml")


def test_docstring_example_parses():
    doc = C.__doc__
    toml = doc[doc.index("```toml") + 7: doc.index("```", doc.index("```toml") + 7)]
    import tomllib
    data = tomllib.loads(toml)
    with pytest.raises(C.ConfigError):
        C.parse(data, "example")
    data["backend"]["main"]["model"] = "claude-haiku-4-5-20251001"
    cfg = C.parse(data, "example")
    assert cfg.chain == ("main",)
    m = cfg.backends["main"]
    # price 在示例里是注释掉的：照抄示例的用户只看到 token 数，不会看到一个算成 0 的花费
    assert (m.protocol, m.effort, m.max_tokens, m.batch, m.price) == ("anthropic", "low", 32000, False, None)


def test_chain_defaults_to_definition_order():
    import tomllib
    cfg = C.parse(tomllib.loads(MIN + '[backend.a]\nprotocol = "anthropic"\nmodel = "m2"\n'))
    assert cfg.chain == ("x", "a")


@pytest.mark.parametrize("text, needle", [
    ('[backend.x]\nprotocol = "gemini"\nmodel = "m"\n', "protocol"),
    ('[backend.x]\nprotocol = "openai"\n', "缺 model"),
    ('[backend.x]\nprotocol = "openai"\nmodel = "  "\n', "缺 model"),
    ('[proofread]\nchain = ["x", "y"]\n' + MIN, "'y'"),
    ('[proofread]\nchain = ["x", "x"]\n' + MIN, "重复"),
    ('[proofread]\nchain = []\n' + MIN, "空的"),
    ('[proofread]\nchain = "x"\n' + MIN, "列表"),
    ('[proofread]\norder = ["x"]\n' + MIN, "order"),
    (MIN + 'modle = "typo"\n', "modle"),
    (MIN + 'max_tokens = "many"\n', "整数"),
    (MIN + 'max_tokens = 0\n', "正整数"),
    (MIN + 'batch = true\n', "batch"),
    ('[backend.x]\nprotocol = "anthropic"\nmodel = "m"\njson_schema = true\n', "json_schema"),
    ('[backend.x]\nprotocol = "anthropic"\nmodel = "m"\nextra_body = { a = 1 }\n', "extra_body"),
    (MIN + 'price = [1.0]\n', "price"),
    (MIN + 'price = [1.0, -2]\n', "price"),
    ('[backend.none]\nprotocol = "openai"\nmodel = "m"\n', "保留字"),
    ('[backend.x]\nprotocol = "openai"\nmodel = "<模型 ID>"\n', "占位"),
    ('[backend.x\nprotocol = "openai"\n', "TOML"),
])
def test_config_errors(tmp_path, monkeypatch, text, needle):
    write_cfg(tmp_path / "bad.toml", text, monkeypatch)
    with pytest.raises(C.ConfigError) as ei:
        P.chain()
    msg = str(ei.value)
    assert needle in msg and "bad.toml" in msg


def test_no_backend_sections(tmp_path, monkeypatch):
    write_cfg(tmp_path / "empty.toml", "# nothing\n", monkeypatch)
    with pytest.raises(C.ConfigError, match=r"\[backend"):
        P.chain()


# ---------------------------------------------------------------- 未配置
def test_not_configured_message():
    with pytest.raises(C.ConfigError) as ei:
        P.chain()
    msg = str(ei.value)
    assert "还没有配置校对模型" in msg and C.user_path() in msg and "koelrc.toml" in msg and C.ENV in msg
    assert "examples/config.example.toml" in msg and "--proofread none" in msg
    assert "AGENTS.md" in msg and "koelrc doctor" in msg


def test_pipeline_fails_before_asr_when_unconfigured(tmp_path, monkeypatch):
    from koelrc import pipeline
    monkeypatch.setattr(pipeline, "asr_stages", lambda *a, **k: (_ for _ in ()).throw(AssertionError("ASR ran")))
    with pytest.raises(C.ConfigError, match="还没有配置校对模型"):
        pipeline.run(str(tmp_path), [str(tmp_path / "a.wav")], use_glossary=False)


def test_cli_run_prints_clean_error(tmp_path, monkeypatch, capsys):
    from koelrc import cli, pipeline
    monkeypatch.setattr(pipeline, "asr_stages", lambda *a, **k: (_ for _ in ()).throw(AssertionError("ASR ran")))
    rc = cli.main(["run", "--work", str(tmp_path), "--audio", str(tmp_path / "a.wav")])
    err = capsys.readouterr().err
    assert rc == 2 and "还没有配置校对模型" in err and "Traceback" not in err


def test_proofread_none_needs_no_config(tmp_path, monkeypatch):
    from koelrc import pipeline
    called = []
    monkeypatch.setattr(pipeline, "asr_stages", lambda *a, **k: called.append(1) or (_ for _ in ()).throw(KeyError("stop")))
    with pytest.raises(KeyError):  # 走到了 ASR（没有因为缺配置提前退出）
        pipeline.run(str(tmp_path), [str(tmp_path / "a.wav")], use_glossary=False, proofread_backend="none")
    assert called


def test_preflight_requires_some_key(tmp_path, monkeypatch):
    write_cfg(tmp_path / "c.toml", '[backend.a]\nprotocol = "anthropic"\nmodel = "m"\napi_key_env = "KOELRC_T_A"\n'
                                   '[backend.b]\nprotocol = "openai"\nmodel = "m"\napi_key_file = "~/nonexistent-koelrc-key"\n',
              monkeypatch)
    monkeypatch.delenv("KOELRC_T_A", raising=False)
    with pytest.raises(C.ConfigError) as ei:
        P.preflight()
    assert "KOELRC_T_A" in str(ei.value) and "nonexistent-koelrc-key" in str(ei.value)
    monkeypatch.setenv("KOELRC_T_A", "k")
    assert P.preflight() == "a" and P.preflight("b") == "b"


def test_unknown_backend_name(tmp_path, monkeypatch):
    write_cfg(tmp_path / "c.toml", MIN, monkeypatch)
    with pytest.raises(C.ConfigError, match="'other'.*x"):
        P.chain("other")


def test_registry_reuses_backends_until_file_changes(tmp_path, monkeypatch):
    p = tmp_path / "c.toml"
    write_cfg(p, MIN, monkeypatch)
    a = P.chain()[0]
    assert P.chain()[0] is a
    assert C.current().backends[P.chain()[0].name].model == "m"
    # 同一个时钟刻度里连写两次，修改时间不会变（CI 的 Windows 机器上真的碰到过）。这里把修改时间钉回原值，
    # 模拟这种情况：缓存必须看内容，不能只看修改时间。
    import os
    st = os.stat(p)
    write_cfg(p, MIN.replace('"m"', '"m2"'))
    os.utime(p, ns=(st.st_atime_ns, st.st_mtime_ns))
    assert os.stat(p).st_mtime_ns == st.st_mtime_ns
    assert P.chain()[0].model == "m2"
    assert C.current().backends[P.chain()[0].name].model == "m2"


# ---------------------------------------------------------------- 请求参数
def test_anthropic_request(fake_sdk, monkeypatch):
    monkeypatch.setenv("KOELRC_T_KEY", "sk-test")
    b = P.Backend(conf(effort="low", max_tokens=32000, base_url="http://proxy.invalid", api_key_env="KOELRC_T_KEY"))
    fake_sdk.script = [amsg("[ok]")]
    assert b.complete("SYS", "USER", targets=[0, 1]) == "[ok]"
    cl = fake_sdk.made[0]
    assert cl.kw == {"max_retries": P.MAX_RETRIES, "base_url": "http://proxy.invalid", "api_key": "sk-test"}
    p = cl.calls[0][1]
    assert p == {"model": "test-model", "max_tokens": 32000, "system": "SYS",
                 "messages": [{"role": "user", "content": "USER"}], "output_config": {"effort": "low"}}


def test_anthropic_without_key_settings_lets_sdk_find_credentials(fake_sdk):
    b = P.Backend(conf())
    fake_sdk.script = [amsg()]
    b.complete("s", "u")
    assert "api_key" not in fake_sdk.made[0].kw and "base_url" not in fake_sdk.made[0].kw
    assert "output_config" not in fake_sdk.made[0].calls[0][1]


def test_openai_request(fake_sdk):
    b = P.Backend(conf(protocol="openai", effort="high", base_url="http://127.0.0.1:9/v1", json_schema=True,
                       extra_body={"chat_template_kwargs": {"enable_thinking": False}}, max_tokens=8000))
    fake_sdk.script = [ochat("[ok]")]
    assert b.complete("SYS", "USER", targets=[4, 5, 6]) == "[ok]"
    cl = fake_sdk.made[0]
    assert cl.kw == {"api_key": "no-key", "timeout": P.OPENAI_TIMEOUT, "max_retries": P.MAX_RETRIES,
                     "base_url": "http://127.0.0.1:9/v1"}
    p = cl.calls[0][1]
    assert p["messages"] == [{"role": "system", "content": "SYS"}, {"role": "user", "content": "USER"}]
    assert p["max_tokens"] == 8000 and p["reasoning_effort"] == "high"
    assert p["extra_body"] == {"chat_template_kwargs": {"enable_thinking": False}}
    sc = p["response_format"]["json_schema"]["schema"]
    assert [x["properties"]["i"]["const"] for x in sc["prefixItems"]] == [4, 5, 6]
    assert sc["minItems"] == sc["maxItems"] == 3


def test_openai_minimal_request(fake_sdk, monkeypatch):
    monkeypatch.setenv("KOELRC_T_KEY", "k2")
    b = P.Backend(conf(protocol="openai", api_key_env="KOELRC_T_KEY"))
    fake_sdk.script = [ochat()]
    b.complete("s", "u", targets=[0])
    p = fake_sdk.made[0].calls[0][1]
    assert fake_sdk.made[0].kw["api_key"] == "k2" and "base_url" not in fake_sdk.made[0].kw
    assert not {"reasoning_effort", "response_format", "extra_body"} & set(p)


def test_proofread_track_passes_target_lines_to_schema(fake_sdk, tmp_path, monkeypatch):
    write_cfg(tmp_path / "c.toml",
              '[backend.local]\nprotocol = "openai"\nmodel = "m"\nbase_url = "http://127.0.0.1:9/v1"\njson_schema = true\n',
              monkeypatch)
    lines = [{"id": f"t{i}", "start": i * 2.0, "end": i * 2.0 + 1, "asr": f"すき{i}", "ja": f"すき{i}", "kana": ""}
             for i in range(3)]
    fake_sdk.script = [ochat(json.dumps([{"i": i, "ja": f"すき{i}", "zh": "喜欢"} for i in range(3)],
                                        ensure_ascii=False))]
    res, meta = P.proofread_track(lines, track="t", ctx="", gl={})
    assert all(r["zh"] == "喜欢" and r["by"] == "local" for r in res) and meta["primary"] == "local"
    sc = fake_sdk.made[0].calls[0][1]["response_format"]["json_schema"]["schema"]
    assert [x["properties"]["i"]["const"] for x in sc["prefixItems"]] == [0, 1, 2]


# ---------------------------------------------------------------- 响应归类
def test_anthropic_responses(fake_sdk):
    b = P.Backend(conf())
    fake_sdk.script = [amsg("", stop="refusal", stop_details={"category": "cyber"}), amsg(""), amsg("[1", stop="max_tokens"),
                       amsg("[x]", usage={"input_tokens": 100, "output_tokens": 20, "cache_read_input_tokens": 7})]
    with pytest.raises(P.Refused, match="cyber"):
        b.complete("s", "u")
    with pytest.raises(P.TechFail):  # 只有 thinking 没正文
        b.complete("s", "u")
    with pytest.raises(RuntimeError, match="truncated"):
        b.complete("s", "u")
    assert b.complete("s", "u") == "[x]"
    assert P.USAGE["b"]["calls"] == 4 and P.USAGE["b"]["cache_read"] == 7


def test_openai_responses(fake_sdk):
    b = P.Backend(conf(protocol="openai", base_url="http://127.0.0.1:9/v1"))
    fake_sdk.script = [ochat(None, finish="content_filter"), ochat(None, refusal="I can't help with that"),
                       ochat("  "), ochat("[1", finish="length"),
                       ochat("[x]", reasoning_content="思考过程不该出现在结果里",
                             usage={"prompt_tokens": 100, "completion_tokens": 20,
                                    "prompt_tokens_details": {"cached_tokens": 30}})]
    with pytest.raises(P.Refused):
        b.complete("s", "u")
    with pytest.raises(P.Refused):
        b.complete("s", "u")
    with pytest.raises(P.TechFail):
        b.complete("s", "u")
    with pytest.raises(RuntimeError, match="truncated"):
        b.complete("s", "u")
    P.USAGE.clear()
    assert b.complete("s", "u") == "[x]"
    u = P.USAGE["b"]
    assert (u["input"], u["cache_read"], u["output"]) == (70, 30, 20)  # prompt_tokens 含缓存命中部分，拆开记


@pytest.mark.parametrize("protocol, sdk", [("anthropic", anthropic), ("openai", openai)])
@pytest.mark.parametrize("make, kind", [
    (lambda s: status_err(s, 401), P.Unavailable),
    (lambda s: status_err(s, 402), P.Unavailable),
    (lambda s: status_err(s, 403), P.Unavailable),
    (lambda s: status_err(s, 404), P.Unavailable),
    (lambda s: status_err(s, 429), P.TechFail),
    (lambda s: status_err(s, 500), P.TechFail),
    (lambda s: status_err(s, 529), P.TechFail),
    (lambda s: status_err(s, 400, {"error": {"message": "input flagged by content filter"}}), P.Refused),
    (lambda s: status_err(s, 451, {"error": {"message": "内容涉及敏感信息"}}), P.Refused),
    (lambda s: status_err(s, 400, {"error": {"message": "max_tokens too large"}}), RuntimeError),
    (lambda s: status_err(s, 200, {"type": "error", "error": {"type": "overloaded_error"}}), P.TechFail),
    (lambda s: timeout_err(s), P.TechFail),
    (lambda s: httpx2.ReadError("connection reset"), P.TechFail),
])
def test_sdk_errors_classified(fake_sdk, protocol, sdk, make, kind):
    kw = {"base_url": "http://127.0.0.1:9/v1"} if protocol == "openai" else {}
    b = P.Backend(conf(protocol=protocol, **kw))
    fake_sdk.script = [make(sdk)]
    with pytest.raises(kind) as ei:
        b.complete("s", "u")
    if kind is RuntimeError:  # 普通错误：不能被当成三类之一（要走重试/拆半）
        assert not isinstance(ei.value, (P.Refused, P.TechFail))
    if kind is P.TechFail:
        assert not isinstance(ei.value, P.Unavailable)


def test_missing_sdk_credentials_is_unavailable(fake_sdk, monkeypatch):
    def no_auth(**params):
        raise TypeError('"Could not resolve authentication method. Expected one of api_key, ..."')
    b = P.Backend(conf())
    b.client().messages.stream = no_auth
    with pytest.raises(P.Unavailable, match="ant auth login"):
        b.complete("s", "u")


def test_missing_key_is_unavailable_and_builds_no_client(fake_sdk, monkeypatch):
    monkeypatch.delenv("KOELRC_T_NONE", raising=False)
    b = P.Backend(conf(api_key_env="KOELRC_T_NONE"))
    assert not b.available()
    with pytest.raises(P.Unavailable, match="KOELRC_T_NONE"):
        b.complete("s", "u")
    assert fake_sdk.made == []


def test_missing_sdk_package(monkeypatch):
    import importlib
    real = importlib.import_module
    monkeypatch.setattr(importlib, "import_module",
                        lambda n, *a: (_ for _ in ()).throw(ImportError(n)) if n == "openai" else real(n, *a))
    with pytest.raises(P.Unavailable, match="pip install openai"):
        P.Backend(conf(protocol="openai")).complete("s", "u")


def test_repeated_500_is_refusal_when_enabled(fake_sdk):
    b = P.Backend(conf(protocol="openai", base_url="http://127.0.0.1:9/v1", refuse_on_repeated_500=True))
    fake_sdk.script = [status_err(openai, 500), status_err(openai, 500)]
    with pytest.raises(P.Refused, match="500"):
        b.complete("s", "u")
    assert [r for r, _ in fake_sdk.made[0].calls] == [0, 0]  # 两次都没让 SDK 自己重试
    fake_sdk.script[:] = [status_err(openai, 500), ochat("[ok]")]
    assert b.complete("s", "u") == "[ok]"
    fake_sdk.script[:] = [status_err(openai, 429), ochat("[ok]")]  # 其他错误交回带重试的 client
    assert b.complete("s", "u") == "[ok]"
    assert fake_sdk.made[0].calls[-1][0] == P.MAX_RETRIES


def test_repeated_500_without_flag_is_techfail(fake_sdk):
    b = P.Backend(conf(protocol="openai", base_url="http://127.0.0.1:9/v1"))
    fake_sdk.script = [status_err(openai, 500)]
    with pytest.raises(P.TechFail) as ei:
        b.complete("s", "u")
    assert not isinstance(ei.value, P.Refused)


def test_client_built_once_under_threads(fake_sdk):
    b = P.Backend(conf())
    fake_sdk.script = [amsg() for _ in range(8)]
    ts = [threading.Thread(target=b.complete, args=("s", "u")) for _ in range(8)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    assert len(fake_sdk.made) == 1 and len(fake_sdk.made[0].calls) == 8


# ---------------------------------------------------------------- 用量与价格
def test_usage_cost_uses_config_price(tmp_path, monkeypatch):
    write_cfg(tmp_path / "c.toml", '[backend.a]\nprotocol = "anthropic"\nmodel = "m"\nbatch = true\nprice = [1.0, 10.0]\n'
                                   '[backend.b]\nprotocol = "openai"\nmodel = "m"\n', monkeypatch)
    u = {"a": {"calls": 1, "input": 1_000_000, "output": 100_000, "cache_read": 0, "cache_write": 0}}
    u["a-batch"] = dict(u["a"])
    u["b"] = dict(u["a"])
    cost = P.usage_cost(u)
    assert cost["a"]["usd"] == 2.0 and cost["a-batch"]["usd"] == 1.0
    assert "usd" not in cost["b"] and cost["b"]["input"] == 1_000_000  # 没配价格只报 token 数


# ---------------------------------------------------------------- Message Batches
class FakeBatches:
    def __init__(self, rows, statuses=("in_progress", "ended")):
        self.rows, self.statuses = rows, list(statuses)
        self.created, self.retrieved = [], []

    def create(self, requests):
        self.created.append(requests)
        return SimpleNamespace(id=f"msgbatch_{len(self.created)}")

    def retrieve(self, bid):
        self.retrieved.append(bid)
        st = self.statuses.pop(0) if len(self.statuses) > 1 else self.statuses[0]
        return SimpleNamespace(id=bid, processing_status=st, request_counts={"processing": 1})

    def results(self, bid):
        return iter(self.rows)


def row(cid, kind="succeeded", msg=None):
    res = SimpleNamespace(type=kind, message=R(msg) if msg is not None else None)
    return SimpleNamespace(custom_id=cid, result=res)


def test_run_batch_submit_resume_hash_and_cleanup(fake_sdk, tmp_path, monkeypatch):
    monkeypatch.setattr(P, "BATCH_POLL_S", 0)
    b = P.Backend(conf(name="main", batch=True))
    fb = FakeBatches([row("t0-c0", msg=amsg("[a]")), row("t0-c1", msg=amsg("", stop="refusal")),
                      row("t0-c2", "errored"), row("t0-c3", "expired"), row("zzz", msg=amsg("[?]"))])
    b.client().messages.batches = fb
    reqs = [{"custom_id": f"t0-c{i}", "params": {"p": i}} for i in range(4)]
    st = tmp_path / "w" / "proof_batch.json"
    out = P.run_batch(reqs, str(st), b)
    assert out["t0-c0"] == "[a]" and out["t0-c1"].startswith(P.REFUSED_MARK)
    assert out["t0-c2"] is None and out["t0-c3"] is None and "zzz" not in out
    assert len(fb.created) == 1 and len(fb.retrieved) == 2 and P.USAGE["main-batch"]["calls"] == 2
    assert not st.exists()  # 批次成功跑完后清理 proof_batch.json

    # 模拟轮询中途中断：create 已把 proof_batch.json 落盘，随后重跑应续接同一批次，跑完再清理
    class InterruptOnce(FakeBatches):
        def __init__(self, rows):
            super().__init__(rows, statuses=("ended",))
            self.fail_next = True

        def retrieve(self, bid):
            if self.fail_next:
                self.fail_next = False
                raise P.TechFail("interrupted")
            return super().retrieve(bid)

    fb2 = InterruptOnce([row(f"t0-c{i}", msg=amsg("[ok]")) for i in range(4)])
    b.client().messages.batches = fb2
    with pytest.raises(P.TechFail, match="interrupted"):
        P.run_batch(reqs, str(st), b)
    assert st.exists() and len(fb2.created) == 1
    saved = json.loads(st.read_text(encoding="utf-8"))
    assert saved["batch_id"] == "msgbatch_1" and saved["backend"] == "main" and saved.get("requests_hash")
    P.run_batch(reqs, str(st), b)
    assert len(fb2.created) == 1 and fb2.retrieved[-1] == "msgbatch_1" and not st.exists()

    # 输入内容变化（即使 custom_id 完全相同，requests_hash 已变）：绝不回放旧批次，必须新提交
    fb2.fail_next = True
    with pytest.raises(P.TechFail):
        P.run_batch(reqs, str(st), b)
    assert st.exists() and len(fb2.created) == 2
    changed_reqs = [{"custom_id": r["custom_id"], "params": {"p": 999}} for r in reqs]
    P.run_batch(changed_reqs, str(st), b)
    assert len(fb2.created) == 3 and not st.exists()

    # 换了后端：重新提交
    fb2.fail_next = True
    with pytest.raises(P.TechFail):
        P.run_batch(reqs, str(st), b)
    b2 = P.Backend(conf(name="other", batch=True))
    b2.client().messages.batches = fb2
    P.run_batch(reqs, str(st), b2)
    assert len(fb2.created) == 5 and not st.exists()


def test_run_batch_only_for_batch_backends(fake_sdk, tmp_path):
    for c in (conf(batch=False), conf(protocol="openai")):
        with pytest.raises(C.ConfigError, match="batch"):
            P.run_batch([], str(tmp_path / "s.json"), P.Backend(c))


def test_run_batch_sdk_error_classified(fake_sdk, tmp_path):
    b = P.Backend(conf(batch=True))

    class Boom(FakeBatches):
        def create(self, requests):
            raise status_err(anthropic, 401)
    b.client().messages.batches = Boom([])
    with pytest.raises(P.Unavailable):
        P.run_batch([{"custom_id": "x", "params": {}}], str(tmp_path / "s.json"), b)


def test_pipeline_uses_batch_when_primary_has_batch_and_force_ignores_stale_batch(fake_sdk, tmp_path, monkeypatch):
    """主后端 batch = true：pipeline 走批处理；批处理出错就取消批次改走同步；--force proofread 时残留的 proof_batch.json 不续接。"""
    from koelrc import pipeline, stage, translate
    monkeypatch.setattr(P, "BATCH_POLL_S", 0)
    write_cfg(tmp_path / "c.toml", '[backend.main]\nprotocol = "anthropic"\nmodel = "m"\napi_key_env = "KOELRC_BKEY"\nbatch = true\n',
              monkeypatch)
    monkeypatch.setenv("KOELRC_BKEY", "k")
    td = tmp_path / "tracks" / "01 x"
    lines = [{"id": f"01 x-{i:04d}", "start": i * 2.0, "end": i * 2.0 + 1, "ja": f"すき{i}", "src": {},
              "flags": [], "drop": None} for i in range(3)]
    stage.write(str(td / "20_asr.whisper-ja-b+asmr.json"), "asr", "h0", {"segments": [{}] * 3})
    stage.write(str(td / "40_lines.json"), "clean", "h1", {"lines": lines})

    created_batches = []
    cancelled = []
    flags = {"fail_retrieve": False, "fail_cancel": False, "sync": False}

    class DynamicBatches:
        def create(self, requests):
            created_batches.append(requests)
            return SimpleNamespace(id=f"msgbatch_{len(created_batches)}")

        def retrieve(self, bid):
            if flags["fail_retrieve"]:
                raise P.TechFail("interrupted")
            return SimpleNamespace(id=bid, processing_status="ended", request_counts={"processing": 0})

        def cancel(self, bid):
            if flags["fail_cancel"]:
                raise P.TechFail("offline")
            cancelled.append(bid)

        def results(self, bid):
            zh = f"批次{bid}喜欢"
            idx = int(bid.split("_")[1]) - 1
            reqs = created_batches[idx]
            return iter([row(r["custom_id"], msg=amsg(
                json.dumps([{"i": i, "ja": f"すき{i}", "zh": zh} for i in range(3)], ensure_ascii=False)))
                for r in reqs])

    orig_init = FakeSDKClient.__init__

    def init_with_batches(self, *a, **kw):
        orig_init(self, *a, **kw)
        self.messages.batches = DynamicBatches()

    def sync_complete(self, *a, **k):
        assert flags["sync"], "no sync call"
        return json.dumps([{"i": i, "ja": f"すき{i}", "zh": "同步喜欢"} for i in range(3)], ensure_ascii=False)

    monkeypatch.setattr(FakeSDKClient, "__init__", init_with_batches)
    monkeypatch.setattr(P.Backend, "complete", sync_complete)
    monkeypatch.setattr(translate, "ensure_loaded", lambda m: (_ for _ in ()).throw(AssertionError("no sakura")))
    state = tmp_path / "proof_batch.json"

    def final_zh():
        fin = json.loads((td / "60_final.json").read_text(encoding="utf-8"))
        return {x["zh_by"] for x in fin["lines"]}, fin["lines"][0]["zh"]

    reps = pipeline.run(str(tmp_path), None, from_cache=True, use_glossary=False)
    assert len(created_batches) == 1 and reps[0]["untranslated"] == 0
    assert not state.exists()
    assert final_zh() == ({"main-batch"}, "批次msgbatch_1喜欢")

    # 批次已提交、轮询出错：取消这个批次、删掉状态文件，改走同步把这一轨做完（不中断整次运行）
    (td / "45_proof.main.json").unlink()
    flags.update(fail_retrieve=True, sync=True)
    reps = pipeline.run(str(tmp_path), None, from_cache=True, use_glossary=False)
    assert len(created_batches) == 2 and cancelled == ["msgbatch_2"] and not state.exists()
    assert reps[0]["untranslated"] == 0 and final_zh() == ({"main"}, "同步喜欢")

    # 取消也失败（比如断网）：状态文件留着。之后 --force proofread 重跑必须新提交，不续接留下的那个批次
    (td / "45_proof.main.json").unlink()
    flags.update(fail_cancel=True)
    pipeline.run(str(tmp_path), None, from_cache=True, use_glossary=False)
    assert len(created_batches) == 3 and cancelled == ["msgbatch_2"]
    assert json.loads(state.read_text(encoding="utf-8"))["batch_id"] == "msgbatch_3"
    flags.update(fail_retrieve=False, fail_cancel=False, sync=False)
    pipeline.run(str(tmp_path), None, from_cache=True, use_glossary=False, force="proofread")
    assert len(created_batches) == 4 and not state.exists()
    assert final_zh() == ({"main-batch"}, "批次msgbatch_4喜欢")

    # 旧版本留下的状态文件（没有 requests_hash）加上新批次提交失败：照样改走同步，不报错
    (td / "45_proof.main.json").unlink()
    state.write_text(json.dumps({"batch_id": "msgbatch_old", "backend": "main", "custom_ids": ["t0-c0"]}), encoding="utf-8")
    monkeypatch.setattr(DynamicBatches, "create", lambda self, requests: (_ for _ in ()).throw(P.TechFail("create failed")))
    flags.update(sync=True)
    reps = pipeline.run(str(tmp_path), None, from_cache=True, use_glossary=False)
    assert reps[0]["untranslated"] == 0 and final_zh() == ({"main"}, "同步喜欢")


# ---------------------------------------------------------------- 真 SDK + 假传输层（不联网）：确认参数名、流式和响应解析与 SDK 对得上
def _sse(events):
    return "".join(f"event: {e['type']}\ndata: {json.dumps(e, ensure_ascii=False)}\n\n" for e in events).encode()


def _with_transport(monkeypatch, sdk, cls_name, handler):
    real = getattr(sdk, cls_name)
    monkeypatch.setattr(sdk, cls_name, lambda **kw: real(**kw, http_client=httpx2.Client(
        transport=httpx2.MockTransport(handler))))


def test_real_anthropic_sdk_streams_and_parses(monkeypatch):
    sent = []

    def handler(req):
        sent.append((req.url.path, req.headers.get("authorization"), json.loads(req.content)))
        msg = {"id": "msg_1", "type": "message", "role": "assistant", "model": "test-model", "content": [],
               "stop_reason": None, "stop_sequence": None, "usage": {"input_tokens": 12, "output_tokens": 1}}
        ev = [{"type": "message_start", "message": msg},
              {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
              {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "[{\"i\": 0}]"}},
              {"type": "content_block_stop", "index": 0},
              {"type": "message_delta", "delta": {"stop_reason": "end_turn", "stop_sequence": None},
               "usage": {"output_tokens": 7}},
              {"type": "message_stop"}]
        return httpx2.Response(200, headers={"content-type": "text/event-stream"}, content=_sse(ev))
    _with_transport(monkeypatch, anthropic, "Anthropic", handler)
    monkeypatch.setenv("KOELRC_T_KEY", "sk-test")
    b = P.Backend(conf(name="real", effort="low", max_tokens=64000, base_url="http://mock.invalid",
                       api_key_env="KOELRC_T_KEY"))
    assert b.complete("SYS", "USER") == '[{"i": 0}]'
    path, key, body = sent[0]
    assert path == "/v1/messages" and key == "Bearer sk-test" and body["stream"] is True  # SDK 2.x 用 Bearer 发 key
    assert body["output_config"] == {"effort": "low"} and body["max_tokens"] == 64000 and body["system"] == "SYS"
    assert P.USAGE["real"]["input"] == 12 and P.USAGE["real"]["output"] == 7


def test_real_anthropic_sdk_refusal_and_status(monkeypatch):
    calls = []

    def handler(req):
        calls.append(1)
        if len(calls) == 1:
            return httpx2.Response(403, json={"type": "error", "error": {"type": "permission_error", "message": "no"}})
        msg = {"id": "m", "type": "message", "role": "assistant", "model": "m", "content": [], "stop_reason": None,
               "stop_sequence": None, "usage": {"input_tokens": 1, "output_tokens": 1}}
        ev = [{"type": "message_start", "message": msg},
              {"type": "message_delta", "delta": {"stop_reason": "refusal", "stop_sequence": None,
                                                  "stop_details": {"type": "refusal", "category": "cyber",
                                                                   "explanation": None}},
               "usage": {"output_tokens": 1}},
              {"type": "message_stop"}]
        return httpx2.Response(200, headers={"content-type": "text/event-stream"}, content=_sse(ev))
    _with_transport(monkeypatch, anthropic, "Anthropic", handler)
    b = P.Backend(conf(base_url="http://mock.invalid", api_key_env="KOELRC_T_KEY"))
    monkeypatch.setenv("KOELRC_T_KEY", "k")
    with pytest.raises(P.Unavailable, match="403"):
        b.complete("s", "u")
    with pytest.raises(P.Refused):
        b.complete("s", "u")


def test_real_openai_sdk_request_and_parse(monkeypatch):
    sent = []

    def handler(req):
        sent.append((req.url.path, req.headers.get("authorization"), json.loads(req.content)))
        return httpx2.Response(200, json={
            "id": "c1", "object": "chat.completion", "created": 0, "model": "m",
            "choices": [{"index": 0, "finish_reason": "stop",
                         "message": {"role": "assistant", "content": "[ok]", "reasoning_content": "想了想"}}],
            "usage": {"prompt_tokens": 9, "completion_tokens": 3, "total_tokens": 12}})
    _with_transport(monkeypatch, openai, "OpenAI", handler)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(P.Unavailable):  # 没写 base_url 就是官方地址：没有 key 不发请求
        P.Backend(conf(name="off", protocol="openai")).complete("SYS", "USER")
    assert sent == []
    # 写了 base_url 又没配 key：不管是不是本机地址，都按免 key 的服务处理，带占位 key 发出去
    assert P.Backend(conf(name="lan", protocol="openai", base_url="http://192.168.1.20:9/v1")).complete("S", "U") == "[ok]"
    assert sent.pop()[1] == "Bearer no-key"
    b = P.Backend(conf(name="loc", protocol="openai", base_url="http://127.0.0.1:9/v1", effort="low",
                       json_schema=True, extra_body={"chat_template_kwargs": {"enable_thinking": False}}))
    assert b.complete("SYS", "USER", targets=[3, 4]) == "[ok]"
    path, auth, body = sent[0]
    assert path == "/v1/chat/completions" and auth == "Bearer no-key"
    assert body["reasoning_effort"] == "low" and body["max_tokens"] == 32000
    assert body["chat_template_kwargs"] == {"enable_thinking": False}  # extra_body 并进了请求体顶层
    assert body["response_format"]["type"] == "json_schema" and "stream" not in body or body.get("stream") is False
    assert P.USAGE["loc"]["input"] == 9 and P.USAGE["loc"]["output"] == 3


def test_real_anthropic_batches(monkeypatch, tmp_path):
    monkeypatch.setattr(P, "BATCH_POLL_S", 0)
    seen = []
    batch = {"id": "msgbatch_1", "type": "message_batch", "created_at": "2026-01-01T00:00:00Z",
             "expires_at": "2026-01-02T00:00:00Z", "processing_status": "ended",
             "request_counts": {"processing": 0, "succeeded": 1, "errored": 0, "canceled": 0, "expired": 0},
             "results_url": "http://mock.invalid/v1/messages/batches/msgbatch_1/results"}
    line = {"custom_id": "t0-c0", "result": {"type": "succeeded", "message": {
        "id": "m", "type": "message", "role": "assistant", "model": "m", "stop_reason": "end_turn",
        "stop_sequence": None, "content": [{"type": "text", "text": "[b]"}],
        "usage": {"input_tokens": 4, "output_tokens": 2}}}}

    def handler(req):
        seen.append((req.method, req.url.path))
        if req.method == "POST":
            seen.append(json.loads(req.content))
            return httpx2.Response(200, json={**batch, "processing_status": "in_progress", "results_url": None})
        if req.url.path.endswith("/results"):
            return httpx2.Response(200, content=(json.dumps(line) + "\n").encode(),
                                   headers={"content-type": "application/binary"})
        return httpx2.Response(200, json=batch)
    _with_transport(monkeypatch, anthropic, "Anthropic", handler)
    b = P.Backend(conf(name="main", batch=True, base_url="http://mock.invalid", effort="low"))
    monkeypatch.setenv("ANTHROPIC_API_KEY", "k")
    reqs = P.batch_requests([{"custom_id": "t0", "lines": [{"id": "a", "start": 0, "end": 1, "asr": "あ", "ja": "あ",
                                                            "kana": ""}], "track": "x", "ctx": "", "gl": {}}], b)
    out = P.run_batch(reqs, str(tmp_path / "s.json"), b)
    assert out == {"t0-c0": "[b]"} and P.USAGE["main-batch"]["output"] == 2
    assert seen[0] == ("POST", "/v1/messages/batches")
    assert seen[1]["requests"][0]["params"]["output_config"] == {"effort": "low"}
