"""所有测试共用：不读开发机上真实的用户目录和用户配置。

三个目录（工作、模型、词表）用环境变量指到每个测试自己的临时目录；用户级配置文件指到不存在的路径。
各测试文件里需要配置的，照旧自己用 KOELRC_CONFIG 或当前目录的 koelrc.toml 给。"""
import pytest

from koelrc import config as C


@pytest.fixture
def inproc_worker(monkeypatch):
    """识别子进程换成在本进程里直接跑 `koelrc asr-worker`：清单、进度行、结果和报错文件都走真代码，
    只有加载模型被替身（transcribe 由各测试自己替身）。返回 seen：最近一次的命令行和 Popen 参数，calls：起了几次。"""
    import contextlib
    import io
    import traceback
    from koelrc import asr, cli
    seen = {"calls": 0}

    class FakePopen:
        def __init__(self, cmd, **kw):
            seen.update(kw, cmd=cmd)
            seen["calls"] += 1
            buf = io.StringIO()
            with contextlib.redirect_stderr(buf):
                try:
                    self.returncode = cli.main(cmd[cmd.index("asr-worker"):])
                except Exception:  # noqa: BLE001  真子进程里未捕获的异常：打 traceback、退出码非零
                    traceback.print_exc()
                    self.returncode = 1
            self.stdout = io.StringIO(buf.getvalue())

        def wait(self):
            return self.returncode
    monkeypatch.setattr(asr.subprocess, "Popen", FakePopen)
    monkeypatch.setattr(asr, "load_model", lambda engine, s: seen.setdefault("loads", []).append(engine) or "MODEL")
    return seen


@pytest.fixture(autouse=True)
def _isolated_home(tmp_path_factory, monkeypatch):
    home = tmp_path_factory.mktemp("koelrc_home")
    for k, (env, sub) in C.PATHS.items():
        monkeypatch.setenv(env, str(home / sub))
    monkeypatch.delenv(C.ENV, raising=False)
    monkeypatch.setattr(C, "user_path", lambda: str(home / "userconf" / "config.toml"))
    monkeypatch.setattr(C, "user_data_root", lambda: str(home / "userdata"))
