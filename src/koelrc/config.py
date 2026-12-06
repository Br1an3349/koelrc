"""koelrc 的配置文件（TOML）：校对后端（云端/本地大模型怎么连、按什么顺序兜底），
以及可选的目录位置 [paths]、本地识别参数 [asr]、离线兜底 [sakura]。

查找顺序（找到第一个就用，不合并）：
1. 环境变量 KOELRC_CONFIG 指向的文件（指了但文件不存在算配置错误）
2. 当前目录下的 koelrc.toml
3. 用户配置目录下的 config.toml（`user_path()`；Windows 上是 %LOCALAPPDATA%\\koelrc\\config.toml，
   Linux 上默认 ~/.config/koelrc/config.toml，macOS 上默认 ~/Library/Application Support/koelrc/config.toml）
都没有就是「未配置」：没有任何校对后端，`koelrc run` 会在开始识别前报错并说明怎么配。

完整示例（`<模型 ID>` 是占位写法，必须改成你实际用的模型 ID）：

```toml
[proofread]
# 按顺序尝试：第一个是主后端，其余是兜底（主后端拒答/出错/没 key 时自动换下一个）。
# 如需备用后端，取消下方 [backend.backup] 段的注释，并把这里改成 ["main", "backup"]。
chain = ["main"]
# 可选：领域提示文件（纯文本/Markdown，支持 ~；相对路径按本配置文件所在目录算）。
# 内容原样追加到校对模型的系统提示词末尾，写「这类作品里识别器常把 A 听成 B」之类的提示。
# 改了文件内容，已校对的轨下次运行会重新校对（会重新花钱）。配了但文件不存在算配置错误。
# 写法见 examples/hints.example.md。
# hints_file = "~/koelrc/hints.md"
# output = "full"         # "full"：每行都输出校对后的日文和译文；"changed"：只有改了日文的行才输出日文，省输出 token。
#                         #       这一项会改变发给模型的内容，改了之后已校对的轨会重新校对（会重新花钱）
# prompt_cache = true     # Anthropic 协议的请求给稳定不变的前缀（系统提示词、作品背景和词表）打缓存标记，同一部作品的
#                         #       后续请求按缓存价计费。发给模型的文字不变，开关它不会让已校对的轨重新校对。
#                         #       个别第三方的兼容接口不认这个标记而报错时，改成 false。OpenAI 兼容服务的缓存是服务端自动做的，这一项对它们不起作用

[backend.main]
protocol = "anthropic"            # "anthropic"（Anthropic Messages API）或 "openai"（任何 OpenAI 兼容服务）
model = "<模型 ID>"                # 必填，例如 "claude-haiku-4-5-20251001"
base_url = ""                     # 可选；留空用 SDK 默认地址。openai 协议接本地服务或中转时必填
api_key_env = "ANTHROPIC_API_KEY" # 从哪个环境变量读 key
api_key_file = ""                 # 可选：key 文件路径（支持 ~）；环境变量优先
max_tokens = 32000                # 单次回答的输出上限
effort = "low"                    # 可选。anthropic → output_config.effort；openai → reasoning_effort
batch = false                     # 仅 anthropic：走 Message Batches（半价、异步，可能要等几小时）
# price = [<输入价>, <输出价>]    # 可选：每百万 token 的输入/输出美元价，只用来估算花费。不写就只报 token 数。
#                                 #       填你所用模型的实际单价（数字）；写成 0 会把花费算成 0 美元。
#                                 #       可以再写两个数 [输入, 输出, 缓存读, 缓存写]；只写两个时缓存读写按输入价算（偏保守）

# 可选备用后端：需要时取消下面整段注释，并把上方 chain 改为 ["main", "backup"]。
# [backend.backup]
# protocol = "openai"
# model = "deepseek-chat"               # 例：云端模型如 "deepseek-chat"，或本机加载的模型名
# base_url = "http://127.0.0.1:8080/v1" # 例：本机的 OpenAI 兼容服务（本机免 key 时 api_key_env 和 api_key_file 都不写）
# json_schema = false                   # 仅 openai：用 response_format 约束输出格式、把行号钉死（llama.cpp 等支持）
# extra_body = {}                       # 仅 openai：原样并进请求体，例如 { chat_template_kwargs = { enable_thinking = false } }
# refuse_on_repeated_500 = false        # 连续两次 HTTP 500 当作内容拒答（个别服务商拒答时就是这样表现的）

[paths]
# 可选。三个目录各自的取值顺序：环境变量（KOELRC_DATA_DIR / KOELRC_MODELS_DIR / KOELRC_GLOSSARY_DIR）→ 这里 → 默认值。
# 默认值都在用户数据目录下（Windows 上是 %LOCALAPPDATA%\\koelrc\\，Linux 上默认 ~/.local/share/koelrc/，
# macOS 上默认 ~/Library/Application Support/koelrc/；运行 koelrc doctor 会打印实际位置）。
# 支持 ~；相对路径按本配置文件所在目录算。
# data_dir = "~/koelrc/works"         # 工作目录：每部作品一个子目录（识别结果、缓存、导出的字幕）。默认 <用户数据目录>/works
# models_dir = "~/koelrc/models"      # 识别模型目录，下面放 whisper-ja-1.5B-ct2/、asmr-vad-onnx/。默认 <用户数据目录>/models
# glossary_dir = "~/koelrc/glossary"  # 用户词表目录：global.tsv、series/<系列名>.tsv、banned_words.txt。默认 <用户数据目录>/glossary

[asr]
# 可选：本地识别参数。不写就用默认值（16 GB 显存的 NVIDIA 显卡跑默认配置；koelrc doctor 会按显存给建议）。
# engine = "whisper-ja-b"  # 识别模型："whisper-ja-b"（默认，批量解码）、"whisper-ja"（逐块解码）或 "medium"（faster-whisper 通用 medium）
# device = "cuda"          # "cuda"（NVIDIA 显卡）或 "cpu"（不需要显卡，但非常慢）
# compute_type = "float16" # 原样交给 faster-whisper / CTranslate2，例如 "float16"、"int8_float16"、"int8"、"float32"
# batch_size = 16          # 批量解码一次送几块（只对默认的 --engine whisper-ja-b 生效）；调小省显存

[sakura]
# 可选：离线兜底（本地 Sakura 翻译，经 LM Studio）。默认关闭，设为 enabled = true 才会在云端全败时自动调 LM Studio。
# enabled = false                      # 设为 true 才启用离线兜底自动启动 LM Studio 并加载模型
# base_url = "http://127.0.0.1:12306"  # LM Studio 服务地址（koelrc 需要时会用 lms 在这个端口启动服务）
# model = "sakura-14b-qwen2.5-v1.0"    # LM Studio 里的模型名
# lms = ""                             # LM Studio 命令行工具 lms 的路径；留空自动找（PATH 里的 lms，或 ~/.lmstudio/bin/lms）
```

anthropic 协议既不写 api_key_env 也不写 api_key_file 时，交给 anthropic SDK 自己找凭据
（ANTHROPIC_API_KEY 环境变量或 `ant auth login` 的登录信息）。
"""
from __future__ import annotations

import os
import re
import threading
import tomllib
from dataclasses import dataclass, field

PROTOCOLS = ("anthropic", "openai")
OUTPUTS = ("full", "changed")  # [proofread] output 的取值，第一个是默认
ENGINES = ("whisper-ja-b", "whisper-ja", "medium")
LOCAL_NAME = "koelrc.toml"
ENV = "KOELRC_CONFIG"
RESERVED = ("none",)  # `--proofread none` 表示不走云端校对，不能拿来当后端名


class ConfigError(Exception):
    """配置文件缺失或写错。消息是给人看的中文：哪一项、怎么改。"""


@dataclass(frozen=True)
class BackendConf:
    name: str
    protocol: str
    model: str
    base_url: str = ""
    api_key_env: str = ""
    api_key_file: str = ""
    max_tokens: int = 32000
    effort: str = ""
    batch: bool = False
    json_schema: bool = False
    extra_body: dict = field(default_factory=dict)
    refuse_on_repeated_500: bool = False
    price: tuple[float, ...] | None = None  # (输入, 输出) 或 (输入, 输出, 缓存读, 缓存写)，美元/百万 token


DEVICES = ("cuda", "cpu")


@dataclass(frozen=True)
class AsrConf:
    """[asr]。默认值就是实测过的配置；取默认值时识别缓存的 inputs_hash 和加配置之前完全一样。"""
    device: str = "cuda"
    compute_type: str = "float16"
    batch_size: int = 16
    engine: str = "whisper-ja-b"


Asr = AsrConf


@dataclass(frozen=True)
class SakuraConf:
    """[sakura]：离线兜底（LM Studio + Sakura）。enabled 默认关；lms 为空 = 自动找。"""
    base_url: str = "http://127.0.0.1:12306"
    model: str = "sakura-14b-qwen2.5-v1.0"
    lms: str = ""
    enabled: bool = False


Sakura = SakuraConf


@dataclass(frozen=True)
class Config:
    path: str | None  # None = 没找到配置文件
    chain: tuple[str, ...] = ()
    backends: dict[str, BackendConf] = field(default_factory=dict)
    hints_file: str = ""  # 已展开成绝对路径；"" = 没配
    output: str = "full"  # 校对输出格式（OUTPUTS）
    prompt_cache: bool = True  # Anthropic 协议请求给稳定前缀打缓存标记（文字不变，只影响计费）
    paths: dict[str, str] = field(default_factory=dict)  # [paths] 里写了的项，已展开成绝对路径
    asr: AsrConf = AsrConf()
    sakura: SakuraConf = SakuraConf()


# 目录：配置项名 → (环境变量, 默认值在用户数据目录下的子目录名)
PATHS = {"data_dir": ("KOELRC_DATA_DIR", "works"),
         "models_dir": ("KOELRC_MODELS_DIR", "models"),
         "glossary_dir": ("KOELRC_GLOSSARY_DIR", "glossary")}


def user_path() -> str:
    """用户级配置文件的位置（不管存不存在）。"""
    import platformdirs
    return os.path.join(platformdirs.user_config_dir("koelrc", appauthor=False), "config.toml")


def user_data_root() -> str:
    """三个目录默认值的上级目录（Windows 上是 %LOCALAPPDATA%\\koelrc）。"""
    import platformdirs
    return platformdirs.user_data_dir("koelrc", appauthor=False)


_cur_lock = threading.Lock()
_cur: dict = {"key": object(), "cfg": None}


def stamp(path: str | None) -> tuple:
    """缓存用的配置文件指纹：路径 + 文件内容。不用修改时间：同一个时钟刻度里连写两次，修改时间不会变，
    缓存就会一直拿着旧配置（Windows 上的时钟刻度可以有十几毫秒）。配置文件很小，每次读一遍不费事。"""
    if not path:
        return (None, None)
    try:
        with open(path, "rb") as f:
            return (path, f.read())
    except OSError:
        return (path, None)  # 读不了：交给 load 报出带说明的错误


def current() -> Config:
    """按查找顺序读当前配置；按「路径 + 文件内容」缓存。没有配置文件时返回空配置（全部默认值）。"""
    path = find()
    key = stamp(path)
    with _cur_lock:
        if _cur["key"] != key:
            _cur.update(key=key, cfg=load(path) if path else Config(None))
        return _cur["cfg"]


def resolve_path(name: str) -> tuple[str, str]:
    """目录 name（PATHS 的键）→ (绝对路径, 来源说明)。环境变量 → 配置 [paths] → 用户数据目录下的默认值。
    环境变量给了就不读配置文件（识别子进程靠这一点拿到和主进程完全一样的路径）。"""
    env, sub = PATHS[name]
    v = os.environ.get(env, "").strip()
    if v:
        return os.path.abspath(os.path.expanduser(v)), f"环境变量 {env}"
    cfg = current()
    if name in cfg.paths:
        return cfg.paths[name], f"配置文件 [paths] {name}"
    return os.path.join(user_data_root(), sub), "默认"


def path(name: str) -> str:
    return resolve_path(name)[0]


def path_env() -> dict[str, str]:
    """三个目录解析后的绝对路径，写成环境变量的形式（传给子进程用）。"""
    return {env: path(k) for k, (env, _) in PATHS.items()}


def _abs_from(p: str, cfg_path: str) -> str:
    """配置里的路径：支持 ~；相对路径按配置文件所在目录算。"""
    p = os.path.expanduser(p)
    if not os.path.isabs(p) and os.path.isfile(cfg_path):
        p = os.path.join(os.path.dirname(os.path.abspath(cfg_path)), p)
    return os.path.abspath(p)


def find() -> str | None:
    """按查找顺序返回配置文件路径；都没有返回 None。KOELRC_CONFIG 指向不存在的文件时抛 ConfigError。"""
    p = os.environ.get(ENV, "").strip()
    if p:
        p = os.path.expanduser(p)
        if not os.path.isfile(p):
            raise ConfigError(f"环境变量 {ENV} 指向的配置文件不存在：{p}\n"
                              f"改成正确的路径，或者删掉这个环境变量（之后会按 ./{LOCAL_NAME}、{user_path()} 的顺序找）。")
        return p
    for p in (os.path.abspath(LOCAL_NAME), user_path()):
        if os.path.isfile(p):
            return p
    return None


def load(path: str | None = None) -> Config:
    """读配置；path=None 时按查找顺序找，找不到返回空配置（没有后端）。"""
    path = path or find()
    if path is None:
        return Config(None)
    try:
        with open(path, "rb") as f:
            data = tomllib.load(f)
    except tomllib.TOMLDecodeError as e:
        raise ConfigError(f"配置文件 {path} 不是合法的 TOML：{e}\n检查引号、括号和等号是否成对。") from e
    except OSError as e:
        raise ConfigError(f"读不了配置文件 {path}：{e}") from e
    return parse(data, path)


_TYPES = {"protocol": str, "model": str, "base_url": str, "api_key_env": str, "api_key_file": str,
          "max_tokens": int, "effort": str, "batch": bool, "json_schema": bool, "extra_body": dict,
          "refuse_on_repeated_500": bool, "price": list}
_TNAME = {str: "字符串（加引号）", int: "整数", bool: "true 或 false", dict: "表（{ ... }）", list: "列表（[ ... ]）"}


def parse(data: dict, path: str = "<配置>") -> Config:
    """TOML 解析结果 → Config，顺带检查。其他顶层段（以后的配置项）不管。"""
    def bad(where: str, msg: str) -> ConfigError:
        return ConfigError(f"配置文件 {path} 里 {where} {msg}")

    raw = data.get("backend", {})
    if not isinstance(raw, dict):
        raise bad("backend", "应该写成 [backend.名字] 这样的段。")
    backends: dict[str, BackendConf] = {}
    for name, b in raw.items():
        where = f"[backend.{name}]"
        if name in RESERVED:
            raise bad(where, f"的名字 {name!r} 是保留字（--proofread none 表示不走云端校对），换个名字。")
        if not isinstance(b, dict):
            raise bad(where, "应该是一个段，下面写 protocol、model 等。")
        for k, v in b.items():
            if k not in _TYPES:
                raise bad(where, f"有不认识的项 {k!r}。能写的项：{', '.join(_TYPES)}。")
            t = _TYPES[k]
            if not isinstance(v, t) or (t is int and isinstance(v, bool)):
                raise bad(where, f"的 {k} 应该是{_TNAME[t]}，现在是 {v!r}。")
        proto = b.get("protocol")
        if proto not in PROTOCOLS:
            raise bad(where, f"的 protocol = {proto!r} 不对：只能是 \"anthropic\" 或 \"openai\""
                             "（OpenAI 兼容的服务，包括本地模型服务，都写 \"openai\"）。")
        model = (b.get("model") or "").strip()
        if not model:
            raise bad(where, "缺 model：填服务商给的模型 ID，例如 model = \"claude-haiku-4-5-20251001\"。")
        if re.fullmatch(r"<.*>", model):
            raise bad(where, f"的 model = {model!r} 仍是示例里的占位写法，请改成实际使用的模型 ID"
                             "（例如 \"claude-haiku-4-5-20251001\" 或 \"deepseek-chat\"）。")
        if "max_tokens" in b and b["max_tokens"] <= 0:
            raise bad(where, f"的 max_tokens 必须是正整数，现在是 {b['max_tokens']}。")
        if b.get("batch") and proto != "anthropic":
            raise bad(where, "的 batch = true 只支持 protocol = \"anthropic\"（Message Batches），去掉这一项。")
        if b.get("json_schema") and proto != "openai":
            raise bad(where, "的 json_schema = true 只支持 protocol = \"openai\"，去掉这一项。")
        if b.get("extra_body") and proto != "openai":
            raise bad(where, "的 extra_body 只支持 protocol = \"openai\"，去掉这一项。")
        price = b.get("price")
        if price is not None:
            if len(price) not in (2, 4) or not all(isinstance(x, (int, float)) and not isinstance(x, bool) and x >= 0
                                                   for x in price):
                raise bad(where, f"的 price 应该是两个非负数 [输入价, 输出价]，或四个 [输入价, 输出价, 缓存读价, 缓存写价]"
                                 f"（美元/百万 token），现在是 {price!r}。")
            price = tuple(float(x) for x in price)
        kw = {k: v for k, v in b.items() if k != "price"}
        kw["model"] = kw["model"].strip()
        backends[name] = BackendConf(name=name, price=price, **kw)

    pr = data.get("proofread", {})
    if not isinstance(pr, dict):
        raise bad("proofread", "应该写成 [proofread] 段。")
    for k in pr:
        if k not in ("chain", "hints_file", "output", "prompt_cache"):
            raise bad("[proofread]", f"有不认识的项 {k!r}（能写的项：chain、hints_file、output、prompt_cache）。")
    output = pr.get("output", "full")
    if output not in OUTPUTS:
        raise bad("[proofread]", f"的 output = {output!r} 不对：只能是 \"full\"（每行都输出日文）或 \"changed\"（只输出改过的日文）。")
    if not isinstance(pr.get("prompt_cache", True), bool):
        raise bad("[proofread]", f"的 prompt_cache 应该是{_TNAME[bool]}，现在是 {pr['prompt_cache']!r}。")
    hints = pr.get("hints_file", "")
    if not isinstance(hints, str):
        raise bad("[proofread]", f"的 hints_file 应该是{_TNAME[str]}（文件路径），现在是 {hints!r}。")
    hints = hints.strip()
    if hints:
        hints = _abs_from(hints, path)
        if not os.path.isfile(hints):
            raise bad("[proofread]", f"的 hints_file 指向的文件不存在：{hints}\n"
                                     "改成正确的路径，或者删掉这一行（不用领域提示）。")
    chain = pr.get("chain")
    if chain is None:
        chain = list(backends)
    if not isinstance(chain, list) or not all(isinstance(x, str) for x in chain):
        raise bad("[proofread]", f"的 chain 应该是后端名字的列表，例如 [\"main\", \"backup\"]，现在是 {chain!r}。")
    for n in chain:
        if n not in backends:
            have = "、".join(backends) or "（一个也没有）"
            raise bad("[proofread]", f"的 chain 里写了 {n!r}，但没有对应的 [backend.{n}] 段。已定义的后端：{have}。")
    if len(set(chain)) != len(chain):
        raise bad("[proofread]", f"的 chain 里有重复的名字：{chain!r}。")
    if backends and not chain:
        raise bad("[proofread]", "的 chain 是空的：至少写一个后端名字。")
    return Config(path, tuple(chain), backends, hints, output, pr.get("prompt_cache", True),
                  paths=_parse_paths(data, path, bad),
                  asr=_parse_asr(data, bad), sakura=_parse_sakura(data, bad))


def _section(data: dict, name: str, types: dict, bad) -> dict:
    sec = data.get(name, {})
    if not isinstance(sec, dict):
        raise bad(name, f"应该写成 [{name}] 段。")
    for k, v in sec.items():
        if k not in types:
            raise bad(f"[{name}]", f"有不认识的项 {k!r}（能写的项：{'、'.join(types)}）。")
        t = types[k]
        if not isinstance(v, t) or (t is int and isinstance(v, bool)):
            raise bad(f"[{name}]", f"的 {k} 应该是{_TNAME[t]}，现在是 {v!r}。")
    return sec


def _parse_paths(data: dict, path: str, bad) -> dict[str, str]:
    sec = _section(data, "paths", {k: str for k in PATHS}, bad)
    return {k: _abs_from(v.strip(), path) for k, v in sec.items() if v.strip()}


def _parse_asr(data: dict, bad) -> AsrConf:
    sec = _section(data, "asr", {"device": str, "compute_type": str, "batch_size": int, "engine": str}, bad)
    if "device" in sec and sec["device"] not in DEVICES:
        raise bad("[asr]", f"的 device = {sec['device']!r} 不对：只能是 \"cuda\"（NVIDIA 显卡）或 \"cpu\"。")
    if "engine" in sec and sec["engine"].strip() not in ENGINES:
        opts = "、".join(f'"{x}"' for x in ENGINES)
        raise bad("[asr]", f"的 engine = {sec['engine']!r} 不对：只能是 {opts}。")
    if "compute_type" in sec and not sec["compute_type"].strip():
        raise bad("[asr]", "的 compute_type 是空的：删掉这一行用默认值 \"float16\"，或写一个 CTranslate2 支持的类型。")
    if "batch_size" in sec and sec["batch_size"] < 1:
        raise bad("[asr]", f"的 batch_size 必须是正整数，现在是 {sec['batch_size']}。")
    return AsrConf(**{k: v.strip() if isinstance(v, str) else v for k, v in sec.items()})


def _parse_sakura(data: dict, bad) -> SakuraConf:
    sec = _section(data, "sakura", {"enabled": bool, "base_url": str, "model": str, "lms": str}, bad)
    kw: dict = {}
    for k, v in sec.items():
        if isinstance(v, bool):
            kw[k] = v
        elif v.strip():
            kw[k] = v.strip()
    if "lms" in kw:
        kw["lms"] = os.path.expanduser(kw["lms"])
    if "base_url" in kw:
        kw["base_url"] = kw["base_url"].rstrip("/")
    return SakuraConf(**kw)
