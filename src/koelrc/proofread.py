"""校对 + 翻译阶段（docs/ARCHITECTURE.md）：
ASR 只负责听写，大模型结合上下文校对日文并顺带翻译。

输入每行：ASR 原文（未经 R10/R11 改写的 `ja_raw`）、规则修正后的 `ja`、平假名读音 `kana`、时间戳。
加上作品背景（<work>/context.md）、术语表（作品/系列/用户层全给，外部字典只给文中出现的）、可选台本。
输出每行：校对后的日文 `ja`、中文 `zh`。逐行对齐、不得合并或丢行：行号集合对不上就重试/拆半/换后端。

后端从配置文件读（见 config.py）：protocol = "anthropic" 走官方 anthropic SDK，"openai" 走官方 openai SDK
（任何 OpenAI 兼容服务）。重试退避和超时交给 SDK；云端全部失败的行由本地 Sakura 兜底（pipeline）。
"""
from __future__ import annotations

import importlib
import importlib.util
import json
import os
import re
import sys
import threading
import time

from . import config as C
from . import glossary as G
from .config import ConfigError

VERSION = "proof-v2"  # v2：不改字形/标点

# 一段最多多少行要输出；前后各带几行只读上下文（上一段的结尾、下一段的开头）
CHUNK_LINES, CTX_BEFORE, CTX_AFTER = 60, 8, 4
_KANA = re.compile(r"[぀-ヿ]")
_HAN = re.compile(r"[一-鿿]")
JA_HAN_MAX = 6  # 无假名的 ja 里汉字达到这个数就判为「不是日文」（专名一般不超过 5 个汉字）
_REFUSAL = re.compile(r"(I can(?:'|no)t|I'm (?:sorry|unable)|I am unable|抱歉|无法(?:协助|提供|完成|处理|校对|翻译)|"
                      r"不能(?:协助|提供|校对|翻译|处理|继续)|申し訳)",
                      re.I)


def _log(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)


# ---------------------------------------------------------------- kana
_kks = None
_kks_lock = threading.Lock()


def kana(text: str) -> str:
    """平假名读音（pykakasi，本地，无需模型）。片假名也转成平假名，标点原样保留。"""
    global _kks
    if _kks is None:
        with _kks_lock:
            if _kks is None:
                try:
                    import pykakasi
                except ImportError as e:
                    raise RuntimeError("读音功能需要 pykakasi（可选依赖）：在仓库根目录运行 pip install -e \".[kana]\"") from e
                _kks = pykakasi.kakasi()
    return "".join(x["hira"] for x in _kks.convert(text or ""))


def kana_lines(lines: list[dict], with_kana: bool = False) -> list[dict]:
    """41_kana.json 的正文：每行 ASR 原文 + 修正后文本（+ 读音）。

    with_kana=False（默认）：`kana` 留空，不 import pykakasi。对照实验里带不带读音校对效果没有可测差别，
    所以读音默认关闭、pykakasi 是可选依赖。with_kana=True：按 ASR 原文生成读音（模型看的是「听到了什么」）。"""
    out = []
    for l in lines:
        raw = l.get("ja_raw", l["ja"])
        out.append({"id": l["id"], "start": l["start"], "end": l["end"], "asr": raw, "ja": l["ja"],
                    "kana": kana(raw) if with_kana else ""})
    return out


# ---------------------------------------------------------------- usage
# 实际 token 用量（每次响应的 usage 累加，按后端名；批处理记在「后端名-batch」下）。进程级，跑完由调用方读走。
USAGE: dict[str, dict[str, int]] = {}
_ulock = threading.Lock()
BATCH_SUFFIX = "-batch"


def add_usage(name: str, u: dict | None) -> None:
    if not u:
        return
    with _ulock:
        d = USAGE.setdefault(name, {"calls": 0, "input": 0, "output": 0, "cache_read": 0, "cache_write": 0})
        d["calls"] += 1
        d["input"] += int(u.get("input_tokens") or 0)
        d["output"] += int(u.get("output_tokens") or 0)
        d["cache_read"] += int(u.get("cache_read_input_tokens") or 0)
        d["cache_write"] += int(u.get("cache_creation_input_tokens") or 0)


def usage_cost(usage: dict[str, dict[str, int]] | None = None) -> dict:
    """按配置里的 price 估算美元（批处理按半价）。price 只写了输入、输出两个价时，缓存读写都按输入价算（偏保守）；
    写了四个时按各自的价算。没配 price 的只报 token 数。"""
    try:
        prices = {n: b.conf.price for n, b in _registry()[1].items() if b.conf.price}
    except ConfigError:
        prices = {}
    out = {}
    for k, d in (usage or USAGE).items():
        base = k[:-len(BATCH_SUFFIX)] if k.endswith(BATCH_SUFFIX) and k not in prices else k
        p = prices.get(base)
        if p is None:
            out[k] = dict(d)
            continue
        if len(p) == 2:
            p = (p[0], p[1], p[0], p[0])
        if base != k:
            p = tuple(x / 2 for x in p)
        usd = d["input"] * p[0] + d["output"] * p[1] + d["cache_read"] * p[2] + d["cache_write"] * p[3]
        out[k] = {**d, "usd": round(usd / 1e6, 4)}
    return out


# ---------------------------------------------------------------- backends
class Refused(Exception):
    """后端内容审核拒答（stop_reason=refusal、拒答文字、内容审核）：不在原后端重试，自动切换下一个兜底后端。"""


class TechFail(Exception):
    """技术失败（空输出、超时、网络、5xx 重试用尽）：这一段换下一个后端。"""


class Unavailable(TechFail):
    """后端整体不可用（没 key、未登录、401/402/403/404）：本轨后续段落也不再试它。"""


REFUSED_MARK = "\x00REFUSED "  # run_batch 里被拒的条目用它标记：跳过同步主后端，直接进兜底链

MAX_RETRIES = 4          # SDK 默认 2 次、退避 0.5–8 s；校对一段要几分钟，多给两次（429 会照 retry-after 等）
OPENAI_TIMEOUT = 1800.0  # openai 协议不流式：读超时要盖住整段生成（本地慢模型可能十几分钟）
_MODERATION = re.compile(r"sensitive|moderation|content.?filter|policy|敏感|违规", re.I)


def is_loopback(url: str) -> bool:
    """base_url 是否指向本机回环地址（127.0.0.1 / localhost / ::1）。只给 doctor 用：决定免 key、
    或把默认环境变量里的 key 发过去这两种情况要不要提醒。运行时不按它拦。"""
    if not (url or "").strip():
        return False
    from urllib.parse import urlsplit
    try:
        host = (urlsplit(url.strip()).hostname or "").lower()
    except ValueError:
        return False
    return host in ("127.0.0.1", "localhost", "::1")


def _sdk(protocol: str):
    """按协议 import 官方 SDK（放在函数里：没装也不影响其他功能）。"""
    try:
        return importlib.import_module(protocol)
    except ImportError as e:
        raise Unavailable(f"缺少 Python 包 {protocol}：在 koelrc 所在的环境里运行 pip install {protocol}") from e


class Backend:
    """一个配置好的校对后端（config.BackendConf 的运行时包装）。SDK client 懒加载、每个后端只建一个、线程安全。"""

    def __init__(self, conf: C.BackendConf):
        self.conf = conf
        self.name, self.model, self.effort = conf.name, conf.model, conf.effort or None
        self._client = self._once = None
        self._lock = threading.Lock()

    def key(self) -> str | None:
        """环境变量优先，其次 key 文件。两项都没配返回 None（本地服务，或交给 SDK 自己找凭据）；配了却读不到抛 Unavailable。"""
        c = self.conf
        v = os.environ.get(c.api_key_env, "").strip() if c.api_key_env else ""
        if v:
            return v
        if c.api_key_file:
            p = os.path.expanduser(c.api_key_file)
            if os.path.isfile(p):
                with open(p, encoding="utf-8") as f:
                    v = f.read().strip()
                if v:
                    return v
        if c.api_key_env or c.api_key_file:
            where = "、".join(x for x in (c.api_key_env and f"环境变量 {c.api_key_env}",
                                          c.api_key_file and f"文件 {c.api_key_file}") if x)
            raise Unavailable(f"{self.name}: 没有 API key（{where} 都是空的）")
        if c.protocol == "openai":
            return os.environ.get("OPENAI_API_KEY", "").strip() or None
        return None

    def available(self) -> bool:
        try:
            self.key()
            return True
        except Unavailable:
            return False

    @property
    def batchable(self) -> bool:
        return self.conf.protocol == "anthropic" and self.conf.batch

    def client(self):
        if self._client is None:
            with self._lock:
                if self._client is None:
                    cl = self._make()
                    self._once = cl.with_options(max_retries=0) if self.conf.refuse_on_repeated_500 else None
                    self._client = cl
        return self._client

    def _make(self):
        c, key = self.conf, self.key()
        sdk = _sdk(c.protocol)
        kw: dict = {"max_retries": MAX_RETRIES}
        if c.base_url:
            kw["base_url"] = c.base_url
        try:
            if c.protocol == "anthropic":
                return sdk.Anthropic(**kw, **({"api_key": key} if key else {}))
            if key:
                kw["api_key"] = key
            elif c.base_url:
                # 写了 base_url 又没配 key：按免 key 的服务处理（本机或局域网里的模型服务）。openai SDK 不接受空 key，
                # 给个占位，不校验 key 的服务会忽略它。没写 base_url 就是官方地址，必须有 key，交给 SDK 报错
                kw["api_key"] = "no-key"
            return sdk.OpenAI(timeout=OPENAI_TIMEOUT, **kw)
        except Exception as e:  # noqa: BLE001  凭据/参数有问题：这个后端整体不可用
            raise Unavailable(f"{self.name}: 创建 {c.protocol} 客户端失败：{e}"[:300]) from e

    def params(self, system: str, user: str, targets: list[int] | None = None, output: str = "full",
               cache_prefix: str | None = None) -> dict:
        """请求参数（anthropic 的也用作 Message Batches 的 params）。targets：本段要输出的行号，json_schema 用；
        output：输出格式（见 system_prompt），json_schema 跟着变。
        cache_prefix：user 开头那段各段共用的文字（作品背景、词表），给了就打 Anthropic 的缓存标记：
        系统提示词一个断点、这段文字末尾一个断点（模型看到的文字不变，只是 user 拆成两块）。None = 不打标记。
        OpenAI 兼容服务的前缀缓存是服务端自动做的，不需要标记，所以 openai 协议忽略它。"""
        c = self.conf
        if c.protocol == "anthropic":
            content: str | list = user
            if cache_prefix is not None:
                mark = {"type": "ephemeral"}
                system = [{"type": "text", "text": system, "cache_control": mark}]
                if cache_prefix and user.startswith(cache_prefix) and len(user) > len(cache_prefix):
                    content = [{"type": "text", "text": cache_prefix, "cache_control": mark},
                               {"type": "text", "text": user[len(cache_prefix):]}]
            p = {"model": c.model, "max_tokens": c.max_tokens, "system": system,
                 "messages": [{"role": "user", "content": content}]}
            if c.effort:
                p["output_config"] = {"effort": c.effort}
            return p
        p = {"model": c.model, "max_tokens": c.max_tokens,
             "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}
        if c.effort:
            p["reasoning_effort"] = c.effort
        if c.json_schema and targets:
            p["response_format"] = {"type": "json_schema",
                                    "json_schema": {"name": "lines", "schema": line_schema(targets, output)}}
        if c.extra_body:
            p["extra_body"] = dict(c.extra_body)
        return p

    def complete(self, system: str, user: str, *, targets: list[int] | None = None, output: str = "full",
                 cache_prefix: str | None = None) -> str:
        """一次同步校对请求 → 正文。拒答抛 Refused，空输出/网络/重试用尽抛 TechFail，没 key/401–404 抛 Unavailable。"""
        p = self.params(system, user, targets, output, cache_prefix)
        if self.conf.protocol == "anthropic":
            def go(cl):
                # 用流式：max_tokens 大时 SDK 会拒绝非流式请求（按 max_tokens 估计可能超过 10 分钟）
                with cl.messages.stream(**p) as s:
                    return s.get_final_message()
            d = self._run(go).to_dict()
            add_usage(self.name, d.get("usage"))
            return message_text(d, self.name)
        d = self._run(lambda cl: cl.chat.completions.create(**p)).to_dict()
        u = d.get("usage") or {}
        if u:  # 服务端自动前缀缓存命中的部分：OpenAI / llama.cpp 报在 prompt_tokens_details，DeepSeek 报 prompt_cache_hit_tokens
            cached = int((u.get("prompt_tokens_details") or {}).get("cached_tokens") or u.get("prompt_cache_hit_tokens") or 0)
            add_usage(self.name, {"input_tokens": int(u.get("prompt_tokens") or 0) - cached,
                                  "output_tokens": u.get("completion_tokens"), "cache_read_input_tokens": cached})
        return chat_text(d, self.name)

    def _run(self, fn):
        """fn(client) 调 SDK，并把 SDK 的异常归到 Refused / TechFail / Unavailable（其他 4xx 抛 RuntimeError：触发重试/拆半）。"""
        cl = self.client()
        sdk = _sdk(self.conf.protocol)
        try:
            if self._once is not None:  # refuse_on_repeated_500：前两次不让 SDK 重试，自己数 500
                n500 = 0
                for _ in range(2):
                    try:
                        return fn(self._once)
                    except sdk.APIStatusError as e:
                        if e.status_code != 500:
                            break
                        n500 += 1
                    except sdk.APIConnectionError:
                        break
                if n500 == 2:
                    raise Refused(f"{self.name} 连续两次 HTTP 500（refuse_on_repeated_500：按内容拒答处理）")
            return fn(cl)  # 其他情况交给 SDK 正常重试
        except (Refused, TechFail):
            raise
        except Exception as e:  # noqa: BLE001
            raise self._classify(e, sdk) from e

    def _classify(self, e: Exception, sdk) -> Exception:
        n = self.name
        if isinstance(e, sdk.APIStatusError):
            s, body = e.status_code, str(e)[:300]
            if s < 400:  # 流式响应开头是 200、中途来了 error 事件（如 overloaded）：SDK 不重试
                return TechFail(f"{n} 流式响应中途出错：{body}")
            if s in (401, 402, 403, 404):
                return Unavailable(f"{n} HTTP {s}: {body}")
            if s in (408, 409, 429) or s >= 500:
                return TechFail(f"{n} HTTP {s}（SDK 已重试 {MAX_RETRIES} 次）: {body}")
            if _MODERATION.search(body):
                return Refused(f"{n} HTTP {s}: {body}")
            return RuntimeError(f"{n} HTTP {s}: {body}")
        if isinstance(e, sdk.APIConnectionError):  # 含 APITimeoutError
            return TechFail(f"{n} 网络错误或超时（SDK 已重试 {MAX_RETRIES} 次）: {e}"[:300])
        if type(e).__module__.split(".")[0] in ("httpx2", "httpx", "httpcore"):  # 流式读到一半断线：SDK 不包装
            return TechFail(f"{n} 连接中断：{e!r}"[:300])
        if isinstance(e, TypeError) and "authentication" in str(e):
            return Unavailable(f"{n}: 找不到凭据：在配置里写 api_key_env，或设好 ANTHROPIC_API_KEY / 运行 ant auth login")
        return e


def line_schema(targets: list[int], output: str = "full") -> dict:
    """json_schema = true 时的输出约束：每个元素 {"i","ja","zh"}，行号用 prefixItems + const 逐个钉死。
    output = "changed" 时 ja 可以不给。"""
    req = ["i", "ja", "zh"] if output == "full" else ["i", "zh"]
    pre = [{"type": "object", "properties": {"i": {"const": i}, "ja": {"type": "string"}, "zh": {"type": "string"}},
            "required": req, "additionalProperties": False} for i in targets]
    return {"type": "array", "prefixItems": pre, "minItems": len(pre), "maxItems": len(pre)}  # llama.cpp 不支持 items:false


def message_text(msg: dict, who: str = "") -> str:
    """Messages API 响应 → 正文文本。拒答抛 Refused，空输出抛 TechFail。thinking 块忽略。"""
    if msg.get("stop_reason") == "refusal":
        cat = (msg.get("stop_details") or {}).get("category")
        raise Refused(f"{who} refusal ({cat})")
    text = "".join(b.get("text", "") for b in msg.get("content") or [] if b.get("type") == "text").strip()
    if not text:
        raise TechFail(f"{who} empty output (stop_reason={msg.get('stop_reason')})")
    if msg.get("stop_reason") == "max_tokens":
        raise RuntimeError(f"{who} truncated at max_tokens")
    return text


def chat_text(resp: dict, who: str = "") -> str:
    """Chat Completions 响应 → 正文文本。规则同 message_text；思考内容（reasoning_content 等）忽略。"""
    ch = (resp.get("choices") or [{}])[0]
    msg, fr = ch.get("message") or {}, ch.get("finish_reason")
    if fr == "content_filter" or msg.get("refusal"):
        raise Refused(f"{who} refusal ({fr}): {(msg.get('refusal') or '')[:150]}")
    text = (msg.get("content") or "").strip()
    if not text:
        raise TechFail(f"{who} empty output (finish_reason={fr})")
    if fr == "length":
        raise RuntimeError(f"{who} truncated at max_tokens")
    return text


# ---------------------------------------------------------------- registry
_reg_lock = threading.Lock()
_reg: dict = {"key": object(), "cfg": None, "backends": {}}


def _registry() -> tuple[C.Config, dict[str, Backend]]:
    """当前配置和后端。按「配置文件路径 + 修改时间」缓存：文件没变就复用同一批 Backend（和它们的 SDK client）。"""
    path = C.find()
    key = (path, os.stat(path).st_mtime_ns if path else None)
    with _reg_lock:
        if _reg["key"] != key:
            cfg = C.load(path) if path else C.Config(None)
            _reg.update(key=key, cfg=cfg, backends={n: Backend(b) for n, b in cfg.backends.items()})
        return _reg["cfg"], _reg["backends"]


def not_configured() -> str:
    return ("还没有配置校对模型（云端或本地的大模型），koelrc 没法校对和翻译字幕。\n"
            "新建一个配置文件，放在下面任一位置：\n"
            f"  - {C.user_path()}\n"
            f"  - 当前目录下的 {C.LOCAL_NAME}\n"
            f"  - 环境变量 {C.ENV} 指向的任意路径\n"
            "写法见仓库根目录的 AGENTS.md 和 examples/config.example.toml"
            "。\n"
            "运行 koelrc doctor 可以看到还缺什么、每一项怎么修。\n"
            "只想用本地 Sakura 翻译、不做云端校对：加参数 --proofread none。")


def chain(primary: str | None = None) -> list[Backend]:
    """主后端 + 兜底链。primary 为空用配置里的 chain；给了名字就把它排第一，其余按配置顺序跟在后面。"""
    cfg, bks = _registry()
    if not bks:
        raise ConfigError(not_configured() if cfg.path is None else
                          f"配置文件 {cfg.path} 里没有任何 [backend.名字] 段，没法校对。写法见仓库的 examples/config.example.toml。")
    order = list(cfg.chain)
    if primary:
        if primary not in bks:
            raise ConfigError(f"没有叫 {primary!r} 的校对后端。配置文件 {cfg.path} 里定义的有：{'、'.join(bks)}"
                              "（--proofread 填其中一个；填 none 跳过云端校对）。")
        order = [primary] + [k for k in order if k != primary]
    return [bks[k] for k in order]


def preflight(primary: str | None = None) -> str:
    """开跑前（ASR 之前）的检查：配置能读、后端名对、SDK 装了、链上至少一个后端拿得到 key。返回主后端名。"""
    backs = chain(primary)
    for b in backs:
        if importlib.util.find_spec(b.conf.protocol) is None:
            raise ConfigError(f"后端 {b.name} 用 {b.conf.protocol} 协议，但没装 Python 包 {b.conf.protocol}："
                              f"在 koelrc 所在的环境里运行 pip install {b.conf.protocol}")
    miss = []
    for b in backs:
        try:
            k = b.key()
            if b.conf.protocol == "openai" and not k and not b.conf.base_url:  # 官方地址必须有 key
                raise Unavailable(f"{b.name}: 没有 API key（配置里没写 api_key_env / api_key_file，"
                                  "环境变量 OPENAI_API_KEY 也是空的）")
            return backs[0].name
        except Unavailable as e:
            miss.append(f"  - {e}")
    raise ConfigError("校对后端都拿不到 API key，没法校对：\n" + "\n".join(miss)
                      + "\n设好对应的环境变量（或 key 文件）后重跑；只想用本地 Sakura 翻译就加 --proofread none。")


# ---------------------------------------------------------------- prompt
SYSTEM = """你是日语音频作品（广播剧、角色独白、情景音频等）的字幕校对兼译者。你的工作是忠实地校对并翻译台词，不增删、不篡改原意。

输入是语音识别（ASR）的结果，每行有：行号 i、开始时间 t、ASR 原文 asr、规则修正后的文本 ja（只有和 asr 不同时才给）、平假名读音 kana。ASR 常见错误：同音字写错、角色名/专名写成别的字、口语助词或拟声词被写成无关的词、句子被切断在两行之间。读音 kana 是按 ASR 原文生成的，只反映 ASR 听到的音，可以用来判断同音误写。

你的任务，对「需要输出」的每一行：
1. 结合整段上下文、作品信息、术语表和读音，校对出最可能的日文原句 ja。只改有把握的误识别（意思不通的同音字、写错的专名、明显的听写误差）；听不清又没把握的保持原样。不要把两行的内容挪到一行，不要补出原文里没有的句子。
   - 只纠错，不改写字形：ASR 里本来正确的汉字不要改成假名，平假名/片假名写法和标点（?、！、…）照 ASR 原样保留。没有错误的行，ja 原样照抄 asr。
   - 拟声词、语气词、呼吸音照原样保留。
2. 把校对后的 ja 译成自然的简体中文 zh：口语、符合说话人身份和人称关系（谁对谁说、敬语/亲昵），术语表里的译法必须照用；拟声词、语气词用中文习惯的拟声，不要留日文假名；真实人名（声优）保留原文。
3. 「上下文」行只供参考，不要输出。

只输出一个 JSON 数组，不要任何解释或 Markdown 代码块。数组里每个元素对应一行需要输出的行，顺序和行号与输入完全一致、一一对应，不合并、不拆分、不遗漏：
[{"i": 行号, "ja": "校对后的日文", "zh": "中文译文"}, ...]"""

# ---- 提示词开关。SYSTEM 是带读音说明的完整原文；默认（kana=False, low=False）去掉其中讲读音的句子。
_KANA_SPANS = (("、平假名读音 kana。", "。"),
               ("读音 kana 是按 ASR 原文生成的，只反映 ASR 听到的音，可以用来判断同音误写。", ""),
               ("术语表和读音，", "术语表，"))
_LOW_FIELD = ("（只有和 asr 不同时才给）", "（只有和 asr 不同时才给）、低置信标注 low（只有 ASR 对某些字词把握不大时才给）")
_LOW_NOTE = ("ASR 常见错误：", "low 是同一句 asr，用 ⟨⟩ 括出了识别器声学置信度低的字词（它自己都没听清的地方），误识别比别处集中，"
             "校对时优先检查它们；但低置信不等于一定错，没有更合理的写法就保持原样。没括出的部分也可能有错"
             "（同音字写错时识别器往往很自信）。ASR 常见错误：")
# output = "changed"：没改的行不输出 ja（省掉照抄日文的输出 token），校验时用送校对的原句补上
_CHANGED_SPANS = (("没有错误的行，ja 原样照抄 asr。", "没有错误的行保持原样。"),
                  ('不遗漏：\n[{"i": 行号, "ja": "校对后的日文", "zh": "中文译文"}, ...]',
                   "不遗漏。每个元素都要有 zh；只有你改动了日文的行才给 ja（改正后的整句），没有改动的行不要给 ja：\n"
                   '[{"i": 行号, "zh": "中文译文"}, {"i": 行号, "ja": "改正后的日文整句", "zh": "中文译文"}, ...]'))
OUTPUTS = C.OUTPUTS


def system_prompt(kana: bool = False, low: bool = False, output: str = "full") -> str:
    """kana=False（默认）：去掉讲读音的句子（配合 build_user(kana=False)）；low=True：加上低置信片段的说明；
    output="changed"：只有改了日文的行才输出 ja（默认 "full"：每行都输出）。"""
    if output not in OUTPUTS:
        raise ValueError(f"output 只能是 {OUTPUTS}，现在是 {output!r}")
    s = SYSTEM
    if output == "changed":
        for a, b in _CHANGED_SPANS:
            assert s.count(a) == 1, a
            s = s.replace(a, b)
    if not kana:
        for a, b in _KANA_SPANS:
            assert a in s, a
            s = s.replace(a, b)
    if low:
        for a, b in (_LOW_FIELD, _LOW_NOTE):
            assert s.count(a) == 1, a
            s = s.replace(a, b)
    return s


def options(output: str | None = None, cache: bool | None = None) -> tuple[str, bool]:
    """校对输出格式和缓存标记：显式给的优先，没给的取配置 [proofread] output / prompt_cache。"""
    cfg, _ = _registry()
    return (cfg.output if output is None else output), (cfg.prompt_cache if cache is None else cache)


def options_key(output: str, cache: bool) -> tuple:
    """进校对缓存 inputs_hash 的开关部分：output 是默认值时为空（和加开关之前的哈希完全一样）。
    prompt_cache 不进哈希：它只给请求加缓存标记，发给模型的文字一个字都不变，所以开关它不该让已校对的轨重新校对。"""
    return () if output == OUTPUTS[0] else (("output", output),)


def hints_text() -> str:
    """配置 [proofread] hints_file 的内容（没配返回 ""）。每次现读：内容变了要让校对缓存失效。"""
    cfg, _ = _registry()
    if not cfg.hints_file:
        return ""
    try:
        with open(cfg.hints_file, encoding="utf-8-sig") as f:
            return f.read().strip()
    except OSError as e:
        raise ConfigError(f"配置文件 {cfg.path} 里 [proofread] 的 hints_file 读不了：{e}\n"
                          "改成正确的路径，或者删掉这一行。") from e


def system_for(kana: bool = False, low: bool = False, output: str = "full") -> str:
    """实际发给模型的系统提示词：system_prompt + 配置里的领域提示（hints_file，有的话追加在末尾）。"""
    s, h = system_prompt(kana, low, output), hints_text()
    return s + "\n\n## 领域提示（用户提供）\n" + h if h else s


def low_mark(words: list, thr: float) -> str:
    """词级条目 [start, end, word, prob] → 把概率 < thr 的连续词用 ⟨⟩ 括起来的整句；没有低置信词时返回 ""。
    只括有实际字的部分（纯标点/空白不括）。"""
    out, cur, hit = [], "", False

    def flush():
        nonlocal cur, hit
        core = cur.strip(" 、。，,！!？?…")
        if core:
            a = cur.index(core)
            out.append(cur[:a] + "⟨" + core + "⟩" + cur[a + len(core):])
            hit = True
        else:
            out.append(cur)
        cur = ""

    for w in words or []:
        p = w[3] if len(w) > 3 else None
        if p is not None and p < thr:
            cur += w[2]
            continue
        flush()
        out.append(w[2])
    flush()
    return "".join(out).strip() if hit else ""


_ctx_warned: set = set()


def work_context(work: str, gl: dict, script: str | None = None) -> str:
    """作品级的固定上下文（各段共用，放在 user 开头，便于缓存）。

    作品背景来自 <work>/context.md（自由文本，原样放进来，超过 G.CONTEXT_MAX 字截断并提示一次）；没有就不给这一段。"""
    parts = []
    text, _ = G.read_context(work)
    if text:
        if len(text) > G.CONTEXT_MAX:
            key = (os.path.abspath(work), len(text))
            if key not in _ctx_warned:
                _ctx_warned.add(key)
                _log(f"[context] {G.CONTEXT_FILE} 有 {len(text)} 字，只用前 {G.CONTEXT_MAX} 字；"
                     "想让后面的内容生效就把它精简一下")
            text = text[:G.CONTEXT_MAX]
        parts.append("## 作品背景（用户提供的简介、角色、设定）\n" + text)
    rows = []
    for ja, e in gl.items():
        if e.source == "community":
            continue
        rows.append(f"{ja}\t{e.zh}\t{e.note}\t{e.kind}\t{'|'.join(e.readings)}")
    if rows:
        parts.append("## 术语表（原文\t译文\t备注\tkind\t常见误识写法）\n" + "\n".join(rows))
    if script:
        parts.append("## 官方台本（可能是初稿，和录音不完全一致；用于确定专名和句子，不要照抄录音里没有的句子）\n"
                     + script[:20000])
    return "\n\n".join(parts)


def build_user(ctx: str, track: str, items: list[dict], targets: set[int], community: list[str],
               kana: bool = False, low: bool = False) -> str:
    """kana=False：行里不给 kana 字段；low=True：行里有 `low`（low_mark 的结果，非空）时给出。"""
    rows = []
    for it in items:
        tag = "" if it["i"] in targets else "（上下文）"
        rows.append(json.dumps({"i": it["i"], "t": _ts(it["start"]), "asr": it["asr"],
                                **({"ja": it["ja"]} if it["ja"] != it["asr"] else {}),
                                **({"kana": it["kana"]} if kana else {}),
                                **({"low": it["low"]} if low and it.get("low") else {})},
                               ensure_ascii=False) + tag)
    lo, hi = min(targets), max(targets)
    s = ctx + f"\n\n## 音轨：{track}\n"
    if community:
        s += "## 通用词译法参考（外部词典，仅本段出现的）\n" + "\n".join(community) + "\n"
    s += f"\n## 逐行输入（需要输出的是 i={lo}…{hi} 共 {len(targets)} 行；标「上下文」的不输出）\n" + "\n".join(rows)
    return s


def _ts(t: float) -> str:
    m, s = divmod(t, 60)
    return f"{int(m):02d}:{s:04.1f}"


# ---------------------------------------------------------------- parse / check
def parse(text: str) -> list[dict]:
    s = text.strip()
    s = re.sub(r"^```(?:json)?\s*|\s*```$", "", s)
    a, b = s.find("["), s.rfind("]")
    if a < 0 or b < a:
        # 完全没有 JSON、只有一段话：按拒答处理，直接换后端。
        if _REFUSAL.search(s[:300]) or len(s) >= 20:
            raise Refused("refusal/prose without JSON: " + s[:150])
        raise ValueError("no JSON array: " + s[:100])
    return json.loads(s[a:b + 1])


def fill_ja(out, targets: list[int], src: list[str]):
    """output = "changed" 的回答：没给 ja（或给了空的 / null）的行，ja 用送校对的原句补上；其余原样。
    只补行号在 targets 里的元素，行号对不上的留给 check 判错。"""
    if not isinstance(out, list):
        return out
    m = dict(zip(targets, src))
    return [dict(o, ja=m[o["i"]]) if isinstance(o, dict) and isinstance(o.get("i"), int) and o["i"] in m
            and o.get("ja") in (None, "") else o for o in out]


def check(out: list[dict], targets: list[int], src: list[str] | None = None) -> str | None:
    """src：和 targets 一一对应的送校对日文原句。给了就多查一项：ja 字段不能被写成中文译文。"""
    if not isinstance(out, list):
        return "not a list"
    got = [o.get("i") if isinstance(o, dict) else None for o in out]
    if got != targets:
        miss = sorted(set(targets) - set(x for x in got if isinstance(x, int)))
        return f"line_ids {len(got)}!={len(targets)} missing={miss[:5]}"
    for k, o in enumerate(out):
        ja, zh = o.get("ja"), o.get("zh")
        if not isinstance(ja, str) or not isinstance(zh, str) or not zh.strip():
            return f"empty field at i={o.get('i')}"
        # 原句有假名、输出的 ja 一个假名都没有、却有一长串汉字：模型把译文写进了 ja。
        # 短的放过：把假名写的专名改成汉字（みさき → 美咲）是正常校对。
        if src and len(_KANA.findall(src[k])) >= 2 and not _KANA.search(ja) and len(_HAN.findall(ja)) >= JA_HAN_MAX:
            return f"ja not japanese at i={o.get('i')}: {ja[:20]}"
        z = re.sub(r"[ー・～〜…、。！？!?♡♪\s]", "", zh)
        # 原句里原样出现的假名串（声优名、专有名词）照抄是对的，不算没翻
        for run in sorted(set(re.findall(r"[぀-ヿ]{2,}", z)), key=len, reverse=True):
            if run in ja:
                z = z.replace(run, "")
        if len(z) >= 4 and len(_KANA.findall(z)) / len(z) > 0.3:
            return f"untranslated at i={o.get('i')}: {zh[:20]}"
        if re.search(r"(.)\1{14,}", zh) or re.search(r"(.{2,8}?)\1{7,}", zh):
            if not re.search(r"(.{1,8}?)\1{3,}", ja):
                return f"degenerate at i={o.get('i')}: {zh[:20]}"
    return None


# ---------------------------------------------------------------- chunking
def chunks(lines: list[dict], n: int = CHUNK_LINES) -> list[list[int]]:
    """按行数切段，优先在 ≥20 s 的静音处断开（场景边界）。"""
    out, cur = [], []
    for i, l in enumerate(lines):
        gap = l["start"] - lines[i - 1]["end"] if i else 0
        if cur and (len(cur) >= n or (gap >= 20 and len(cur) >= n // 3)):
            out.append(cur)
            cur = []
        cur.append(i)
    if cur:
        out.append(cur)
    return out


# ---------------------------------------------------------------- driver
def proofread_track(lines: list[dict], *, track: str, ctx: str, gl: dict, primary: str | None = None,
                    caller=None, prefilled: dict | None = None,
                    chunk_lines: int = CHUNK_LINES, kana: bool = False, low: bool = False,
                    fallback: bool = True, prior: list[dict] | None = None,
                    output: str | None = None, cache: bool | None = None) -> tuple[list[dict], dict]:
    """lines: kana_lines() 的输出。返回 (逐行结果, meta)。

    primary：主后端名（None = 配置里 chain 的第一个），其余按配置顺序兜底（见 chain）。
    caller(backend, system, user) -> text：测试注入用；默认 backend.complete（会带上本段目标行号）。
    prefilled：{chunk_no: text}，主后端批处理已取回的结果，先校验它，不过再走同步链路。
    kana / low：提示词开关（见 system_prompt）；low=True 时行里需带 `low` 字段（low_mark 的结果）。
    fallback=False：只用主后端（评测用：失败就记失败，不换后端）。
    prior：同一份输入上一次跑出的逐行结果（有失败行的缓存）。整段都已成功的段直接沿用，只重问有失败行的段。
    output / cache：输出格式和缓存标记（见 options；None = 取配置）。
    """
    items = [dict(l, i=k) for k, l in enumerate(lines)]
    res = [{"id": l["id"], "ja": None, "zh": None, "by": None, "flags": []} for l in lines]
    log: list[dict] = []
    backs = chain(primary) if fallback else chain(primary)[:1]
    output, cache = options(output, cache)
    system = system_for(kana, low, output)
    dead: set[str] = set()  # 本轨内被判定「不可用」的后端（没 key）
    if caller:
        call = lambda b, s, u, tg: caller(b, s, u)  # noqa: E731
    else:
        call = lambda b, s, u, tg: b.complete(s, u, targets=tg, output=output,  # noqa: E731
                                              cache_prefix=ctx if cache else None)
    stats = {"chunks": 0, "first_try_ok": 0, "fallback": 0, "failed_lines": 0, "refused_lines": 0, "reused": 0}
    if prior is not None and [p.get("id") for p in prior] != [l["id"] for l in lines]:
        prior = None  # 行表对不上就不沿用

    def ask(idx: list[int], b: Backend, how: str, cno: int, text: str | None = None) -> list[dict] | None:
        lo, hi = idx[0], idx[-1]
        win = items[max(0, lo - CTX_BEFORE): hi + 1 + CTX_AFTER]
        tg = set(idx)
        comm = G.for_text({k: e for k, e in gl.items() if e.source == "community"},
                          "\n".join(items[i]["asr"] for i in idx))
        err = None
        try:
            if text is None:
                text = call(b, system, build_user(ctx, track, win, tg, comm, kana, low), idx)
            if text.startswith(REFUSED_MARK):
                raise Refused(text[len(REFUSED_MARK):])
            out = parse(text)
            src = [items[i]["ja"] for i in idx]
            if output == "changed":
                out = fill_ja(out, idx, src)
            err = check(out, idx, src)
        except (Refused, TechFail) as e:
            kind = "refused" if isinstance(e, Refused) else "techfail"
            log.append({"chunk": cno, "backend": b.name, "how": how, "lines": len(idx), "error": f"{kind}: {e}"[:300]})
            raise
        except Exception as e:  # noqa: BLE001
            err = f"{type(e).__name__}: {e}"[:300]
        log.append({"chunk": cno, "backend": b.name, "how": how, "lines": len(idx), "error": err})
        return None if err else out

    def solve(idx: list[int], cno: int, depth: int = 0,
              skip: set[str] | frozenset[str] = frozenset()) -> tuple[list[dict] | None, str | None]:
        """返回 (结果, 后端)；技术失败或内容拒答均自动尝试兜底链中的下一个后端。"""
        saw_refused = False
        for b in backs:
            if b.name in dead or b.name in skip:
                continue
            if not b.available():
                dead.add(b.name)
                log.append({"chunk": cno, "backend": b.name, "how": "skip", "lines": len(idx), "error": "no api key"})
                continue
            try:
                out = ask(idx, b, "chunk" if depth == 0 else f"split{depth}", cno)
                if out is None:
                    out = ask(idx, b, "retry", cno)
                if out is not None:
                    return out, b.name
                if len(idx) > 1 and depth < 3:  # 对半拆，两半都在本后端上解决
                    h = len(idx) // 2
                    a, ba = solve_on(idx[:h], cno, b, depth + 1)
                    if a is not None:
                        c, bc = solve_on(idx[h:], cno, b, depth + 1)
                        if c is not None:
                            return a + c, b.name
            except Unavailable:
                dead.add(b.name)
                continue
            except TechFail:
                continue  # 技术失败：这一段换下一个后端
            except Refused:
                saw_refused = True
                continue  # 内容拒答：自动切换下一个兜底后端
        return None, ("refused" if saw_refused else None)

    def solve_on(idx: list[int], cno: int, b: Backend, depth: int) -> tuple[list[dict] | None, str | None]:
        out = ask(idx, b, f"split{depth}", cno)
        if out is None and len(idx) > 1 and depth < 3:
            h = len(idx) // 2
            a, _ = solve_on(idx[:h], cno, b, depth + 1)
            c, _ = solve_on(idx[h:], cno, b, depth + 1) if a is not None else (None, None)
            out = a + c if a is not None and c is not None else None
        return out, b.name

    for cno, idx in enumerate(chunks(lines, chunk_lines)):
        stats["chunks"] += 1
        if prior is not None and all(prior[i].get("zh") and isinstance(prior[i].get("ja"), str) for i in idx):
            for i in idx:
                res[i] = {**res[i], **{k: prior[i].get(k) for k in ("ja", "zh", "by")},
                          "flags": list(prior[i].get("flags") or [])}
            stats["reused"] += 1
            log.append({"chunk": cno, "backend": prior[idx[0]].get("by"), "how": "cached", "lines": len(idx), "error": None})
            continue
        out, by = None, None
        skip_sync: set[str] = set()
        if prefilled and cno in prefilled:
            try:
                out = ask(idx, backs[0], "batch", cno, text=prefilled[cno])
                by = backs[0].name + BATCH_SUFFIX if out is not None else None
            except Refused:
                out, by = None, None
                skip_sync.add(backs[0].name)  # batch 已被主后端拒答，跳过同步主后端直接走兜底
            except TechFail:
                out = None
        if out is None:
            n0 = len(log)
            out, by = solve(idx, cno, skip=skip_sync)
            first = log[n0] if len(log) > n0 else None
            if out is not None and first and first["error"] is None and first["backend"] == backs[0].name \
                    and not (prefilled and cno in prefilled):
                stats["first_try_ok"] += 1
            if by and by != "refused" and (by != backs[0].name or bool(skip_sync)):
                stats["fallback"] += 1
        else:
            stats["first_try_ok"] += 1
        for k, i in enumerate(idx):
            r = res[i]
            if out is None and by == "refused":
                r["flags"].append("proofread_refused")
                stats["refused_lines"] += 1
                continue
            if out is None:
                r["flags"].append("proofread_failed")
                stats["failed_lines"] += 1
                continue
            r.update(ja=out[k]["ja"].strip() or lines[i]["ja"], zh=out[k]["zh"].strip(), by=by)
            if _core(r["ja"]) != _core(lines[i]["asr"]):  # 只差标点不算改动
                r["flags"].append("proofread_changed")
    return res, {"stats": stats, "attempts": log, "primary": backs[0].name}


# ---------------------------------------------------------------- batch（Message Batches，仅 anthropic 且 batch = true）
BATCH_POLL_S, BATCH_MAX_WAIT_S = 30, 24 * 3600


def _need_batch(b: Backend) -> None:
    if not b.batchable:
        raise ConfigError(f"后端 {b.name} 不能走批处理：只有 protocol = \"anthropic\" 且 batch = true 的后端可以。")


def batch_requests(jobs: list[dict], backend: Backend, kana: bool = False,
                   output: str | None = None, cache: bool | None = None) -> list[dict]:
    """jobs: [{custom_id, lines, track, ctx, gl}] → 给 backend 的 Batches API requests。每段一条。
    cache：批处理里缓存命中是尽力而为（服务端可能并行处理同一批的请求），标记照打。"""
    _need_batch(backend)
    output, cache = options(output, cache)
    reqs, system = [], system_for(kana, output=output)
    for j in jobs:
        items = [dict(l, i=k) for k, l in enumerate(j["lines"])]
        for cno, idx in enumerate(chunks(j["lines"])):
            lo, hi = idx[0], idx[-1]
            win = items[max(0, lo - CTX_BEFORE): hi + 1 + CTX_AFTER]
            comm = G.for_text({k: e for k, e in j["gl"].items() if e.source == "community"},
                              "\n".join(items[i]["asr"] for i in idx))
            reqs.append({"custom_id": f"{j['custom_id']}-c{cno}",
                         "params": backend.params(system,
                                                  build_user(j["ctx"], j["track"], win, set(idx), comm, kana),
                                                  output=output, cache_prefix=j["ctx"] if cache else None)})
    return reqs


def batch_requests_hash(reqs: list[dict]) -> str:
    """整批请求的确定性 SHA-256（按 custom_id 排序，顺序无关）：输入、提示词或模型一变就换新批次。"""
    import hashlib
    canon = sorted(reqs, key=lambda r: r.get("custom_id", ""))
    raw = json.dumps(canon, ensure_ascii=False, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def abandon_batch(state_path: str, backend: Backend) -> None:
    """批处理出错、调用方要改走同步时用：取消 state_path 里记的批次并删掉状态文件。
    取消不了（比如断网，或批次已经结束）就留着状态文件，下次以相同请求重跑会续接。"""
    try:
        with open(state_path, encoding="utf-8") as f:
            bid = json.load(f).get("batch_id")
    except (OSError, json.JSONDecodeError, AttributeError):
        return
    if not bid:
        return
    try:
        backend._run(lambda cl: cl.messages.batches.cancel(bid))
        os.remove(state_path)
        _log(f"[{backend.name}{BATCH_SUFFIX}] 已取消批次 {bid}")
    except Exception as e:  # noqa: BLE001
        _log(f"[{backend.name}{BATCH_SUFFIX}] 批次 {bid} 没能取消，状态文件保留：{e!r}"[:300])


def run_batch(reqs: list[dict], state_path: str, backend: Backend, *,
              force: bool = False) -> dict[str, str | None]:
    """用 backend 提交（或续接 state_path 里已提交的）批次，等它结束，返回 {custom_id: 正文 | None}。

    None = 该条失败/过期，调用方走同步链路；被拒的条目返回 REFUSED_MARK 开头的文字（跳过同步主后端，直接兜底）。
    state_path 记批次 ID、后端名和 requests_hash，中断后以相同请求重跑会续接，跑完消费结果后清理 state_path。
    """
    _need_batch(backend)
    tag = backend.name + BATCH_SUFFIX
    st = {}
    if not force and os.path.isfile(state_path):
        try:
            with open(state_path, encoding="utf-8") as f:
                st = json.load(f)
        except (OSError, json.JSONDecodeError):
            st = {}
    ids = sorted(r["custom_id"] for r in reqs)
    rhash = batch_requests_hash(reqs)
    if (force or not st.get("batch_id") or st.get("backend") != backend.name
            or st.get("requests_hash") != rhash):
        b = backend._run(lambda cl: cl.messages.batches.create(requests=reqs))
        st = {"batch_id": b.id, "backend": backend.name, "custom_ids": ids, "requests_hash": rhash,
              "submitted_at": time.strftime("%Y-%m-%dT%H:%M:%S")}
        os.makedirs(os.path.dirname(state_path) or ".", exist_ok=True)
        with open(state_path, "w", encoding="utf-8") as f:
            json.dump(st, f, ensure_ascii=False, indent=1)
        _log(f"[{tag}] submitted {len(reqs)} requests: {st['batch_id']}")
    t0 = time.time()
    while True:
        b = backend._run(lambda cl: cl.messages.batches.retrieve(st["batch_id"]))
        if b.processing_status == "ended":
            break
        if time.time() - t0 > BATCH_MAX_WAIT_S:
            raise TechFail(f"batch {st['batch_id']} 等待超时")
        _log(f"[{tag}] {b.processing_status} {b.request_counts}")
        time.sleep(BATCH_POLL_S)
    out: dict[str, str | None] = {i: None for i in ids}
    for row in backend._run(lambda cl: list(cl.messages.batches.results(st["batch_id"]))):
        if row.custom_id not in out or row.result.type != "succeeded":
            continue  # errored / canceled / expired：留 None，走同步
        msg = row.result.message.to_dict()
        add_usage(tag, msg.get("usage"))
        try:
            out[row.custom_id] = message_text(msg, tag)
        except Refused as e:
            out[row.custom_id] = REFUSED_MARK + str(e)  # 标记 batch 被拒，交给兜底链
        except (TechFail, RuntimeError):
            out[row.custom_id] = None
    try:
        if os.path.isfile(state_path):
            os.remove(state_path)
    except OSError:
        pass
    return out


# ---------------------------------------------------------------- diff
_PUNCT = re.compile(r"[\s、。，,．.！!？?…・〜～「」『』（）()♡♪☆★]+")


def _core(s: str) -> str:
    return _PUNCT.sub("", s or "")


def diff_md(track: str, kl: list[dict], res: list[dict]) -> str:
    ch = [(k, r) for k, r in zip(kl, res) if r["ja"] and _core(r["ja"]) != _core(k["asr"])]
    fail = [k for k, r in zip(kl, res) if "proofread_failed" in r["flags"]]
    refused = [k for k, r in zip(kl, res) if "proofread_refused" in r["flags"]]
    s = f"## {track}（改动 {len(ch)} / {len(kl)} 行"
    s += (f"，校对失败 {len(fail)} 行" if fail else "") + (f"，全部后端拒答 {len(refused)} 行" if refused else "")
    s += "）\n"
    for k, r in ch:
        s += f"- `{_ts(k['start'])}` {k['asr']} → **{r['ja']}** | {r['zh']}\n"
    for k in fail:
        s += f"- `{_ts(k['start'])}` 校对失败：{k['asr']}\n"
    if refused:
        s += f"- 被拒：`{_ts(refused[0]['start'])}`–`{_ts(refused[-1]['start'])}` 共 {len(refused)} 行（拒答原因见 45_proof 的 attempts）\n"
    return s + "\n"
