<p align="center"><picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/hero-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="docs/assets/hero-light.svg">
  <img alt="koelrc：声 · LRC" src="docs/assets/hero-light.svg" width="840">
</picture></p>

<p align="center"><strong>给日语广播剧、ASMR、同人音声做中文 LRC 字幕：本地识别，大模型校对并翻译。<br>可以交给 AI 助手一句话装好，也可以自己动手配置。</strong></p>

<p align="center"><strong>简体中文</strong> | <a href="README.en.md">English</a></p>

<p align="center">
  <img alt="status: preview" src="https://img.shields.io/badge/status-preview-orange">
  <a href="LICENSE"><img alt="license: GPL-3.0-or-later" src="https://img.shields.io/badge/license-GPL--3.0--or--later-blue"></a>
  <a href="https://github.com/Br1an3349/koelrc/actions/workflows/tests.yml"><img alt="tests" src="https://github.com/Br1an3349/koelrc/actions/workflows/tests.yml/badge.svg"></a>
</p>

koelrc 的名字是 koe（日语的「声」）加 LRC（字幕文件的格式）。它只在音频旁边新建同名的 `.lrc`，你已有的字幕不会被改动；第一次用可以先只看计划，不往音乐库里写任何文件。

| 你是 | 从这里看起 |
|---|---|
| 会用 Claude Code 这类 AI 编程助手，不想自己敲命令 | [安装](#安装)：把一句话发给它 |
| 想自己动手装 | [手动安装](#手动安装) |
| 来帮用户安装的 agent | [`AGENTS.md`](AGENTS.md) |
| 想改代码 | [`docs/DEVELOPMENT.md`](docs/DEVELOPMENT.md) |

> [!IMPORTANT]
> 现在是预览版。只在一台 Windows 电脑上测过（RTX 5070 Ti 16 GB 显存，48 GB 内存），试过的作品也很少。Linux 和 macOS 没有测过。用之前请读一下[已知限制](#已知限制)。

---

## 第一部分：给使用者

### 它能做什么

对一部作品运行一条命令，每个音频旁边会多出一个同名的 `.lrc`，支持 LRC 的播放器能直接显示：

```text
作品目录/
├── 01 はじまり.mp3
├── 01 はじまり.lrc      ← 新建的
├── 02 ふたりの時間.mp3
└── 02 ふたりの時間.lrc  ← 新建的
```

（文件名是编造的示例。）

和「识别完一句一句直接翻」相比，它多做了一步校对：把 60 行一段、带上前后文、连同词表和作品背景交给大模型，让模型先改掉听错的字再翻译。纯音频没有画面可以参考，轻声和耳语又多，识别很容易把人名和专有名词写成读音相同的别的字，这一步主要就是为它们准备的。

下面这张表是为了说明思路编的**示意**，不是实际运行的输出；作品、人名和台词都是虚构的。

| 识别出来的日文 | 一句一句直接翻 | 先校对再翻译 |
|---|---|---|
| **滴**さん、いらっしゃい。今日の**配線**、いい香りですよ | **水滴**小姐，欢迎光临。今天的**布线**很香哦 | **雫**小姐，欢迎光临。今天的**烘焙**很香哦 |
| 喫茶**風邪鼻**の**築温器**、まだ動くんですね | 茶馆**感冒鼻子**的**筑温器**还能动呢 | **风花**茶馆的**留声机**还能转呢 |
| **黒背**さんが**新空間**を換えてくれたから | 因为**黑背**先生换了**新空间** | 因为**黑濑**先生帮忙换了**真空管** |

写到音频旁边的 `.lrc` 是这样的（同样是示例）：

```text
[00:12.40]雫小姐，欢迎光临。
[00:16.85]今天的烘焙很香哦。
[00:24.45]风花茶馆的留声机还能转呢。
[00:28.80]因为黑濑先生帮忙换了真空管。
```

实际效果因作品而异，这里不给准确率数字，原因见[已知限制](#已知限制)。

其他会替你处理的事：

- 作品里已有的 vtt/srt 字幕直接转成 LRC，不重新识别。
- 同一内容有好几个版本（有音效、无音效、不同格式）时只识别一次，字幕分发到每个版本的目录。
- 中途失败后重跑同一条命令，已经做完的轨不会重做，也不会再计费。中断时正在处理的那一轨，以及上次校对失败的段，会重新请求。

### 开始之前要有什么

- 一台带 NVIDIA 显卡的电脑，装有 Python 3.11 或更新的版本。默认配置最多需要约 12.5 GB 空闲显存；换成省显存的配置 4.5–6.5 GB 就够，按这个推算 8 GB 显存的卡也能跑，不过还没有在 8 GB 的卡上实际跑过。用哪种配置，`koelrc doctor` 会按你的显卡给建议。
- 约 3.2 GB 硬盘空间，放两个识别用的模型。
- 一个大模型服务的 key，用来校对和翻译。Anthropic 协议的服务、任何 OpenAI 兼容的服务都可以，也可以是你自己电脑或局域网里跑的模型。koelrc 不绑定任何服务商，用哪家、用哪个模型由你决定，产生的费用由你承担。

> [!NOTE]
> 作者的话：按我们自己的使用体验，MiniMax M3.1 Flash 和 Claude Haiku 5.5 处在性价比相对最高、拒答率相对最低的一档。欢迎你把自己用下来的情况报告给我们。

### 安装

koelrc 没有安装程序，也不会自己下载模型。安装交给你的 AI 编程助手：

1. 把这个仓库下载到电脑上。

   ```text
   git clone https://github.com/Br1an3349/koelrc
   ```

2. 在这个目录里打开你的助手，把下面这句话发给它。

   ```text
   把这个仓库的 AGENTS.md 读一遍，按里面的步骤把 koelrc 装好，直到 koelrc doctor 全部通过；需要我决定的事先问我。
   ```

3. 回答它问你的几件事，等它装完：
   - 用不用默认的识别模型（它的上游没有声明许可协议，见[已知限制](#已知限制)）；
   - 校对和翻译用哪家服务，key 从哪来；
   - 音乐库在哪，先做哪一部；
   - 允不允许往音乐库里写字幕文件。

助手会装 Python 包、下载识别模型、写配置文件，每做完一步运行一次 `koelrc doctor`。全部通过，并且实际识别过一条音轨，才算装好。

### 用法

最省事的是直接跟助手说「给某某目录里的这部作品做字幕」。它会运行：

```text
koelrc sub "<作品目录>"
```

第一次用建议加上 `--no-writeback`。这时字幕只放在工作目录里，音乐库一个文件都不动；看过没问题，再按它打印的提示写回。

```text
koelrc sub "<作品目录>" --no-writeback
koelrc writeback --work "<工作目录>" --dry-run    # 只看计划
koelrc writeback --work "<工作目录>"              # 真正写入
```

查看整个音乐库里哪些作品还缺字幕：

```text
koelrc status "<音乐库根目录>"
```

想让人名和专有名词更准，可以在这部作品的工作目录里放一份作品背景 `context.md` 和一份词表 `glossary.tsv`，写法见 [`AGENTS.md` 第 8 节](AGENTS.md#8-提高专名准确率可选)。要注意顺序：`koelrc sub` 会一路跑完校对，事后再补这两个文件重跑会重新计费。需要词表时，先只做识别（`koelrc run --until asr`，在本地跑，不花钱），放好文件后再跑校对。

### 它会动哪些文件

| 位置 | 做什么 |
|---|---|
| 音频旁边 | 新建同名的 `.lrc`；或者覆盖它自己上次写的、之后没被改过的那份 |
| 你已有的字幕（`.lrc`、`.srt`、`.vtt`） | 不改、不删 |
| 音频文件 | 只读 |
| 工作目录（在用户数据目录下，位置看 `koelrc doctor`） | 识别结果、缓存、导出的单语中文 `.lrc` 和日汉双语 `.srt`、抽查用的 `review.md` |

### 费用和隐私

- 识别在你自己的电脑上跑，音频不会上传。
- 校对和翻译时，文字会发给你配置的模型服务：识别出来的台词、作品背景、词表，以及你提供的台本。配的是本机的模型，这些内容就不出你的电脑。
- 费用取决于作品长度和你选的模型，这里不给数字。每次用了多少 token 记在工作目录的 `_proof_usage.jsonl` 里；在配置里填了单价，还会估算花费。
- 改了词表、作品背景或领域提示之后重跑，受影响的音轨会重新校对，会再次计费。这些都没改、只是重跑同一条命令时，校对完的轨不会再计费，只有中断时正在处理的轨和上次校对失败的段会重新请求。

### 已知限制

| 现象 | 原因 | 怎么办 |
|---|---|---|
| 人名、专有名词译错或前后不统一 | 识别把它们听成了同音的普通词，模型手里没有正确写法 | 给这部作品写 `context.md` 和 `glossary.tsv`（[`AGENTS.md` 第 8 节](AGENTS.md#8-提高专名准确率可选)） |
| 字幕里有些行还是日文 | 这些行被所有后端拒答，或者请求都失败了。各家服务对内容的限制不一样 | 这些行列在工作目录的 `review.md` 里。可以在配置里多配一个后端接手；koelrc 不提供绕过内容审核的办法 |
| 识别时报显存不足 | 默认配置在词表很长时最多要约 12.5 GB 空闲显存 | 运行 `koelrc doctor`，按它给的建议改配置里的 `[asr]` |
| 同一套配置跑两次，结果不完全一样 | 大模型的输出本身有起伏 | 属于正常现象。我们测到的跑间波动见 [`docs/DEVELOPMENT.md`](docs/DEVELOPMENT.md) 第 2 节 |
| 这里没有准确率数字 | 效果只在一部作品上系统地比较过，不足以给出承诺 | 实验记录和方法在 [`docs/DEVELOPMENT.md`](docs/DEVELOPMENT.md) 第 2 节，可以在你自己的作品上实测 |
| Linux、macOS 上能不能用不确定 | 没有测过。`koelrc doctor` 在 Linux 上也不检查显卡运行库 | 安装后以「实际识别一条音轨」为准，见 [`AGENTS.md` 第 7 节](AGENTS.md#7-给一部作品做字幕) |
| 云端的 OpenAI 兼容服务可能报参数错误 | OpenAI 兼容协议只在一个本机服务上实测过，各家支持的参数不完全一样 | 先用 `koelrc doctor --test-backend` 试一下；有问题欢迎开 issue |
| 默认识别模型的许可不明 | 它的上游没有声明许可协议 | 用不用由你决定。不用的话在配置的 `[asr]` 段写 `engine = "medium"`，换成 faster-whisper 的通用模型 `Systran/faster-whisper-medium`（约 1.5 GB，模型卡标注 MIT，放法见 [`AGENTS.md` 第 4 节](AGENTS.md#4-模型)）；两者的效果没有认真比较过 |

### 常见问题

<details>
<summary>没有 NVIDIA 显卡能用吗？</summary>

可以在配置里写 `device = "cpu"`，但这个识别模型在 CPU 上会非常慢，耗时没有实测过。
</details>

<details>
<summary>8 GB 显存够吗？</summary>

按实测数字推算是够的，但还没有在 8 GB 的卡上实际跑过。省显存的配置（`compute_type = "int8_float16"`、`batch_size = 4`）需要约 4.5 GB 空闲显存，这个数是在一张 16 GB 的卡上量出的显存增量，加了 0.5 GB 余量。在测过的两条音轨上，它的识别错误率和默认配置基本一样。完整的对照表在 [`AGENTS.md` 第 5 节](AGENTS.md#5-显存和识别参数)。
</details>

<details>
<summary>可以完全不用云端服务吗？</summary>

可以。把本机的 OpenAI 兼容服务（比如 llama.cpp、LM Studio）配成后端即可。我们试过一个约 35B 的本地模型：开思考时结果和云端小模型接近，但慢一个数量级；关思考时改坏的行比改对的多。只有这一次测试，仅供参考。
</details>

<details>
<summary>会不会覆盖我自己做的字幕？</summary>

不会。koelrc 记着它写过的每个文件的哈希，只覆盖自己写的、之后没被改过的那份。先运行 `koelrc writeback --dry-run` 可以看到它打算新建、覆盖、跳过哪些文件。
</details>

<details>
<summary>支持哪些音频格式？能出双语字幕吗？</summary>

音频支持 mp3、wav、m4a、flac、ogg、opus。写到音频旁边的是单语中文 LRC；工作目录的 `out/` 下另有一份日汉双语的 SRT。双语 LRC 还没有做。
</details>

<details>
<summary>为什么不能 pip install koelrc？</summary>

目前只从这个仓库的源码安装，PyPI 上还没有它。
</details>

---

## 第二部分：给 agent 和想了解细节的人

### 给 agent

安装和使用的完整说明在 [`AGENTS.md`](AGENTS.md)：每一步的命令、要先问用户的事、失败时怎么判断。装得对不对由 `koelrc doctor --json` 判断，它的每一条失败都带着怎么修。

### 手动安装

下面是概要，细节和各种失败情况的处理都在 [`AGENTS.md`](AGENTS.md)。

```text
git clone https://github.com/Br1an3349/koelrc
cd koelrc
python -m venv .venv
.venv\Scripts\activate            # Linux / macOS: source .venv/bin/activate
pip install -e ".[asr]"
koelrc doctor
```

最新版的依赖之间不兼容时，可以退回仓库里记录的一组跑通过的版本：`pip install -e ".[asr]" -c constraints-known-good.txt`。

然后按 `koelrc doctor` 的提示补齐两样东西：

1. 模型文件。koelrc 不会自己下载模型。把两个模型（合计约 3.2 GB）放进 `doctor` 报出的模型目录，仓库名和必需文件见 [`AGENTS.md` 第 4 节](AGENTS.md#4-模型)。
2. 配置文件。放在 `doctor` 报出的用户配置目录里，名字是 `config.toml`。最少要有一个校对后端：

   ```toml
   [backend.main]
   protocol = "anthropic"               # 或 "openai"（任何 OpenAI 兼容的服务）
   model = "claude-haiku-4-5-20251001"  # 只是例子，换成你实际用的模型 ID
   api_key_env = "ANTHROPIC_API_KEY"    # 存放 key 的环境变量名
   ```

   key 用环境变量或单独的 key 文件，不要写进配置。接本机或局域网里不需要 key 的 OpenAI 兼容服务时，写 `protocol = "openai"` 和 `base_url`，两个 key 项都不写。多个后端、省显存的识别参数等其余选项见带注释的 [`examples/config.example.toml`](examples/config.example.toml)。

`koelrc doctor` 全部通过后，用一条音轨验证本地识别（不联网、不花钱）：

```text
koelrc prepare "<作品目录>" --dry-run
koelrc prepare "<作品目录>"
koelrc run --work "<工作目录>" --until asr
```

### 工作原理

<p align="center"><picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/architecture-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="docs/assets/architecture-light.svg">
  <img alt="koelrc 的处理流程：作品目录 → 准备 → 本地识别 → 大模型校对并翻译 → 导出 → 写到音频旁边" src="docs/assets/architecture-light.svg" width="840">
</picture></p>

- 识别用 [faster-whisper](https://github.com/SYSTRAN/faster-whisper) 跑一个针对日语的 Whisper 模型，配一个针对 ASMR 的人声检测模型。识别在独立的子进程里进行，一部作品只加载一次模型，做完就释放显存。
- 规则清洗去掉空行、常见的幻觉句、连续重复和低置信度的无语音片段。被去掉的行留有记录，可以回查。
- 校对和翻译是同一次请求：60 行一段，带前 8 行、后 4 行只读上下文，附上作品背景和词表。结果回来后逐行核对行号，对不上就重试、对半拆开或换后端。
- 词表分四层：随包附带的社区词典、系列词表、作品词表、你自己的偏好，后面的覆盖前面的。
- 每个阶段的结果都落盘并带输入哈希，重跑时没变的阶段直接跳过。

设计细节见 [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md)。各项默认值背后的对照实验（哪些做法有用、哪些没用、省了多少费用）记在 [`docs/DEVELOPMENT.md`](docs/DEVELOPMENT.md) 第 2 节；各档显存配置的实测数字在 [`AGENTS.md` 第 5 节](AGENTS.md#5-显存和识别参数)。

### 命令一览

| 命令 | 作用 |
|---|---|
| `koelrc sub <作品目录>` | 一条命令做完：准备、识别、校对翻译、写回 |
| `koelrc status <音乐库根目录>` | 列出每部作品哪些音频还缺字幕（只读） |
| `koelrc prepare <作品目录>` | 分步 1：现成的 vtt/srt 转成 LRC，写识别计划 |
| `koelrc run --work <工作目录>` | 分步 2：识别、清洗、校对翻译，导出到工作目录 |
| `koelrc writeback --work <工作目录>` | 分步 3：把 LRC 写到音频旁边 |
| `koelrc glossary --work <工作目录>` | 从作品背景和识别结果里列专名候选（不联网） |
| `koelrc convert <输入> <输出>` | 把单个 vtt/srt 转成 LRC |
| `koelrc doctor` | 检查配置、模型文件、显卡环境（只读，默认不联网） |

<details>
<summary><code>koelrc run</code> 的可选参数</summary>

| 参数 | 默认 | 作用 |
|---|---|---|
| `--until asr` | 关 | 跑完识别和清洗就停，不调用云端模型，不需要校对配置 |
| `--from-cache` | 关 | 不读音频，用已有的识别结果重跑校对、翻译和导出 |
| `--audio <文件>…` | 用 `prepare` 准备的音频 | 直接指定音频文件；这样导出的字幕不能用 `writeback` 写回 |
| `--engine {whisper-ja-b,whisper-ja,medium}` | 配置里的 `[asr] engine` | 本地识别模型 |
| `--vad {asmr,silero,builtin}` | `asmr` | 人声检测 |
| `--proofread <后端名>` | 按配置的 `chain` | 让这个后端排第一，其余按 `chain` 兜底；`none` 表示不走校对，直接用本地 Sakura 翻译 |
| `--translator {proofread,sakura}` | `proofread` | `proofread`：校对模型顺带翻译；`sakura`：中文交给本地 Sakura |
| `--script-dir <目录>` | 无 | 台本目录，按轨号命名的 UTF-8 文本，每轨最多用前 20000 字 |
| `--force <阶段>` | 无 | 忽略这些阶段的缓存重做，逗号分隔：`asr,clean,proofread,translate`；重做 `proofread` 会重新计费 |
| `--kana` | 关 | 把平假名读音一并交给校对模型（要先装 `.[kana]`）；实测没有明显帮助 |
| `--brief` | 关 | 每轨只打印一行摘要 |
| `--keep-loaded` | 关 | 用过本地 Sakura 后不卸载模型 |

各命令的完整说明看 `koelrc <命令> --help`。
</details>

### 文档

| 文件 | 内容 |
|---|---|
| [`AGENTS.md`](AGENTS.md) | 安装和使用的完整步骤，写给替用户操作的 agent |
| [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) | 数据流、阶段文件、各机制的设计，以及不打算做的事 |
| [`docs/DEVELOPMENT.md`](docs/DEVELOPMENT.md) | 设计原则、实验记录、代码结构、哪些验证过哪些没有 |
| [`examples/`](examples/) | 配置文件、词表、领域提示的示例 |
| [`CONTRIBUTING.md`](CONTRIBUTING.md) | 怎么报问题、怎么提交改动 |

### 依赖和致谢

koelrc 建立在这些项目之上：

- [faster-whisper](https://github.com/SYSTRAN/faster-whisper) 和 [CTranslate2](https://github.com/OpenNMT/CTranslate2)：语音识别的推理。
- [TransWithAI/whisper-ja-1.5B-ct2](https://huggingface.co/TransWithAI/whisper-ja-1.5B-ct2)：默认的日语识别模型，转换自 [efwkjn/whisper-ja-1.5B](https://huggingface.co/efwkjn/whisper-ja-1.5B)。两边都没有声明许可协议。
- [TransWithAI/Whisper-Vad-EncDec-ASMR-onnx](https://huggingface.co/TransWithAI/Whisper-Vad-EncDec-ASMR-onnx)：针对 ASMR 的人声检测模型（MIT），用 [ONNX Runtime](https://onnxruntime.ai/) 运行。
- [GalTransl](https://github.com/GalTransl/GalTransl)：随包附带了它的两个词典（GPL-3.0），用来矫正常见的识别错误、统一通用译名。出处和版本见 [`SOURCES.md`](src/koelrc/data/galtransl/SOURCES.md)。
- [anthropic](https://github.com/anthropics/anthropic-sdk-python) 和 [openai](https://github.com/openai/openai-python) 的官方 Python SDK：调用校对后端。
- [PyAV](https://github.com/PyAV-Org/PyAV)、[RapidFuzz](https://github.com/rapidfuzz/RapidFuzz)、[platformdirs](https://github.com/tox-dev/platformdirs)。可选的假名读音用 [pykakasi](https://codeberg.org/miurahr/pykakasi)。
- 可选的离线兜底用 [SakuraLLM](https://github.com/SakuraLLM/SakuraLLM) 的翻译模型，经 [LM Studio](https://lmstudio.ai/) 运行，默认关闭。

模型权重都不在本仓库里，需要自己下载，各自受上游协议约束。

### 之后的计划

- 跟着上游依赖的最新稳定版走：每周自动用最新版本重装并自检，发现不兼容就修。[`constraints-known-good.txt`](constraints-known-good.txt) 记着一组实际跑通过的版本，最新版装出来不能用时可以退回它。
- 在更多的作品和机器上验证，包括 Linux。
- 还没做、可能会做的功能见 [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) 第 3 节。

### 开发和贡献

遇到问题或有建议，欢迎开 [issue](https://github.com/Br1an3349/koelrc/issues)。报错时请附上 `koelrc doctor --json` 的输出，注意不要贴出 key。

想改代码先读 [`docs/DEVELOPMENT.md`](docs/DEVELOPMENT.md) 和 [`CONTRIBUTING.md`](CONTRIBUTING.md)。测试不联网，也不需要显卡：

```text
pip install -e ".[dev]"
python -m pytest -q
```

### 许可

Copyright (C) 2026 Br1an3349

本项目以 GPL-3.0-or-later 发布，全文见 [`LICENSE`](LICENSE)。随包附带的 GalTransl 词典是 GPL-3.0。识别模型、人声检测模型等权重不在本仓库里，和本项目代码的协议无关。
