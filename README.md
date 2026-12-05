# koelrc

koelrc makes Chinese subtitles for Japanese audio works such as audio dramas, ASMR and doujin voice works. Speech is transcribed locally on an NVIDIA GPU, an LLM service of your choice proofreads and translates it, and the result is saved as an LRC file next to each audio file. This is a preview release; the docs are in Chinese, and installation is meant to be done by a coding agent following `AGENTS.md`.

koelrc 给日语音频作品（广播剧、ASMR、同人音声）做中文字幕。名字是 koe（日语的「声」）加 LRC（字幕文件的格式）。识别在你自己的电脑上跑，校对和翻译交给你选的大模型服务，做好的 LRC 字幕放在音频文件旁边，支持 LRC 的播放器能直接显示。

它是给会用 Claude Code 这类 AI 助手、但自己不写代码的人准备的：安装和日常使用都可以交给你的 agent。现在是预览版。

## 安装：把这句话发给你的 agent

```text
把这个仓库的 AGENTS.md 读一遍，按里面的步骤把 koelrc 装好，直到 koelrc doctor 全部通过；需要我决定的事先问我。
```

koelrc 没有安装程序，也不会自己下载模型。你的 agent 会读仓库里的 `AGENTS.md`，装 Python 包、下载识别模型、写配置文件，每做完一步跑一次 `koelrc doctor`，全部通过才算装好。

中途它会停下来问你几件事：

- 用不用默认的识别模型（它的上游没有声明许可协议，见下面的「已知限制」）；
- 校对和翻译用哪家服务，key 从哪来；
- 音乐库在哪，先做哪一部；
- 允不允许往音乐库里写字幕文件。

## 开始之前你需要有什么

- 一台带 NVIDIA 显卡的电脑，以及 Python 3.11 或更新版本。默认配置最多要约 12.5 GB 空闲显存（作品词表越长占得越多，没有词表时约 9 GB）；换成省显存的配置，4.5–6.5 GB 就够，所以 8 GB 显存的卡也能跑。用哪种配置，`koelrc doctor` 会按你的显卡给建议。两个识别用的模型加起来约 3.2 GB 硬盘空间。
- 一个用来校对和翻译的大模型服务的 key。Anthropic 协议的服务、任何 OpenAI 兼容的服务都可以，也可以是你自己电脑上跑的模型。本项目不附带、也不推荐任何服务商，产生的费用由你自己承担。

## 装好之后怎么用

最省事的是直接跟 agent 说「给某某目录里的这部作品做字幕」，它会照 `AGENTS.md` 跑这条命令：

```
koelrc sub "<作品目录>"
```

这一条命令会做几件事：作品里已有的 vtt/srt 字幕直接转成 LRC；同一内容有好几个版本（比如有音效和无音效）时，只挑一个来识别；识别、校对、翻译，在工作目录的 `out/` 下同时导出单语中文 `.lrc` 和日汉双语 `.srt`；最后把 `.lrc` 写到对应音频旁边，每个版本的目录都写一份。

它只新建字幕，或者覆盖它自己上次写的那份；你已有的字幕不会被动到。第一次用可以加 `--no-writeback`：这时它不往音乐库里写任何文件，导出的字幕先只放在工作目录里，看过没问题，再按它打印的提示写回。

`koelrc status "<音乐库根目录>"` 列出整个库里哪些作品还缺字幕。

人名、地名和作品里的专门用语最容易出错。想提高这部分的准确率，可以在这部作品的工作目录里放一份作品背景 `context.md` 和一份词表 `glossary.tsv`（写法见 `AGENTS.md` 第 8 节）。注意 `koelrc sub` 会一路直接跑完云端校对，事后再补这两个文件重跑会重新计费；需要加词表时，建议先跑 `koelrc prepare`（或 `koelrc run --until asr` 免费识别并生成专名候选），放好文件后再跑校对。

## 它是怎么工作的

```
音频 ─► 本地识别（日文）─► 规则清洗 ─► 大模型校对 + 翻译 ─► LRC 写到音频旁边
                                          │ 被拒答或出错
                                          └─► 换配置里的下一个后端；都不行就保留日文原文
```

常见的做法是识别完直接一句一句翻译。这样识别听错的字，尤其是同音的人名和专有名词，会原样被翻错，模型也看不到前后的对话。koelrc 让识别只负责听写，然后把 60 行一段、带上前后几行、连同词表和作品背景交给大模型，让它先改掉听错的字再翻译。每段结果回来后逐行核对行号，对不上就重试、拆小或换后端。

词表分几层：随包附带的社区词典、系列词表、作品词表、你自己的偏好，后面的覆盖前面的。同一部作品的多个版本只识别、校对一次，字幕再分发到每个版本的目录。

细节见 `docs/ARCHITECTURE.md`。

## 现在的状态和已知限制

这是预览版，下面这些请在用之前知道。

- 只在一台机器上测过：Windows，一张 16 GB 显存的 NVIDIA 显卡，作品也只试过很少几部。Linux 和 macOS 没有测过。
- 效果只在一部作品上系统地比较过，所以这里不给准确率之类的数字。测出来的方向是：起作用的主要是长上下文、词表，以及针对题材写给模型的提示（配置里的 `hints_file`）；给模型附上假名读音没有测出帮助，所以默认关掉；省显存的精度在测过的两轨上，错误率和默认精度基本一样。同一套配置跑两次，结果也会有起伏。实验记录在 `docs/DEVELOPMENT.md`。
- 校对请求可能被模型服务拒答，各家对内容的限制不一样。被拒的部分会交给配置里的下一个后端；都不行，这些行就保留日文原文，并列在工作目录的 `review.md` 里。本项目不提供绕过服务商内容审核的办法。
- 两种协议的后端都在真实接口上跑通过。但 OpenAI 兼容协议只测了一个本机服务；各家云端的 OpenAI 兼容接口支持的参数不完全一样，都还没有测过。
- 默认识别模型的上游没有声明许可协议，用不用由你自己决定。不用的话可以在配置文件 `[asr]` 段设 `engine = "medium"` 换成 faster-whisper 的通用 medium 模型，但两者的效果没有认真比较过（见 `AGENTS.md` 第 4 节）。本仓库不分发任何模型权重。
- 安装步骤只在 Windows 上完整走通过一遍（由一个没见过本仓库的 agent 照 `AGENTS.md` 装）。`koelrc doctor` 在 Windows 上会检查显卡运行库 cuBLAS，在 Linux 上不检查；显卡这一侧装没装对，最终要靠第一次识别来验证。

## 之后的计划

- 跟着上游依赖的最新稳定版走：每周自动用最新版本重装并自检，发现不兼容就修；仓库里的 `constraints-known-good.txt` 记着一组实际跑通过的版本，最新版装出来不能用时可以退回它。
- 在更多的作品和机器上验证，包括 Linux。
- 还没做、可能会做的功能见 `docs/ARCHITECTURE.md` 第 3 节。

## 许可和来源

Copyright (C) 2026 Br1an3349

本项目以 GPL-3.0-or-later 发布，全文见 `LICENSE`。

随包附带了 GalTransl 项目的两个词典（GPL-3.0），用来矫正常见的识别错误、统一通用译名，出处和版本见 `src/koelrc/data/galtransl/SOURCES.md`。

识别模型、人声检测模型等权重不在本仓库里，各自受上游协议约束，和本项目代码的协议无关。

## 反馈和参与开发

遇到问题或有建议，欢迎开 issue。想改代码的话先读 `docs/DEVELOPMENT.md`。测试不联网，也不需要显卡：

```
pip install -e ".[dev]"
python -m pytest -q
```
