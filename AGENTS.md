# 给 agent 的说明：替用户安装和使用 koelrc

你正在帮一位用户安装或使用 `koelrc`：给日语音频作品（广播剧、ASMR）生成中文字幕的命令行工具。流程是本地识别 → 规则清洗 → 大模型校对并翻译 → 把 LRC 字幕写到音频旁边。

这份说明假设用户不写代码，由你来执行命令。工具本身不下载模型、没有安装向导：**怎么装由你决定，装得对不对由 `koelrc doctor` 判断。**

| 你要做的事 | 看哪里 |
|---|---|
| 第一次安装 | 第 1–6 节，然后是第 7 节的「先单独验证本地识别」，最后是第 10 节 |
| 已经装好，给一部作品做字幕 | 第 7 节 |
| 人名、专有名词译得不准 | 第 8 节 |
| `doctor` 不通过，或者运行时报错 | 第 1 节（怎么读 `doctor` 的输出）和第 7 节的常见情况表 |
| 改代码 | 第 11 节 |

## 1. 判断标准

```
koelrc doctor --json
```

输出是一个 JSON 文档。`ok` 为 `true`（退出码 0）说明能静态检查的都过了：配置、依赖、模型文件、显卡运行库、显存。**真正装好的判据是第 7 节的「先单独验证本地识别」跑通**，那一步不花钱。`ok` 不为 `true` 时看 `checks` 里 `status` 为 `fail` 的条目：`message` 说明哪里不对，`fix` 说明该怎么修，`data` 里有期望的路径、仓库名、缺的文件等结构化字段。`warn` 不影响结论，但要读一下它说的后果。

每做完一步就跑一次。不带 `--json` 是给人看的版本。`doctor` 默认不联网。

## 2. 开始之前要问用户的事

下面几件事你不能替用户决定：

1. **是否使用默认识别模型。** 默认模型 `whisper-ja-1.5B-ct2` 的上游没有声明许可协议（见第 4 节）。向用户说明这一点；如果用户决定不用，可以在配置文件 `[asr]` 段设 `engine = "medium"` 改用 faster-whisper 的通用 medium 模型（此时 `koelrc doctor` 与 `koelrc sub` 均按 `medium` 模型工作，不需要下载 `whisper-ja-1.5B-ct2`）。
2. **校对和翻译用哪个模型服务，key 从哪来。** koelrc 不附带、不推荐任何服务商。可以是 Anthropic 协议的服务，也可以是任何 OpenAI 兼容的服务，包括用户本机跑的模型。会产生费用的话，费用由用户承担。
3. **音乐库在哪**，以及先处理哪一部作品。
4. **是否接受工具往音乐库里写文件。** koelrc 只会在音频旁边新建同名 `.lrc`，或覆盖它自己上次写的；用户已有的字幕不会碰。第一次建议先只看计划（见第 7 节）。

另外请向用户说明：不同服务商对内容的限制不同，校对请求可能被拒答。被拒的部分 koelrc 会换配置里的下一个后端重试，都不行就保留日文原文并在 `review.md` 里列出来。

## 3. 安装

要求：Python 3.11 或更新；默认配置需要一块 NVIDIA 显卡（显存要求见第 5 节）。

在仓库根目录，建议先建一个虚拟环境，然后：

```
pip install -e ".[asr]"
```

`[asr]` 带上本地识别需要的包（faster-whisper、onnxruntime 等）。装完后，在这个虚拟环境里 `koelrc` 命令可用；也可以用 `python -m koelrc`。

**装出来不能用时的退路。** 依赖都只写了下限，平时装到的是各自的最新版。如果最新版之间出了不兼容（`koelrc doctor` 的 `asr.decode` 失败，或识别时报依赖相关的错），可以退回仓库里记录的一组实际跑通过的版本：

```
pip install -e ".[asr]" -c constraints-known-good.txt
```

那份文件开头写着它是在什么系统和 Python 版本上验证的。

本工具目前只从这个仓库的源码安装，PyPI 上没有它。

**显卡运行库**：识别需要 NVIDIA 的 cuBLAS 和 cuDNN。

- Windows：不用另外装。`[asr]` 已经带上 `nvidia-cublas-cu12`，koelrc 识别时会自己把它加进搜索路径；cuDNN 随 CTranslate2 的 Windows 包自带（2026-12-05 在 CTranslate2 4.9.2 上确认）。`koelrc doctor` 的 `asr.cublas` 一条会检查它在不在。
- Linux：没有测过。按 faster-whisper 官方 README 的 GPU 一节装（https://github.com/SYSTRAN/faster-whisper ），`doctor` 在 Linux 上不检查这一项。

`koelrc doctor` 的 `asr.decode` 一条会实际解码一小段音频，能查出「包都装了但版本不兼容」的情况。显卡这一侧最终要靠第 7 节的 `--until asr` 验证。

## 4. 模型

模型放在模型目录下，每个模型一个子目录。模型目录的实际位置看 `koelrc doctor` 的 `paths.models_dir`（可以用环境变量 `KOELRC_MODELS_DIR` 或配置文件的 `[paths] models_dir` 改）。

| 用途 | 子目录名 | Hugging Face 仓库 | 必须有的文件 | 大小 | 许可协议 |
|---|---|---|---|---|---|
| 识别（默认） | `whisper-ja-1.5B-ct2` | `TransWithAI/whisper-ja-1.5B-ct2` | `model.bin`、`config.json`、`tokenizer.json`、`vocabulary.json`、`preprocessor_config.json` | 约 3.1 GB | **上游没有声明**。它转换自 `efwkjn/whisper-ja-1.5B`，那边也没有声明 |
| 人声检测（默认，必需） | `asmr-vad-onnx` | `TransWithAI/Whisper-Vad-EncDec-ASMR-onnx` | `model.onnx` | 约 0.12 GB | MIT（模型卡标注） |

以上信息在 2026-12-05 核对过。用什么方式取这些文件由你决定。注意：

- 权重文件必须是真正的文件，不是 Git LFS 的指针文件。
- 放好后跑 `koelrc doctor`：`asr.model.whisper-ja` 和 `asr.model.asmr-vad` 两条的 `data.state` 应为 `ok`。不通过时 `state` 会是 `missing_dir`（目录不存在）、`incomplete`（缺文件，`missing` 里列出）或 `too_small`（权重文件太小）。
- 2026-12-05 核对的权重文件大小：`model.bin` 是 3087284237 字节，`model.onnx` 是 119137398 字节。`doctor` 会对照这两个数，对不上给 `warn`（可能下载没完成，也可能上游更新了模型）。
- 每个文件都可以用 `https://huggingface.co/<仓库>/resolve/main/<文件名>` 直接下载，也可以用 Hugging Face 的命令行工具。

用户不接受默认识别模型时：在配置文件的 `[asr]` 段加一行 `engine = "medium"`（单次运行也可传 `koelrc run --engine medium`），改用 faster-whisper 的通用 medium 模型。它放在模型目录的 `faster-whisper-medium` 子目录下，取自 Hugging Face 仓库 `Systran/faster-whisper-medium`（`openai/whisper-medium` 转换成的 CTranslate2 格式），必须有的文件是 `model.bin`、`config.json`、`tokenizer.json`、`vocabulary.txt`，约 1.5 GB，模型卡标注的许可是 MIT（2026-12-06 核对；`model.bin` 是 1527906378 字节）。`tokenizer.json` 不能省：缺了它，faster-whisper 加载时会联网去取别的分词器。设好 `engine = "medium"` 后，`koelrc doctor` 会改为检查 `faster-whisper-medium` 而不再要求 `whisper-ja-1.5B-ct2`，`koelrc sub` 也会按 `medium` 运行。它不是为日语专门训练的，效果没有在这个工具里和默认模型认真比较过。

## 5. 显存和识别参数

识别参数在配置文件的 `[asr]` 段，不写就是默认值（`engine = "whisper-ja-b"`、`device = "cuda"`、`compute_type = "float16"`、`batch_size = 16`）。

下面是实测的显存占用（RTX 5070 Ti，2026-12-05）。显存占用随作品词表里的专名变多而增加（它们会作为提示交给识别模型，最长 100 字），所以表里是词表填满时的**最坏情况**；没有词表或词表很短时会低不少，比如默认配置不带词表时只增加约 8.1 GB。「需要空闲」一列已经含 0.5 GB 余量，`doctor` 用的就是这一列：

| compute_type | batch_size | 识别期间显存增量（最坏情况） | 需要空闲 |
|---|---|---|---|
| `float16`（默认） | 16（默认） | 11.6 GB | 12.5 GB |
| `float16` | 8 | 7.7 GB | 8.5 GB |
| `float16` | 4 | 5.8 GB | 6.5 GB |
| `int8_float16` | 16 | 9.1 GB | 10 GB |
| `int8_float16` | 8 | 5.6 GB | 6.5 GB |
| `int8_float16` | 4 | 3.9 GB | 4.5 GB |

- 测试范围有限：只在一张显卡、一部作品上测过（前 4 轨、86 分钟音频）。
- 速度：默认配置约 47 倍实时（一部 13 轨、2.6 小时的作品识别用了约 200 秒，模型只加载一次）。批量调小会变慢，但幅度不大（批量 4 比批量 16 慢两到三成）。
- 质量：`int8_float16` 的识别文本和 `float16` 有 6–12% 的字符不同，但对照台本算出的错误率相差不到 0.6 个百分点（两轨）。可以认为省显存的代价很小，但证据只有这么多。
- 选法：让 `koelrc doctor` 的 `asr.vram` 一条通过即可。显存不够时它的 `fix` 会给出放得下的配置。
- 如果 `asr.vram` 是 `fail` 并且说「已实测的任何一组配置都放不下」，那是别的程序把显存占满了。告诉用户，由用户决定关掉那些程序、换个时间，还是改用 CPU。不要硬跑，也不要去关用户的程序。
- `device = "cpu"` 可以不用显卡，但这个模型在 CPU 上会非常慢，没有实测过耗时。

改了 `[asr]` 的参数后，已经识别过的轨会重新识别（在本地跑，不花钱）。

## 6. 配置文件

位置（按顺序找，用第一个找到的，不合并）：环境变量 `KOELRC_CONFIG` 指向的文件 → 运行时所在目录的 `koelrc.toml` → 用户配置目录下的 `config.toml`。设了 `KOELRC_CONFIG` 就必须指向一个存在的文件，否则直接报错，不会往下找。还没有配置文件时，`koelrc doctor` 的 `proofread.config` 一条会给出用户配置目录的实际路径。

写法照 `examples/config.example.toml`，那是一份带注释的完整示例。最少要有一个后端：

```toml
[backend.main]
protocol = "anthropic"            # 或 "openai"（任何 OpenAI 兼容服务）
model = "<用户选的模型 ID>"
api_key_env = "<存放 key 的环境变量名>"
```

- key 不要写进配置文件。用环境变量，或用 `api_key_file` 指向一个只有用户能读的文件。不要把 key 打印到输出里，也不要提交到任何仓库。
- 不需要 key 的 OpenAI 兼容服务（本机或局域网里的模型服务）：两个 key 项都不写，并填 `base_url`。地址不是本机回环地址时，`doctor` 会给一条 `warn` 提醒确认它确实免 key。
- 两个 key 项都不写时，SDK 会用它默认的环境变量（`OPENAI_API_KEY`、`ANTHROPIC_API_KEY`）里的 key，不管 `base_url` 指向哪里。这个 key 要发给非官方地址时，`doctor` 会给一条 `warn` 并写明发给谁。接第三方服务时，建议把 `api_key_env` 写明。
- 可以配多个后端，`[proofread] chain` 决定顺序：第一个是主后端，其余在它拒答、出错或没有 key 时依次接手。
- 配置写错时，各命令会打印「配置错误：…」并以退出码 2 结束，信息里会说是哪一项。

验证：

```
koelrc doctor                    # 不联网：配置能否解析、key 能否取到
koelrc doctor --test-backend     # 联网：对每个后端发一条两句日文的极小测试请求，会产生极少量 token 消耗
```

## 7. 给一部作品做字幕

最短的路径是一条命令：

```
koelrc sub "<作品目录>" --no-writeback
```

它会依次做三件事并打印每一步的结果：准备（已有的 vtt/srt 字幕直接转成 LRC；同一内容的多个版本只挑一个来识别）→ 识别、校对、翻译 → 导出。加了 `--no-writeback` 时不往音乐库里写任何文件：识别出来的字幕只放在工作目录，现成的 vtt/srt 也先不转。确认结果后：

```
koelrc writeback --work "<工作目录>" --dry-run    # 只看计划：会新建哪些、覆盖哪些、跳过哪些
koelrc writeback --work "<工作目录>"              # 真正写入
```

工作目录的路径在 `koelrc sub` 的输出里。用户确认可以直接写回之后，以后的作品去掉 `--no-writeback` 即可（现成的 vtt/srt 也会在那时转成 LRC）。

**第一次使用时，先单独验证本地识别**（不花钱、不联网，这一步跑通才算真正装好）：

```
koelrc prepare "<作品目录>" --dry-run
koelrc prepare "<作品目录>"
koelrc run --work "<工作目录>" --until asr
```

注意 `koelrc prepare` 不带 `--dry-run` 时，会把作品里现成的 vtt/srt 转成 LRC 写在音频旁边（已有的 `.lrc` 不动）。先用 `--dry-run` 看它打算做什么，征得用户同意再去掉。

识别失败时，输出的第一行是「本地识别失败：…」，后面跟着「怎么修」（如果是已知情况）和报错原文。常见情况：

| 现象 | 原因和处理 |
|---|---|
| 报找不到 `cublas`、`cudnn` 之类的库文件 | 显卡运行库没装对，见第 3 节 |
| `CUDA out of memory` | 显存不够，按第 5 节调 `[asr]` |
| 「配置错误：…」 | 配置文件有问题，按信息里说的改 |
| 「还没有配置校对模型」 | 没找到配置文件，见第 6 节 |
| 完成后提示有若干行没译出来 | 所有后端都拒答或失败。这些行在字幕里是日文原文，清单在工作目录的 `review.md` |

各阶段都有缓存。中途失败后重跑同一条命令，已经识别完的轨不会重新识别，已经校对完的轨不会再次请求模型。上次校对失败的段落会重新请求。

查看整个音乐库的情况：

```
koelrc status "<音乐库根目录>"
```

每次校对用了多少 token，记在工作目录的 `_proof_usage.jsonl` 里（配置里填了 `price` 的后端还会估算花费）。用户问起费用时从这里读。

## 8. 提高专名准确率（可选）

人名、地名、作品里的特殊用语是识别最容易出错的地方。可以在工作目录里放两个文件：

- **`context.md`**：作品背景，自由文本。写简介、角色、设定，最多 3000 字会被交给校对模型。可以从用户提供的作品介绍里整理。前 5 行里如果有一行 `series: <系列名>`，会加载用户词表目录里对应的系列词表。
- **`glossary.tsv`**：作品词表。格式见 `examples/glossary.example.tsv`，用 Tab 分隔，只有前两列（原文、译文）必填。

推荐的做法：

```
koelrc prepare "<作品目录>"
koelrc run --work "<工作目录>" --until asr      # 只识别
koelrc glossary --work "<工作目录>"             # 生成 glossary.propose.md：专名候选
```

读 `glossary.propose.md`，和用户一起确认哪些是专名、该怎么译，把确认的条目写进 `glossary.tsv`，然后不带 `--until` 再跑一次 `koelrc run`。词表会改变识别时的提示，所以会重新识别一次（本地，不花钱），再校对。

有台本的话，`koelrc run --script-dir <目录>` 可以把台本交给校对模型参考。文件按轨号命名（`1.txt` 对应文件名以 `01` 或 `1` 开头的轨），内容是普通文本即可。PDF 台本需要你先转成文本并按轨拆开。

全局的领域提示（某类作品里识别器常把什么听成什么）可以写成一个文件，在配置的 `[proofread] hints_file` 里指向它，写法见 `examples/hints.example.md`。修改 `context.md`、`glossary.tsv` 或领域提示之后，受影响的轨会重新校对，会再次产生费用。

## 9. 离线兜底（可选）

所有后端都失败的行，koelrc 可以交给本机的 Sakura 翻译模型（经 LM Studio）直接翻译。它只翻译、不校对识别错误。配置在 `[sakura]` 段，`enabled` 默认为 `false`（关闭时 `doctor` 会跳过该项，云端后端全部失败时也不会触碰本机的 LM Studio）。

只有显式设 `[sakura] enabled = true`（或在命令行指定 `--translator sakura` / `--proofread none`）时，koelrc 才会在需要时通过 `lms` 启动 LM Studio 服务并加载模型，这会占用显存。

想让本地模型一并承担校对，更直接的做法是把本机的 OpenAI 兼容服务配成一个普通后端，放在 `chain` 的后面。

## 10. 装完之后交给用户什么

虚拟环境、环境变量都只在你当时的终端里有效，用户下次打开新终端时是没有的。装完后请告诉用户（或写成一个启动脚本）：

- `koelrc` 可执行文件的完整路径（虚拟环境的 `Scripts\koelrc.exe` 或 `bin/koelrc`）；
- 配置文件放在哪；如果是靠 `KOELRC_CONFIG` 指过去的，建议改放到默认位置，免得每次都要设环境变量；
- 模型目录和工作目录在哪（`koelrc doctor` 的「目录」一组）；
- 以后给一部作品做字幕的那一条命令。

## 11. 如果你是来改代码的

开发文档是 `docs/DEVELOPMENT.md`。测试：`python -m pytest -q`，不联网、不需要显卡。
