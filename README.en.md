<p align="center"><picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/hero-en-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="docs/assets/hero-en-light.svg">
  <img alt="koelrc: koe · LRC" src="docs/assets/hero-en-light.svg" width="840">
</picture></p>

<p align="center"><strong>Chinese LRC subtitles for Japanese audio dramas, ASMR and doujin voice works: transcribed locally, proofread and translated by an LLM.<br>Let an AI assistant set it up from one sentence, or configure it yourself.</strong></p>

<p align="center"><a href="README.md">简体中文</a> | <strong>English</strong></p>

<p align="center">
  <img alt="status: preview" src="https://img.shields.io/badge/status-preview-orange">
  <a href="LICENSE"><img alt="license: GPL-3.0-or-later" src="https://img.shields.io/badge/license-GPL--3.0--or--later-blue"></a>
  <a href="https://github.com/Br1an3349/koelrc/actions/workflows/tests.yml"><img alt="tests" src="https://github.com/Br1an3349/koelrc/actions/workflows/tests.yml/badge.svg"></a>
</p>

The name koelrc is koe (Japanese for "voice") plus LRC, the subtitle format. It only creates a new `.lrc` with the same name as each audio file. Subtitles you already have are left alone, and on a first run you can look at the plan before anything is written to your library.

This page is a translation of the [Chinese README](README.md). If the two disagree, the Chinese one is correct. The rest of the documentation, including `AGENTS.md`, is in Chinese, and so are the tool's messages.

| You are | Start here |
|---|---|
| Someone who uses an AI coding assistant such as Claude Code and would rather not type commands | [Install](#install): send it one sentence |
| Installing by hand | [Manual install](#manual-install) |
| An agent installing this for a user | [`AGENTS.md`](AGENTS.md) |
| Here to change the code | [`docs/DEVELOPMENT.md`](docs/DEVELOPMENT.md) |

> [!IMPORTANT]
> This is a preview release. It has been tested on one Windows machine (RTX 5070 Ti with 16 GB of VRAM, 48 GB of RAM), on very few works. Linux and macOS are untested. Please read [Known limitations](#known-limitations) before using it.

---

## Part 1: for users

### What it does

Run one command on a work, and each audio file gets an `.lrc` beside it that any player with LRC support can show:

```text
work folder/
├── 01 はじまり.mp3
├── 01 はじまり.lrc      ← new
├── 02 ふたりの時間.mp3
└── 02 ふたりの時間.lrc  ← new
```

(The file names are made up.)

Many pipelines transcribe and then translate line by line. koelrc adds a proofreading step in between. It sends the transcript to an LLM 60 lines at a time, with the surrounding lines, a glossary and a description of the work, and asks the model to fix misheard words before translating. Audio has no picture to check against, and these works are full of soft speech and whispers, so recognition often writes a name or a proper noun as a different word with the same reading. The proofreading step is mainly there for those.

The table below is an **illustration** written to show the idea. It is not output from a real run, and the work, the names and the lines are invented.

| Japanese as recognized | Translated line by line | Proofread, then translated | What was misheard |
|---|---|---|---|
| **滴**さん、いらっしゃい。今日の**配線**、いい香りですよ | **水滴**小姐，欢迎光临。今天的**布线**很香哦 | **雫**小姐，欢迎光临。今天的**烘焙**很香哦 | The name 雫 (Shizuku) came out as 滴, which has the same reading; 焙煎 (roasting) came out as 配線 (wiring) |
| 喫茶**風邪鼻**の**築温器**、まだ動くんですね | 茶馆**感冒鼻子**的**筑温器**还能动呢 | **风花**茶馆的**留声机**还能转呢 | The café name 風花 came out as 風邪鼻 ("cold nose"); 蓄音機 (gramophone) came out as a word that does not exist |
| **黒背**さんが**新空間**を換えてくれたから | 因为**黑背**先生换了**新空间** | 因为**黑濑**先生帮忙换了**真空管** | The surname 黒瀬 (Kurose) came out as 黒背; 真空管 (vacuum tube) came out as 新空間 ("new space") |

The `.lrc` written next to the audio looks like this (also an example):

```text
[00:12.40]雫小姐，欢迎光临。
[00:16.85]今天的烘焙很香哦。
[00:24.45]风花茶馆的留声机还能转呢。
[00:28.80]因为黑濑先生帮忙换了真空管。
```

Results vary from work to work, and this page gives no accuracy figure. [Known limitations](#known-limitations) explains why.

It also takes care of a few other things:

- Existing vtt/srt subtitles in the work are converted to LRC and are not transcribed again.
- When the same content exists in several versions (with and without sound effects, different formats), it is transcribed once and the subtitles are copied to every version's folder.
- If a run fails halfway, running the same command again skips the tracks that are already finished, and they are not billed again. The track that was in progress when the run stopped, and any passages whose proofreading failed last time, are sent again.

### What you need

- A computer with an NVIDIA GPU and Python 3.11 or newer. The default settings need up to about 12.5 GB of free VRAM. The low-memory settings need 4.5 to 6.5 GB, so an 8 GB card should work. That is worked out from measurements on a 16 GB card; it has not been tried on an 8 GB card. `koelrc doctor` suggests settings for your card.
- About 3.2 GB of disk space for the two recognition models.
- An API key for an LLM service, used for proofreading and translation. Any service that speaks the Anthropic protocol or is OpenAI-compatible will do, including a model running on your own machine or elsewhere on your network. koelrc is not tied to any provider. You choose the service and the model, and you pay for what you use.

> [!NOTE]
> A note from the author: in our own use, MiniMax M3.1 Flash and Claude Haiku 5.5 have given the best value for money and the fewest refusals among the models we tried. That is only our experience, and we would like to hear yours.

### Install

koelrc has no installer and does not download models by itself. Your AI coding assistant does the installation:

1. Get the repository onto your computer.

   ```text
   git clone https://github.com/Br1an3349/koelrc
   ```

2. Open your assistant in that folder and send it this sentence. It is in Chinese because `AGENTS.md` is; an English request works too.

   ```text
   把这个仓库的 AGENTS.md 读一遍，按里面的步骤把 koelrc 装好，直到 koelrc doctor 全部通过；需要我决定的事先问我。
   ```

   In English: "Read AGENTS.md in this repository and install koelrc by following it, until `koelrc doctor` passes everything. Ask me first about anything I need to decide."

3. Answer its questions and wait for it to finish:
   - whether to use the default recognition model (its upstream declares no license, see [Known limitations](#known-limitations));
   - which service to use for proofreading and translation, and where the key comes from;
   - where your music library is and which work to do first;
   - whether it may write subtitle files into your library.

The assistant installs the Python packages, downloads the recognition models and writes the config file, running `koelrc doctor` after each step. The install counts as done when every check passes and one real track has been transcribed.

### Usage

The easiest way is to tell your assistant "make subtitles for the work in such-and-such folder". It will run:

```text
koelrc sub "<work folder>"
```

On a first run, add `--no-writeback`. The subtitles then stay in the working directory and nothing in your library is touched. Once you have looked at them, write them back as the output tells you to.

```text
koelrc sub "<work folder>" --no-writeback
koelrc writeback --work "<working directory>" --dry-run    # show the plan only
koelrc writeback --work "<working directory>"              # write the files
```

To see which works in your library still lack subtitles:

```text
koelrc status "<library root>"
```

To get names and proper nouns right more often, put a description of the work (`context.md`) and a glossary (`glossary.tsv`) in that work's working directory. [`AGENTS.md` section 8](AGENTS.md#8-提高专名准确率可选) explains the format. The order matters: `koelrc sub` runs straight through proofreading, so adding these files afterwards and rerunning is billed again. If you want a glossary, transcribe first (`koelrc run --until asr`, which runs locally and costs nothing), add the files, then run the proofreading.

### Which files it touches

| Where | What happens |
|---|---|
| Next to each audio file | Creates an `.lrc` with the same name, or overwrites the one it wrote last time if nobody has edited it since |
| Subtitles you already have (`.lrc`, `.srt`, `.vtt`) | Not changed, not deleted |
| Audio files | Read only |
| Working directory (under the user data directory; `koelrc doctor` prints the path) | Transcripts, caches, the exported Chinese `.lrc` and bilingual Japanese/Chinese `.srt`, and `review.md` for spot checks |

### Cost and privacy

- Recognition runs on your own computer. No audio is uploaded.
- Proofreading and translation send text to the LLM service you configured: the transcribed lines, the description of the work, the glossary, and the script if you supplied one. With a model on your own machine, none of it leaves the machine.
- The cost depends on the length of the work and the model you pick, so no figure is given here. Token usage for every run is logged in `_proof_usage.jsonl` in the working directory, and if you put prices in the config it estimates the spend.
- After you change the glossary, the description or the domain hints, the affected tracks are proofread again and billed again. If you change none of these and only rerun the same command, finished tracks are not billed again; only the track that was interrupted and the passages that failed last time are sent again.

### Known limitations

| What you see | Why | What to do |
|---|---|---|
| Names and proper nouns are mistranslated or inconsistent | Recognition heard them as ordinary words that sound the same, and the model was never given the right spelling | Write a `context.md` and a `glossary.tsv` for the work ([`AGENTS.md` section 8](AGENTS.md#8-提高专名准确率可选)) |
| Some lines are still in Japanese | Every backend refused those lines, or every request failed. Services differ in what content they accept | The lines are listed in `review.md` in the working directory. You can add a second backend to the config to take over. koelrc offers no way around a provider's content moderation |
| Recognition runs out of VRAM | With a long glossary the default settings need up to about 12.5 GB free | Run `koelrc doctor` and change `[asr]` in the config as it suggests |
| Two runs with the same settings give slightly different results | LLM output varies from run to run | This is expected. The variation we measured is in [`docs/DEVELOPMENT.md`](docs/DEVELOPMENT.md), section 2 |
| No accuracy figures here | Quality has been compared systematically on one work only, which is too little to promise anything | The experiments and the method are in [`docs/DEVELOPMENT.md`](docs/DEVELOPMENT.md), section 2. You can measure on your own works |
| Unknown whether it works on Linux or macOS | Untested. On Linux, `koelrc doctor` does not check the GPU runtime libraries either | After installing, transcribe one real track and go by that. See [`AGENTS.md` section 7](AGENTS.md#7-给一部作品做字幕) |
| A cloud OpenAI-compatible service may reject some parameters | The OpenAI-compatible protocol has been tested against one local server only, and providers do not all accept the same parameters | Try `koelrc doctor --test-backend` first. Please open an issue if it fails |
| The default recognition model has no stated license | Its upstream declares none | Whether to use it is your decision. To avoid it, set `engine = "medium"` under `[asr]` in the config to use the general faster-whisper model `Systran/faster-whisper-medium` (about 1.5 GB, MIT according to its model card; see [`AGENTS.md` section 4](AGENTS.md#4-模型) for where to put it). The two have not been properly compared |

### FAQ

<details>
<summary>Can I use it without an NVIDIA GPU?</summary>

You can set `device = "cpu"` in the config, but this recognition model is very slow on a CPU. We have not measured how slow.
</details>

<details>
<summary>Is 8 GB of VRAM enough?</summary>

It should be, going by the measurements, but it has not been tried on an 8 GB card. The low-memory settings (`compute_type = "int8_float16"`, `batch_size = 4`) need about 4.5 GB free. That figure is the increase in VRAM use measured on a 16 GB card, plus a 0.5 GB margin. On the two tracks we tested, their error rate was about the same as the default settings. The full table is in [`AGENTS.md` section 5](AGENTS.md#5-显存和识别参数).
</details>

<details>
<summary>Can I avoid cloud services entirely?</summary>

Yes. Configure a local OpenAI-compatible server (llama.cpp or LM Studio, for example) as a backend. We tried one local model of about 35B parameters. With thinking on, its results were close to a small cloud model, but it was roughly an order of magnitude slower. With thinking off, it made more lines worse than it fixed. That was a single test, so treat it as a rough guide.
</details>

<details>
<summary>Will it overwrite subtitles I made myself?</summary>

No. koelrc keeps a hash of every file it writes and only overwrites its own files that nobody has edited since. `koelrc writeback --dry-run` shows which files it would create, overwrite or skip.
</details>

<details>
<summary>Which audio formats work? Can I get bilingual subtitles?</summary>

mp3, wav, m4a, flac, ogg and opus. The file written next to the audio is a Chinese-only LRC. A bilingual Japanese/Chinese SRT is also exported to `out/` in the working directory. Bilingual LRC is not implemented.
</details>

<details>
<summary>Why is there no pip install koelrc?</summary>

For now it installs from this repository's source only. It is not on PyPI.
</details>

---

## Part 2: for agents and the curious

### For agents

The full instructions for installing and using koelrc are in [`AGENTS.md`](AGENTS.md): the command for each step, what to ask the user first, and how to tell what went wrong. `koelrc doctor --json` decides whether the install is correct, and every failed check says how to fix it.

### Manual install

This is an outline. The details, and what to do when a step fails, are in [`AGENTS.md`](AGENTS.md).

```text
git clone https://github.com/Br1an3349/koelrc
cd koelrc
python -m venv .venv
.venv\Scripts\activate            # Linux / macOS: source .venv/bin/activate
pip install -e ".[asr]"
koelrc doctor
```

If the latest versions of the dependencies do not work together, fall back to a set recorded in the repository that is known to work: `pip install -e ".[asr]" -c constraints-known-good.txt`.

Then supply the two things `koelrc doctor` asks for:

1. Model files. koelrc does not download models. Put the two models (about 3.2 GB in total) in the models directory that `doctor` reports. The repository names and required files are in [`AGENTS.md` section 4](AGENTS.md#4-模型).
2. A config file. It goes in the user config directory that `doctor` reports, under the name `config.toml`. It needs at least one proofreading backend:

   ```toml
   [backend.main]
   protocol = "anthropic"               # or "openai" (any OpenAI-compatible service)
   model = "claude-haiku-4-5-20251001"  # an example; use the ID of the model you picked
   api_key_env = "ANTHROPIC_API_KEY"    # name of the environment variable holding the key
   ```

   Keep the key in an environment variable or a separate key file, not in the config. For an OpenAI-compatible service on your machine or LAN that needs no key, set `protocol = "openai"` and `base_url`, and leave both key options out. Multiple backends, low-VRAM recognition settings and the other options are in the commented [`examples/config.example.toml`](examples/config.example.toml).

When `koelrc doctor` passes, check local recognition on one track. This step uses no network and costs nothing.

```text
koelrc prepare "<work folder>" --dry-run
koelrc prepare "<work folder>"
koelrc run --work "<working directory>" --until asr
```

### How it works

<p align="center"><picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/architecture-en-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="docs/assets/architecture-en-light.svg">
  <img alt="How koelrc processes a work: work folder, prepare, local recognition, LLM proofreading and translation, export, write next to the audio" src="docs/assets/architecture-en-light.svg" width="840">
</picture></p>

- Recognition uses [faster-whisper](https://github.com/SYSTRAN/faster-whisper) with a Whisper model tuned for Japanese and a voice activity detector tuned for ASMR. It runs in a separate process that loads the model once per work and frees the VRAM when it exits.
- The cleanup rules drop empty lines, common hallucinated sentences, runs of repeated lines and low-confidence segments with no speech. Dropped lines are kept on record so you can trace them.
- Proofreading and translation happen in one request: 60 lines per chunk, with 8 lines before and 4 after as read-only context, plus the description of the work and the glossary. Line numbers in the reply are checked one by one. On a mismatch koelrc retries, splits the chunk in half, or moves to the next backend.
- The glossary has four layers: the bundled community dictionaries, a series glossary, a work glossary and your own preferences. Later layers override earlier ones.
- Each stage saves its result to disk with a hash of its inputs, and a rerun skips every stage whose inputs have not changed.

Design details are in [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md). The comparison experiments behind the defaults (what helped, what did not, and how much each option saves) are in section 2 of [`docs/DEVELOPMENT.md`](docs/DEVELOPMENT.md). Measured VRAM figures for each recognition setting are in [`AGENTS.md` section 5](AGENTS.md#5-显存和识别参数).

### Commands

| Command | What it does |
|---|---|
| `koelrc sub <work folder>` | Everything in one go: prepare, transcribe, proofread and translate, write back |
| `koelrc status <library root>` | Lists which audio files in each work still lack subtitles (read only) |
| `koelrc prepare <work folder>` | Step 1: converts existing vtt/srt to LRC and writes the recognition plan |
| `koelrc run --work <working directory>` | Step 2: transcribes, cleans, proofreads and translates, and exports to the working directory |
| `koelrc writeback --work <working directory>` | Step 3: writes the LRC files next to the audio |
| `koelrc glossary --work <working directory>` | Lists candidate proper nouns from the description and the transcript (offline) |
| `koelrc convert <input> <output>` | Converts a single vtt/srt file to LRC |
| `koelrc doctor` | Checks the config, model files and GPU environment (read only, offline by default) |

<details>
<summary>Options of <code>koelrc run</code></summary>

| Option | Default | What it does |
|---|---|---|
| `--until asr` | off | Stops after recognition and cleanup. Calls no cloud model and needs no proofreading config |
| `--from-cache` | off | Does not read the audio. Reruns proofreading, translation and export from the saved transcript |
| `--audio <file>…` | the audio that `prepare` selected | Names audio files directly. Subtitles exported this way cannot be written back with `writeback` |
| `--engine {whisper-ja-b,whisper-ja,medium}` | `[asr] engine` in the config | Local recognition model |
| `--vad {asmr,silero,builtin}` | `asmr` | Voice activity detection |
| `--proofread <backend>` | the `chain` in the config | Puts this backend first, with the rest of `chain` as fallbacks. `none` skips proofreading and translates with local Sakura |
| `--translator {proofread,sakura}` | `proofread` | `proofread`: the proofreading model also translates. `sakura`: local Sakura produces the Chinese |
| `--script-dir <dir>` | none | Folder of scripts as UTF-8 text files named by track number. At most the first 20000 characters per track are used |
| `--force <stages>` | none | Ignores the cache for these stages, comma separated: `asr,clean,proofread,translate`. Redoing `proofread` is billed again |
| `--kana` | off | Also sends hiragana readings to the proofreading model (install `.[kana]` first). It showed no clear benefit in our tests |
| `--brief` | off | Prints one summary line per track |
| `--keep-loaded` | off | Leaves the local Sakura model loaded after use |

`koelrc <command> --help` has the full description of each command (in Chinese).
</details>

### Documentation

All of these are in Chinese.

| File | Contents |
|---|---|
| [`AGENTS.md`](AGENTS.md) | Full install and usage steps, written for an agent acting for the user |
| [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) | Data flow, stage files, how each mechanism is designed, and what is out of scope |
| [`docs/DEVELOPMENT.md`](docs/DEVELOPMENT.md) | Design principles, experiment notes, code layout, what has and has not been verified |
| [`examples/`](examples/) | Example config file, glossary and domain hints |
| [`CONTRIBUTING.md`](CONTRIBUTING.md) | How to report a problem and how to submit a change |

### Dependencies and credits

koelrc is built on these projects:

- [faster-whisper](https://github.com/SYSTRAN/faster-whisper) and [CTranslate2](https://github.com/OpenNMT/CTranslate2) for speech recognition inference.
- [TransWithAI/whisper-ja-1.5B-ct2](https://huggingface.co/TransWithAI/whisper-ja-1.5B-ct2), the default Japanese recognition model, converted from [efwkjn/whisper-ja-1.5B](https://huggingface.co/efwkjn/whisper-ja-1.5B). Neither repository declares a license.
- [TransWithAI/Whisper-Vad-EncDec-ASMR-onnx](https://huggingface.co/TransWithAI/Whisper-Vad-EncDec-ASMR-onnx), a voice activity detector for ASMR (MIT), run with [ONNX Runtime](https://onnxruntime.ai/).
- [GalTransl](https://github.com/GalTransl/GalTransl). Two of its dictionaries (GPL-3.0) are bundled to correct common recognition errors and to keep common translations consistent. Their origin and version are recorded in [`SOURCES.md`](src/koelrc/data/galtransl/SOURCES.md).
- The official Python SDKs from [anthropic](https://github.com/anthropics/anthropic-sdk-python) and [openai](https://github.com/openai/openai-python), which call the proofreading backends.
- [PyAV](https://github.com/PyAV-Org/PyAV), [RapidFuzz](https://github.com/rapidfuzz/RapidFuzz) and [platformdirs](https://github.com/tox-dev/platformdirs). The optional kana readings use [pykakasi](https://codeberg.org/miurahr/pykakasi).
- The optional offline fallback uses a [SakuraLLM](https://github.com/SakuraLLM/SakuraLLM) translation model run through [LM Studio](https://lmstudio.ai/). It is off by default.

No model weights are in this repository. You download them yourself, and each is covered by its upstream terms.

### Plans

- Keep up with the latest stable releases of the dependencies. A weekly job reinstalls with the newest versions and runs the self-checks, and incompatibilities get fixed as they appear. [`constraints-known-good.txt`](constraints-known-good.txt) records a set of versions that is known to work, to fall back on when the newest ones do not.
- Verify on more works and more machines, including Linux.
- Features that are not built yet and may be are listed in [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md), section 3.

### Development and contributing

If you hit a problem or have a suggestion, please open an [issue](https://github.com/Br1an3349/koelrc/issues). For errors, attach the output of `koelrc doctor --json`, and take care not to paste an API key.

Before changing code, read [`docs/DEVELOPMENT.md`](docs/DEVELOPMENT.md) and [`CONTRIBUTING.md`](CONTRIBUTING.md). The tests need neither network nor GPU:

```text
pip install -e ".[dev]"
python -m pytest -q
```

### License

Copyright (C) 2026 Br1an3349

koelrc is released under GPL-3.0-or-later. The full text is in [`LICENSE`](LICENSE). The bundled GalTransl dictionaries are GPL-3.0. Recognition and voice detection model weights are not part of this repository and are not covered by this project's license.
