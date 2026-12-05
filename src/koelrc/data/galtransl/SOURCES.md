# GalTransl 社区词典（随包附带）

本目录的词典文件取自 [GalTransl/GalTransl](https://github.com/GalTransl/GalTransl)，原样复制、未作修改。

Copyright (c) xd2333 and GalTransl contributors

上游词典协议为 GPL-3.0（见上游仓库根目录 `LICENSE`）。本项目原创代码以 `GPL-3.0-or-later` 许可，连同本目录 `GPL-3.0` 词典一起分发时，整体遵循 GNU GPL v3.0。

| 本目录文件 | 上游路径 | 上游 commit | 取回日期 |
|---|---|---|---|
| `galtransl_h_correction_pre.txt` | `Dict/01H字典_矫正_译前.txt` | `8720118477e91c13f1d6af07d429028996130256` | 2026-12-05 |
| `galtransl_gpt.txt` | `Dict/GPT字典.txt` | `8720118477e91c13f1d6af07d429028996130256` | 2026-12-05 |

用途：

- `galtransl_h_correction_pre.txt`：识别结果送校对前的常见误识矫正（`koelrc/fixes.py`）。
- `galtransl_gpt.txt`：通用译名对照，按出现情况附进校对提示词（`koelrc/glossary.py`）。

格式：原文与译文之间用 Tab 或 `|` 分隔，`//` 开头为注释。

更新方法：从上游同一路径取新版本覆盖，并更新上表的 commit 和日期。如果改动了词条内容，需在此注明改了什么。
