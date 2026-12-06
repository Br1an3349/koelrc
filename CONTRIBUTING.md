# 参与 koelrc

koelrc 还在预览阶段，欢迎报问题和提改动。English issues and pull requests are welcome too.

## 报问题

开 [issue](https://github.com/Br1an3349/koelrc/issues) 时请带上：

- `koelrc doctor --json` 的完整输出；
- 你运行的那条命令，以及报错的原文；
- 操作系统、显卡型号、Python 版本。

几件事请留意：

- 不要贴出 API key。`doctor` 的输出里没有 key，但配置文件和终端历史里可能有。
- `doctor` 的输出里有绝对路径，路径里通常带着你的系统用户名（比如 `C:\Users\<用户名>\...`）。贴之前把用户名换掉。
- 需要贴字幕或台词来说明问题时，只贴能说明问题的那几行。

## 改代码

先读 [`docs/DEVELOPMENT.md`](docs/DEVELOPMENT.md)，里面有设计原则、代码结构，以及哪些验证过、哪些没有。

```text
pip install -e ".[dev]"
python -m pytest -q
```

测试不联网，也不需要显卡。提交之前请确认它们全部通过，新的行为请配上测试。

几条约定：

- 测试、示例和文档里的台词、作品名、音轨标题、词表条目，都用编造的中性内容，不放真实作品的内容。
- 不提交 key、本机路径和个人词表。
- 不默认绑定某一家服务商：模型和 key 的来源由用户在配置里写明。
- 不收绕过服务商内容审核的提示词。
- 提交信息用 [Conventional Commits](https://www.conventionalcommits.org/) 的写法，例如 `fix: ...`、`feat: ...`、`docs: ...`。

识别、显存、真实接口这几类改动没法靠单元测试验证，请在说明里写清你实际跑过什么、没跑过什么。

## 许可

提交的改动和项目一样，以 GPL-3.0-or-later 发布。
