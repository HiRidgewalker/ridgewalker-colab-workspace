# 第 1 章，在 Colab 下载模型到 Google Drive

先按[工程首页](../README.md)挂载 Drive、拉取代码并准备工具。在 **Colab 终端**执行本章命令。[cyankiwi/Qwen3.8-27B-AWQ-INT4](https://huggingface.co/cyankiwi/Qwen3.8-27B-AWQ-INT4/tree/main) 约 21 GB，请为下载预留足够空间。

本版使用独立的 `models/Qwen3.8-27B-AWQ-INT4/cyankiwi/` 子目录。旧版单文件权重会保留在原处。若已完整下载此版本，可直接读[第 2 章](../02-serve/README.md)。

## 1. 进入工程并新建下载会话

```bash
cd /content/ridgewalker-colab-workspace/src/Qwen3.8-27B-AWQ-INT4
```

```bash
tmux new-session -s qwen-download -c "$PWD"
```

看到新的终端提示符后，在该窗口继续。若会话已存在，按第 3 步重连，避免重复下载。

## 2. 手动运行下载脚本

运行 [download.py](download.py)。这一步只安装下载依赖。脚本检查 Drive 后，通过 Hugging Face Python API 获取文件清单，先核对权重索引，再逐个下载同一提交的其余文件。

```bash
uv run --locked python -u 01-download/download.py
```

终端会显示提交版本、文件序号、文件大小和实时进度。大文件使用 Xet 时，`downloading bytes` 表示网络传输，`reconstructing file` 表示文件重建。两项进度可能不同。

## 3. 分离、查看日志或重连

先按 `Ctrl+B`，松开后按小写 `d`。回到 Colab 外层终端后查看追加日志。

```bash
tail -f /content/drive/MyDrive/ridgewalker-colab-workspace/logs/Qwen3.8-27B-AWQ-INT4/download.log
```

持续传输时约每 10 秒记录一次字节数和平均速度，有可靠总大小时还会记录预计剩余时间。按 `Ctrl+C` 退出 `tail`，下载继续。

回到下载窗口查看实时输出。

```bash
tmux attach-session -t qwen-download
```

如需中止下载，在下载窗口按 `Ctrl+C`。失败时查看日志末尾的文件名、警告和异常堆栈。解决问题后重新执行第 2 步，Hugging Face 会复用可用的本地文件。

## 4. 确认完成

本次日志末尾应显示“下载完成”、文件总数和总耗时。脚本会核对每个文件的大小。目录中应有 `config.json`、`tokenizer.json`、`model.safetensors.index.json` 和从 `model-00001-of-00005.safetensors` 到 `model-00005-of-00005.safetensors` 的 5 个分片。

```bash
ls -lh /content/drive/MyDrive/ridgewalker-colab-workspace/models/Qwen3.8-27B-AWQ-INT4/cyankiwi/
```

在下载窗口回到提示符后，关闭该窗口。

```bash
exit
```

准备启动服务时，进入[第 2 章，部署与调用](../02-serve/README.md)。
