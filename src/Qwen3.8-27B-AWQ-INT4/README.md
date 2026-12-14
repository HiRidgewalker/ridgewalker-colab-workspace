# 在 Colab 上运行 Qwen3.8-27B-AWQ-INT4

先在本机将本工程推送到 GitHub 的 `main` 分支，再在 Colab 拉取代码。当前使用 [cyankiwi/Qwen3.8-27B-AWQ-INT4](https://huggingface.co/cyankiwi/Qwen3.8-27B-AWQ-INT4)，权重仅在第 1 章手动执行下载脚本时写入 Google Drive。

该模型的 [config.json](https://huggingface.co/cyankiwi/Qwen3.8-27B-AWQ-INT4/blob/main/config.json) 沿用 `qwen3_5` 架构标识，下载日志中的仓库名应为 `cyankiwi/Qwen3.8-27B-AWQ-INT4`。

此版本约 21 GB。单卡 L4 的显存比较紧张，遇到缓存空间不足时，按[第 2 章](02-serve/README.md)尝试将部分权重放到 CPU 内存。

## 1. 在本机检查会话并挂载 Drive

本机需已登录 Colab CLI，且 SSH 别名 `colab` 指向 `colab-session`。先在本机终端检查会话。

```bash
colab status -s colab-session
```

已有可用会话时跳过创建。仅在会话不存在时申请 L4，等待 `Session READY`。

```bash
colab new -s colab-session --gpu L4
```

每次新建虚拟机后挂载一次 Google Drive，按提示在浏览器中授权。

```bash
colab drivemount -s colab-session
```

在本机登录同一台虚拟机。已经打开该会话的网页终端时，可以直接在其中执行第 2 步。

```bash
ssh colab
```

## 2. 在 Colab 从 GitHub 拉取代码

新虚拟机上首次拉取时执行下列命令。私有仓库需先在 Colab 配好 GitHub 读取权限。

```bash
git clone --depth 1 --branch main https://github.com/HiRidgewalker/ridgewalker-colab-workspace.git /content/ridgewalker-colab-workspace
```

同一台虚拟机已克隆过仓库时，跳过上面的命令，更新代码即可。

```bash
git -C /content/ridgewalker-colab-workspace pull --ff-only
```

进入模型工程根目录。后续两章的远端命令都从这里执行。

```bash
cd /content/ridgewalker-colab-workspace/src/Qwen3.8-27B-AWQ-INT4
```

## 3. 在 Colab 准备环境

确认 Drive 已挂载并能访问 `MyDrive`。若检查失败，回本机完成挂载后再继续。

```bash
mountpoint /content/drive && ls -ld /content/drive/MyDrive
```

检查工具，已显示路径的工具可跳过安装。

```bash
command -v uv tmux
```

缺少 `uv` 时执行[官方安装命令](https://docs.astral.sh/uv/getting-started/installation/)，并让当前终端和新建的 `tmux` 会话找到它。

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

```bash
export PATH="$HOME/.local/bin:$PATH"
```

缺少 `tmux` 时在 Colab 的 root 终端执行。

```bash
apt-get update && apt-get install -y tmux
```

首次运行章节命令时，`uv` 根据 [.python-version](.python-version) 和 [uv.lock](uv.lock) 准备 Python 3.13 和 `.venv`。只有第 2 章需要安装 GPU 依赖。

## 4. 选择下一步

- 首次使用 `cyankiwi`、仅有旧版单文件权重或上次下载中断，进入[第 1 章，下载模型并查看日志](01-download/README.md)。
- Drive 中的 `models/Qwen3.8-27B-AWQ-INT4/cyankiwi/` 已有完整权重，进入[第 2 章，启动 vLLM 并从本机调用](02-serve/README.md)。

SSH 断开后可重新登录并连接原来的 `tmux` 会话。虚拟机释放后，工程、环境和进程会消失。重建时重复上面三步，Drive 中的权重和日志可继续使用。
