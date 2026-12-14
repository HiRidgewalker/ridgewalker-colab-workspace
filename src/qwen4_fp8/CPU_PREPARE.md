# 阶段一：CPU 运行时下载与校验模型

本阶段仅在 **Colab CPU 运行时**执行，不挂载 GPU、不安装 `torch`/`vllm`，避免消耗显卡计算单元。

## 1. 启动 CPU Server、挂载 Drive 并打开远程终端

1. 在 VS Code 打开 `notebooks/colab_bootstrap.ipynb`，点击右上角 **Select Kernel → Colab → New Colab Server**，选择 **CPU** 运行时。
2. 运行其中的挂载单元格，确认输出 `Google Drive 已就绪：/content/drive/MyDrive`。
3. 按 `Cmd + Shift + P` 执行 **`Colab: Terminal`** 打开该 CPU Server 的远程终端，在终端中执行下方步骤。

> 提示：同一台 Colab Server 默认只提供一个终端通道；如需同时查看日志/磁盘状态，建议先在终端内启动 `tmux`，或在已连到同一 Server 的 Notebook 中用 `!` 执行查询命令。

## 2. 拉取代码并安装轻量 `cpu` 依赖

```bash
if [ ! -d /content/ridgewalker-colab-workspace ]; then
  git clone https://github.com/HiRidgewalker/ridgewalker-colab-workspace.git /content/ridgewalker-colab-workspace
fi
cd /content/ridgewalker-colab-workspace
git pull
```

检查并按需安装 `uv`（先将 `$HOME/.local/bin` 加入 `PATH` 再检测）：

```bash
export PATH="$HOME/.local/bin:$PATH"
command -v uv >/dev/null 2>&1 || curl -LsSf https://astral.sh/uv/install.sh | sh
```

同步轻量 `cpu` 依赖并初始化持久化目录（使用 Colab 本地盘默认 `uv` 缓存，**不要**将 `UV_CACHE_DIR` 指向 Google Drive FUSE，否则锁文件会报 `Operation not permitted`）：

```bash
unset UV_CACHE_DIR
uv sync --frozen --extra cpu
uv run --extra cpu python setup_workspace.py
```

## 3. 下载并校验 `Qwen/Qwen4-35B-A3B-FP8`

> 若希望提升下载限速或访问受限仓库，请通过运行时环境变量传入 `export HF_TOKEN="你的token"`（切勿写入代码或仓库）。

### 方式 A：由 `prepare.py` 编排（推荐，自动检查空间 + `hf download` + `hf cache verify` + 写清单）

```bash
cd /content/ridgewalker-colab-workspace
uv run --extra cpu python -m src.qwen4_fp8.prepare
```

### 方式 B：手工低并发续传（如写入 Drive FUSE 时卡顿/阻塞）

- 写入 Google Drive FUSE 时，前期高速下载会先攒在 Colab 本地 FUSE 缓冲中，随后前台进度条可能短暂阻塞等待后台上传云端；只要 Google Drive 云端已用空间持续增长，耐心等待即可。
- 如确需中断后稳妥续传（关闭高并发 `hf-xet` / `hf-transfer` 并限制单并发，已下分片自动断点续传）：

```bash
cd /content/ridgewalker-colab-workspace
HF_HUB_DISABLE_XET=1 HF_HUB_ENABLE_HF_TRANSFER=0 uv run --extra cpu hf download Qwen/Qwen4-35B-A3B-FP8 \
  --local-dir /content/drive/MyDrive/ridgewalker-colab-workspace/models/Qwen4-35B-A3B-FP8 \
  --max-workers 1

# 使用官方 CLI 校验本地目录文件哈希与缺失项
uv run --extra cpu hf cache verify Qwen/Qwen4-35B-A3B-FP8 \
  --local-dir /content/drive/MyDrive/ridgewalker-colab-workspace/models/Qwen4-35B-A3B-FP8 \
  --fail-on-missing-files

# 校验本地分片完整性并写入 prepare_manifest.json（供 GPU 阶段核对）
uv run --extra cpu python -m src.qwen4_fp8.prepare --check-only --skip-hf-verify
```

## 4. 核对完成状态

看到输出 `CPU 阶段模型准备完成` 且生成了：

```text
/content/drive/MyDrive/ridgewalker-colab-workspace/models/Qwen4-35B-A3B-FP8/prepare_manifest.json
```

即可切换到 GPU 运行时，继续按 [GPU_RUN.md](GPU_RUN.md) 执行。
