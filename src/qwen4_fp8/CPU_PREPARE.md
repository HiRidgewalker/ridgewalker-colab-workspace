# 阶段一：CPU 运行时下载与校验模型

本阶段仅在 **Colab CPU 运行时**执行，不挂载 GPU、不安装 `torch`/`vllm`，避免消耗 A100 计算单元。

## 1. 启动 CPU Server、挂载 Drive 并打开远程终端

1. 在 VS Code 打开 `notebooks/colab_bootstrap.ipynb`，点击右上角 **Select Kernel → Colab → New Colab Server**，选择 **CPU** 运行时。
2. 运行其中的挂载单元格，确认输出 `Google Drive 已就绪：/content/drive/MyDrive`。
3. 按 `Cmd + Shift + P` 执行 **`Colab: Terminal`** 打开该 CPU Server 的远程终端，在终端中执行下方步骤。

## 2. 拉取代码并初始化持久化目录

```bash
if [ ! -d /content/ridgewalker-colab-workspace ]; then
  git clone https://github.com/HiRidgewalker/ridgewalker-colab-workspace.git /content/ridgewalker-colab-workspace
fi
cd /content/ridgewalker-colab-workspace
git pull
```

如未安装 `uv`，先安装一次：

```bash
command -v uv >/dev/null 2>&1 || curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"
```

初始化 Drive 目录并同步轻量 `cpu` 依赖（含 `hf` CLI、`hf-transfer`、`httpx`）：

```bash
export UV_CACHE_DIR=/content/drive/MyDrive/ridgewalker-colab-workspace/.cache/uv
uv sync --frozen --extra cpu
uv run --extra cpu python setup_workspace.py
```

## 3. 下载并校验 `Qwen/Qwen4-35B-A3B-FP8`

> 若模型需要访问令牌或希望提升下载限速，请通过运行时环境变量传入 `export HF_TOKEN="你的token"`（切勿写入代码或仓库）。

### 方式 A：由 `prepare.py` 编排（推荐，自动检查空间 + 调用 `hf download` + 校验分片并写清单）

```bash
cd /content/ridgewalker-colab-workspace
uv run --extra cpu python -m src.qwen4_fp8.prepare
```

### 方式 B：手工执行 `hf` CLI 后再由 `prepare.py` 校验并生成清单

```bash
cd /content/ridgewalker-colab-workspace
HF_HUB_ENABLE_HF_TRANSFER=1 uv run --extra cpu hf download Qwen/Qwen4-35B-A3B-FP8 \
  --local-dir /content/drive/MyDrive/ridgewalker-colab-workspace/models/Qwen4-35B-A3B-FP8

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

即可在 Colab 中将运行时切换为 **A100 40GB GPU**，继续按 [GPU_RUN.md](GPU_RUN.md) 执行。
