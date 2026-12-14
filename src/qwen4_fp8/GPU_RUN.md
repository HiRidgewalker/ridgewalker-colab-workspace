# 阶段二：GPU 运行时环境准备、启动服务与对话

本阶段在 **Colab GPU 运行时**执行（支持 **A100 80GB**、**G4 / RTX PRO 6000 96GB** 及 **A100 40GB**）。前提是已完成 [CPU_PREPARE.md](CPU_PREPARE.md) 中的模型下载与校验；GPU 启动流程**不会**自动重新下载模型。

## 1. 启动 GPU Server、挂载 Drive 并打开远程终端

切换运行时后 `/content` 会重置：
1. 在 VS Code 打开 `notebooks/colab_bootstrap.ipynb`，点击右上角 **Select Kernel → Colab → New Colab Server**：
   - 显卡选择：**`A100`**（通常分配 80GB，部分资源池为 40GB）或 **`G4`**（RTX PRO 6000 Blackwell 96GB，原生支持 FP8/NVFP4）。
   - 机器形态：**务必选择 `High-RAM`**（需承载约 20.5 GB 的 Engram CPU offload 词表）。
   - 驱动/运行时版本：选择 **Latest**（兼容 CUDA 12.8+）。
2. 运行挂载单元格确认 `/content/drive/MyDrive` 就绪。
3. 按 `Cmd + Shift + P` 执行 **`Colab: Terminal`** 打开该 GPU Server 的远程终端，拉取代码仓库：

```bash
if [ ! -d /content/ridgewalker-colab-workspace ]; then
  git clone https://github.com/HiRidgewalker/ridgewalker-colab-workspace.git /content/ridgewalker-colab-workspace
fi
cd /content/ridgewalker-colab-workspace
git pull

export PATH="$HOME/.local/bin:$PATH"
command -v uv >/dev/null 2>&1 || curl -LsSf https://astral.sh/uv/install.sh | sh
```

## 2. 同步 GPU（CUDA + vLLM）依赖环境

使用 Colab 本地盘默认 `uv` 缓存安装（**不要**将 `UV_CACHE_DIR` 指向 Google Drive FUSE，否则锁文件会报 `Operation not permitted`）：

```bash
unset UV_CACHE_DIR
uv sync --frozen --extra cpu --extra gpu
uv run --extra cpu python setup_workspace.py
```

校验显卡显存与 vLLM 版本：

```bash
nvidia-smi
uv run --extra cpu --extra gpu vllm --version
```

> 如当前锁定的 `vllm` 稳定版尚未包含 Qwen4 最新修复，可按需在 GPU 运行时使用预发布版本重新解析：`uv sync --prerelease=allow --extra cpu --extra gpu`。

## 3. 启动 vLLM 服务

### 3.1 推荐先查看 Dry-Run 启动命令

```bash
cd /content/ridgewalker-colab-workspace
uv run --extra cpu --extra gpu python -m src.qwen4_fp8.serve start --dry-run
```

### 3.2 A100 80GB / G4 96GB 推荐启动命令

显存充裕，无需 `--cpu-offload-gb`，可直接放宽上下文到 `32768` 并关闭 `--enforce-eager` 开启 CUDA Graph 提速：

```bash
cd /content/ridgewalker-colab-workspace
uv run --extra cpu --extra gpu python -m src.qwen4_fp8.serve start \
  --max-model-len 32768 \
  --max-num-seqs 4 \
  --disable-eager
```

*(跑通后如希望进一步提速，可追加 `--enable-mtp` 开启多 token 预测；如果从 Google Drive 加载权重偏慢且 `df -h /content` 剩余空间 > 70 GB，可加 `--copy-to-local` 先拷到本地 SSD 再加载。)*

### 3.3 A100 40GB 保守调参（仅分到 40GB 显存时使用）

40GB 单卡显存极为紧凑，默认保守参数已开启 Engram CPU offload、`--enforce-eager`、`--max-model-len 8192`、`--max-num-seqs 1`；若仍遇到 CUDA OOM，启用 `--cpu-offload-gb` 将部分骨干权重卸载到 High-RAM：

```bash
cd /content/ridgewalker-colab-workspace
uv run --extra cpu --extra gpu python -m src.qwen4_fp8.serve start \
  --cpu-offload-gb 8 \
  --max-model-len 4096 \
  --gpu-memory-utilization 0.90
```

如仍不足，可将 `--cpu-offload-gb` 调至 `12` 或 `16`。

### 3.4 查看服务状态与日志

`serve.py start` 会在后台托管服务，就绪后自动交还终端，可直接在同一终端查看状态和日志：

```bash
uv run --extra cpu python -m src.qwen4_fp8.serve status
tail -n 60 /content/drive/MyDrive/ridgewalker-colab-workspace/outputs/qwen4_fp8/serve.log
```

## 4. 启动终端多轮对话

服务就绪后直接在当前终端执行：

```bash
cd /content/ridgewalker-colab-workspace
uv run --extra cpu python -m src.qwen4_fp8.chat
```

常用参数与交互命令：
- `--hide-thinking`：隐藏模型思考过程，仅输出正文。
- `--system-prompt "你是一个严谨的中文助手"`：自定义系统提示词。
- `--keep-server`：退出对话时不自动停止 vLLM 服务（默认退出即停服）。
- 对话中支持 `/reset`（清空上下文）、`/history`（查看轮数）、`/exit` 或 `Ctrl+C` 退出。

## 5. 停止服务并释放 GPU 运行时

- 默认退出 `chat.py` 时会自动停止本项目托管的 vLLM 进程；也可手动执行：
  ```bash
  uv run --extra cpu python -m src.qwen4_fp8.serve stop
  ```
- **重要**：停止 vLLM 进程**不等于**释放 Colab GPU 分配。使用结束后请务必在 VS Code 命令面板执行 **`Colab: Remove Server`**（或在 Colab 网页端断开并删除运行时 / 切回 CPU），防止继续消耗 GPU 额度。
