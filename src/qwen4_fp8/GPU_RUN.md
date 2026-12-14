# 阶段二：A100 40GB GPU 运行时环境准备、启动服务与对话

本阶段在 **Colab A100 40GB GPU 运行时**执行。前提是已完成 [CPU_PREPARE.md](CPU_PREPARE.md) 中的模型下载与校验；GPU 启动流程**不会**自动重新下载模型。

## 1. 启动 A100 GPU Server、挂载 Drive 并打开远程终端

切换运行时后 `/content` 会重置：
1. 在 VS Code 打开 `notebooks/colab_bootstrap.ipynb`，点击右上角 **Select Kernel → Colab → New Colab Server**，选择 **A100 40GB GPU** 运行时。
2. 运行挂载单元格确认 `/content/drive/MyDrive` 就绪。
3. 按 `Cmd + Shift + P` 执行 **`Colab: Terminal`** 打开该 GPU Server 的远程终端，然后拉取代码仓库：

```bash
if [ ! -d /content/ridgewalker-colab-workspace ]; then
  git clone https://github.com/HiRidgewalker/ridgewalker-colab-workspace.git /content/ridgewalker-colab-workspace
fi
cd /content/ridgewalker-colab-workspace
git pull

command -v uv >/dev/null 2>&1 || curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"
```

## 2. 同步 GPU（CUDA + vLLM）依赖环境

复用 Drive 中的 `UV_CACHE_DIR` 以加速跨运行时恢复（`.venv` 建在 `/content` 临时盘）：

```bash
export UV_CACHE_DIR=/content/drive/MyDrive/ridgewalker-colab-workspace/.cache/uv
uv sync --frozen --extra cpu --extra gpu
uv run --extra cpu python setup_workspace.py
```

校验显卡与 vLLM 版本：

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

### 3.2 后台启动服务（面向 A100 40GB 默认保守参数）

默认启用：Engram CPU offload（20B 词表放主机 RAM）、`--enforce-eager`、`--max-model-len 8192`、`--max-num-seqs 1`、关闭 MTP。

```bash
cd /content/ridgewalker-colab-workspace
uv run --extra cpu --extra gpu python -m src.qwen4_fp8.serve start
```

### 3.3 针对单卡 A100 40GB 的常见调参

- **如果遇到 CUDA OOM**（FP8 骨干权重约 38–40 GB，40GB 单卡极为紧凑）：启用 `--cpu-offload-gb` 将部分权重卸载到 Colab High-RAM（约 83.5 GB），并可进一步收紧上下文：
  ```bash
  uv run --extra cpu --extra gpu python -m src.qwen4_fp8.serve start \
    --cpu-offload-gb 8 \
    --max-model-len 4096 \
    --gpu-memory-utilization 0.90
  ```
  如仍不足，可将 `--cpu-offload-gb` 调至 `12` 或 `16`。
- **如果从 Drive 加载权重过慢**（且 `/content` 临时盘剩余空间大于 65 GB）：加 `--copy-to-local` 先复制到 `/content/models/` 再启动。
- **查看状态与日志**：
  ```bash
  uv run --extra cpu python -m src.qwen4_fp8.serve status
  tail -n 60 /content/drive/MyDrive/ridgewalker-colab-workspace/outputs/qwen4_fp8/serve.log
  ```

## 4. 启动终端多轮对话

服务就绪后执行：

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
- **重要**：停止 vLLM 进程**不等于**释放 Colab GPU 分配。使用结束后请务必在 Colab 界面执行 **断开并删除运行时** 或切回 **CPU 运行时**，防止继续消耗 GPU 额度。
