# 阶段二：GPU 运行时环境准备、启动服务与对话

本阶段在 **Colab GPU 运行时**执行（支持 **A100 80GB**、**G4 / RTX PRO 6000 96GB** 及 **A100 40GB**）。前提是已完成 [CPU_PREPARE.md](CPU_PREPARE.md) 中的模型下载与校验；GPU 启动流程**不会**自动重新下载模型。

> **执行原则**：
> 1. 下方每个代码块**逐条单独执行**，不要把下载依赖与启动命令粘贴在一起跑；
> 2. GPU 阶段装好 `.venv` 后，后续所有 `uv run` 均使用 **`uv run --no-sync`**，避免 `uv` 误卸载已安装的 GPU 依赖包。

---

## 1. 启动 GPU Server、挂载 Drive 并打开终端

切换运行时后 `/content` 会重置：
1. 在 VS Code 打开 `notebooks/colab_bootstrap.ipynb`，点击右上角 **Select Kernel → Colab → New Colab Server**：
   - 显卡选择：**`A100`**（通常分配 80GB，部分资源池为 40GB）或 **`G4`**（RTX PRO 6000 Blackwell 96GB）。
   - 机器形态：**务必选择 `High-RAM`**（需承载约 20.5 GB 的 Engram CPU offload 词表）。
   - 驱动/运行时版本：选择 **Latest**（兼容 CUDA 12.8+）。
2. 运行挂载单元格确认 `/content/drive/MyDrive` 已挂载。
3. 按 `Cmd + Shift + P` 执行 **`Colab: Terminal`** 打开远程终端。

---

## 2. 安装并进入 `tmux`（多窗口监控 + 避免卡死主终端）

先检查或安装 `tmux`：

```bash
command -v tmux >/dev/null 2>&1 || (apt-get update && apt-get install -y tmux)
```

新建或接入名为 `qwen4-gpu` 的会话：

```bash
tmux new -A -s qwen4-gpu
```

开启鼠标滚动支持：

```bash
tmux set -g mouse on
```

> 推荐窗口分工（按 `Ctrl+b` 再按 `c` 新建窗口，`Ctrl+b` 再按 `0`/`1`/`2` 切换，`Ctrl+b` 再按 `d` 后台挂起）：
> - 窗口 `0`：装环境、启停服务与对话；
> - 窗口 `1`：`watch -n 2 nvidia-smi` 实时看显存与 GPU 利用率；
> - 窗口 `2`：`tail -f /content/drive/MyDrive/ridgewalker-colab-workspace/outputs/qwen4_fp8/serve.log` 看服务日志。

---

## 3. 拉取代码并准备 `uv`

克隆或更新代码仓库：

```bash
if [ ! -d /content/ridgewalker-colab-workspace ]; then
  git clone https://github.com/HiRidgewalker/ridgewalker-colab-workspace.git /content/ridgewalker-colab-workspace
fi
cd /content/ridgewalker-colab-workspace && git pull
```

检查并按需安装 `uv`：

```bash
export PATH="$HOME/.local/bin:$PATH"
command -v uv >/dev/null 2>&1 || curl -LsSf https://astral.sh/uv/install.sh | sh
```

确认取消 `UV_CACHE_DIR`（使用 Colab 本地盘缓存，禁止指向 Google Drive FUSE）：

```bash
unset UV_CACHE_DIR
```

---

## 4. 准备 GPU（CUDA + vLLM）虚拟环境（二选一）

### 方式 A：已有 Drive `.venv` 备份时，30 秒极速恢复（推荐）

如果你此前按第 5 节备份过 `.venv` 压缩包，直接流式解压即可跳过重新下载 201 个包：

```bash
command -v zstd >/dev/null 2>&1 || (apt-get update && apt-get install -y zstd)
```

```bash
zstd -dc -T0 /content/drive/MyDrive/ridgewalker-colab-workspace/envs/qwen4_gpu_venv_py313.tar.zst \
  | tar -C /content/ridgewalker-colab-workspace -xf -
```

### 方式 B：首次运行，在线安装依赖（带 `-v` 实时输出进度）

在 `tmux` 窗口 `0` 中单独执行：

```bash
uv sync --frozen --extra cpu --extra gpu -v
```

> 安装期间可按 `Ctrl+b` 再按 `c` 开新窗口观察 `~/.cache/uv` 与 `.venv` 体积变化；若某个大包连接假死超过 3 分钟，按 `Ctrl+C` 重跑同一命令即可复用本地缓存继续。
> 如需尝试最新预发布版 `vllm`，改用 `uv sync --prerelease=allow --extra cpu --extra gpu -v`。

---

## 5. （可选，强烈推荐）首次装好后打包 `.venv` 到 Drive

只需执行一次，后续每次新开 A100 可直接用第 4 节「方式 A」在 20–40 秒内恢复完整环境：

```bash
command -v zstd >/dev/null 2>&1 || (apt-get update && apt-get install -y zstd)
```

```bash
mkdir -p /content/drive/MyDrive/ridgewalker-colab-workspace/envs
tar -C /content/ridgewalker-colab-workspace -cf - .venv \
  | zstd -T0 -3 -o /content/drive/MyDrive/ridgewalker-colab-workspace/envs/qwen4_gpu_venv_py313.tar.zst
```

---

## 6. 校验环境与显卡规格

校验 Drive 持久化目录（使用 `--no-sync`，不触碰已装好的 GPU 包）：

```bash
uv run --no-sync python setup_workspace.py
```

检查显卡型号与显存容量（确认是 A100 80GB、G4 96GB 还是 A100 40GB）：

```bash
nvidia-smi
```

检查 `vllm` 版本：

```bash
uv run --no-sync vllm --version
```

---

## 7. 启动 vLLM 服务

### 7.1 先看一眼 Dry-Run 命令（可选）

```bash
uv run --no-sync python -m src.qwen4_fp8.serve start --dry-run
```

### 7.2 A100 80GB / G4 96GB 推荐启动命令

显存充裕，无需 `--cpu-offload-gb`，直接放宽上下文到 `32768` 并开启 CUDA Graph 提速：

```bash
uv run --no-sync python -m src.qwen4_fp8.serve start \
  --max-model-len 32768 \
  --max-num-seqs 4 \
  --disable-eager
```

*(跑通后如需进一步提速，可追加 `--enable-mtp`；如从 Drive 读权重偏慢且 `df -h /content` 剩余空间 > 70 GB，可追加 `--copy-to-local` 先拷到本地 SSD 再加载。)*

### 7.3 A100 40GB 保守调参（仅分到 40GB 显存时使用）

40GB 单卡显存极为紧凑，如默认启动遇 CUDA OOM，启用 `--cpu-offload-gb` 将部分骨干权重卸载到 High-RAM（仍不足可调至 `12` 或 `16`）：

```bash
uv run --no-sync python -m src.qwen4_fp8.serve start \
  --cpu-offload-gb 8 \
  --max-model-len 4096 \
  --gpu-memory-utilization 0.90
```

### 7.4 查看状态与实时日志

可在 `tmux` 新窗口中运行：

```bash
uv run --no-sync python -m src.qwen4_fp8.serve status
```

```bash
tail -f /content/drive/MyDrive/ridgewalker-colab-workspace/outputs/qwen4_fp8/serve.log
```

---

## 8. 启动终端多轮对话

服务就绪后执行：

```bash
uv run --no-sync python -m src.qwen4_fp8.chat
```

常用参数与交互命令：
- `--hide-thinking`：隐藏模型思考过程，仅输出正文。
- `--system-prompt "你是一个严谨的中文助手"`：自定义系统提示词。
- `--keep-server`：退出对话时不自动停止 vLLM 服务（默认退出即停服）。
- 对话中支持 `/reset`（清空上下文）、`/history`（查看轮数）、`/exit` 或 `Ctrl+C` 退出。

---

## 9. 停止服务并释放 GPU 运行时

默认退出 `chat.py` 时会自动停止本项目托管的 vLLM 进程；如需手动停止：

```bash
uv run --no-sync python -m src.qwen4_fp8.serve stop
```

- **重要**：停止 vLLM 进程**不等于**释放 Colab GPU 分配。使用结束后请务必在 VS Code 命令面板执行 **`Colab: Remove Server`**（或在 Colab 网页端断开并删除运行时 / 切回 CPU），防止继续消耗 GPU 额度。
