# 阶段一：CPU 运行时下载与校验模型

本阶段仅在 **Colab CPU 运行时**执行，不挂载 GPU、不安装 `torch`/`vllm`，避免消耗显卡计算单元。

> **执行原则**：下方每个代码块**逐条单独执行**，确认上一步成功再跑下一步，不要把多步命令一次性粘贴在一起。

---

## 1. 启动 CPU Server、挂载 Drive 并打开终端

1. 在 VS Code 打开 `notebooks/colab_bootstrap.ipynb`，点击右上角 **Select Kernel → Colab → New Colab Server**，选择 **CPU** 运行时。
2. 运行挂载单元格，确认输出 `Google Drive 已就绪：/content/drive/MyDrive`。
3. 按 `Cmd + Shift + P` 执行 **`Colab: Terminal`** 打开远程终端。

---

## 2. 安装并进入 `tmux`（防止单终端阻塞与断网中断）

先检查或安装 `tmux`：

```bash
command -v tmux >/dev/null 2>&1 || (apt-get update && apt-get install -y tmux)
```

新建或接入名为 `qwen4-cpu` 的会话：

```bash
tmux new -A -s qwen4-cpu
```

进入 `tmux` 后开启鼠标滚动（方便翻历史输出）：

```bash
tmux set -g mouse on
```

> 常用键位（先按 `Ctrl+b` 松开再按下一键）：`c` 新建窗口查看进度、`n` 切换窗口、`d` 后台挂起（断网不断任务，回来用 `tmux a -t qwen4-cpu` 接回）。

---

## 3. 拉取代码并准备 `uv`

克隆或更新代码仓库到 `/content` 本地临时盘：

```bash
if [ ! -d /content/ridgewalker-colab-workspace ]; then
  git clone https://github.com/HiRidgewalker/ridgewalker-colab-workspace.git /content/ridgewalker-colab-workspace
fi
cd /content/ridgewalker-colab-workspace && git pull
```

检查并按需安装 `uv`（先配置 `PATH` 再检查）：

```bash
export PATH="$HOME/.local/bin:$PATH"
command -v uv >/dev/null 2>&1 || curl -LsSf https://astral.sh/uv/install.sh | sh
```

确认取消 `UV_CACHE_DIR`（禁止指向 Google Drive FUSE，否则缓存锁会报 `Operation not permitted`）：

```bash
unset UV_CACHE_DIR
```

同步轻量 `cpu` 依赖（仅 19 个小包，不含 `torch`/`vllm`）：

```bash
uv sync --frozen --extra cpu
```

校验 Google Drive 挂载并初始化持久化目录：

```bash
uv run --no-sync python setup_workspace.py
```

---

## 4. 下载并校验 `Qwen/Qwen4-35B-A3B-FP8`

> 若需提升下载限速或访问受限仓库，可在当前终端先执行 `export HF_TOKEN="你的token"`（切勿写入代码或仓库）。

### 方式 A：由 `prepare.py` 编排（推荐，自动检查空间 + `hf download` + `hf cache verify` + 写清单）

```bash
uv run --no-sync python -m src.qwen4_fp8.prepare
```

下载期间如进度条停顿，可按 `Ctrl+b` 再按 `c` 开新 `tmux` 窗口观察本地盘与 Drive 目录增长（如 Drive 已用空间持续增加，说明 FUSE 正在后台刷盘，耐心等待即可）：

```bash
df -h / /content /content/drive/MyDrive
ls -lh /content/drive/MyDrive/ridgewalker-colab-workspace/models/Qwen4-35B-A3B-FP8
```

### 方式 B：低并发安全续传（如写入 Drive FUSE 长时间卡顿）

关闭高并发 `hf-xet` / `hf-transfer` 并限制单并发续传（已下完的分片会自动跳过）：

```bash
HF_HUB_DISABLE_XET=1 HF_HUB_ENABLE_HF_TRANSFER=0 uv run --no-sync hf download Qwen/Qwen4-35B-A3B-FP8 \
  --local-dir /content/drive/MyDrive/ridgewalker-colab-workspace/models/Qwen4-35B-A3B-FP8 \
  --max-workers 1
```

全部下完后，执行官方哈希校验：

```bash
uv run --no-sync hf cache verify Qwen/Qwen4-35B-A3B-FP8 \
  --local-dir /content/drive/MyDrive/ridgewalker-colab-workspace/models/Qwen4-35B-A3B-FP8 \
  --fail-on-missing-files
```

最后写入准备清单（供 GPU 阶段校验）：

```bash
uv run --no-sync python -m src.qwen4_fp8.prepare --check-only --skip-hf-verify
```

---

## 5. 核对完成状态

看到输出 `CPU 阶段模型准备完成` 且存在以下文件后，即可切换到 GPU 运行时，继续按 [GPU_RUN.md](GPU_RUN.md) 执行：

```text
/content/drive/MyDrive/ridgewalker-colab-workspace/models/Qwen4-35B-A3B-FP8/prepare_manifest.json
```
