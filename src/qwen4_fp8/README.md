# Qwen4-35B-A3B-FP8 Colab 工作流

本模块用于在 Google Colab 上按「**CPU 下载校验 + GPU 环境准备与 vLLM 推理 + 终端多轮对话**」两阶段运行 `Qwen/Qwen4-35B-A3B-FP8`，避免在下载约 60 GB 模型权重期间空转 GPU 配额。

## 模块结构

| 文件 | 阶段 | 职责 |
| --- | --- | --- |
| `config.py` | 通用 | 模型常量、Drive/临时盘路径、默认服务参数与领域异常 |
| `prepare.py` | **CPU 阶段** | 校验 Drive 挂载与剩余空间、调用 `hf download` 与 `hf cache verify` 下载校验模型并写入 `prepare_manifest.json`（不导入 `torch`/`vllm`） |
| `serve.py` | **GPU 阶段** | 校验模型准备清单（不自动重新下载）、探测显卡与内存、后台托管 `vllm serve` 与健康检查 |
| `chat.py` | **GPU 阶段** | 连接本机 vLLM OpenAI 兼容接口进行多轮流式对话，退出时默认停止本项目服务并提醒释放 GPU |
| `CPU_PREPARE.md` | **CPU 阶段** | Colab CPU 运行时可直接复制执行的下载与校验步骤 |
| `GPU_RUN.md` | **GPU 阶段** | Colab A100（80GB/40GB）或 G4（96GB）运行时可直接复制执行的环境安装、启服、对话与收尾步骤 |

## 前置资源要求

- **Google Drive 可用空间**：至少 **65 GB**（`Qwen/Qwen4-35B-A3B-FP8` 权重约 60 GB，含 35B MoE 骨干 + 2B MTP + 20B N-gram/Engram 词表）。
- **Colab GPU 运行时**：
  - 机器形态务必选择 **`High-RAM`**（用于承载约 20.5 GB 的 Engram CPU offload 词表），驱动/运行时选择 **Latest**。
  - **A100 80GB** 或 **G4（RTX PRO 6000 Blackwell 96GB）**：显存充裕，可直接加载全量 FP8 骨干并开启长上下文与 CUDA Graph（推荐）。
  - **A100 40GB**：显存极度紧凑，默认开启保守参数，如遇 OOM 需按 [GPU_RUN.md](GPU_RUN.md) 增加 `--cpu-offload-gb`。

## 执行顺序

1. **在 Colab CPU 运行时执行**：阅读并按 [CPU_PREPARE.md](CPU_PREPARE.md) 下载模型并完成完整性校验。
2. **切换为 Colab GPU 运行时（A100 / G4 + High-RAM）**：阅读并按 [GPU_RUN.md](GPU_RUN.md) 同步 GPU 依赖、启动 vLLM 服务并运行终端对话。
3. **结束使用**：退出 `chat.py` 后会自动停止本项目 vLLM 进程，但**仍需在 Colab 界面手动断开/删除 GPU 运行时或切回 CPU** 才会停止计费。
