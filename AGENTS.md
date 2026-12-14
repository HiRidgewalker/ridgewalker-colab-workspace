# Ridgewalker Colab Workspace 默认规则

## 项目用途

- 本项目用于通过 VS Code 远程连接 Google Colab，运行 Python、Notebook 及模型相关代码。
- 默认使用中文沟通，说明和注释优先使用中文；文件名、变量名使用清晰的英文名称。
- 环境初始化入口为项目根目录的 `00_setup_workspace.ipynb`，按顺序执行单元格。
- Qwen4 工作流先阅读 `code/qwen4_fp8/README.md`，按 `CPU_PREPARE.md` 和 `GPU_RUN.md` 执行 CLI 与 Python 命令；主要 Python 入口为 `prepare.py`、`serve.py`、`chat.py`。`01_qwen4_fp8_vllm_chat.ipynb` 仅保留索引。

## 工作目录与持久化

- Google Drive 挂载点固定为 `/content/drive`。
- `ridgewalker-colab-workspace` 指「我的云端硬盘」下的项目文件夹。
- 远程持久化工作目录为 `/content/drive/MyDrive/ridgewalker-colab-workspace`，Notebook 中统一使用 `WORKSPACE_DIR` 表示。
- 后续代码、模型、数据和需要保留的结果默认存放在该工作目录中：

  ```text
  ridgewalker-colab-workspace/
  ├── AGENTS.md    # 默认规则；在远程目录开发时也应保存一份
  ├── code/       # Python 脚本及模块，对应 CODE_DIR
  ├── notebooks/  # 后续 Notebook，对应 NOTEBOOKS_DIR
  ├── models/     # 模型权重、配置、检查点，对应 MODELS_DIR
  ├── data/       # 数据集及输入文件，对应 DATA_DIR
  ├── runtime_packages/ # CPU 阶段准备的固定版本 wheel 与依赖清单
  └── outputs/    # 推理结果、日志及导出文件，对应 OUTPUTS_DIR
  ```

- 新代码优先基于上述路径变量或 `pathlib.Path` 构建路径，避免依赖单元格执行前的当前目录。
- `/content` 下挂载目录以外的位置仅用于临时文件；需要保留的内容必须保存到 Drive 工作目录。
- 本地项目与 Google Drive 目录不会因挂载自动同步。远程开发时应在 Drive 工作目录中打开、编辑和保存文件；本地文件需要单独上传或同步。

## Colab 与 VS Code

- 初始化必须先确认 Drive 已真实挂载且 `MyDrive` 可访问，再创建目录或写入项目文件；禁止在挂载失败时回退到同名本地目录。
- 如果 VS Code 无法完成 Drive 授权，先在 Colab 网页端连接同一运行时并执行挂载单元格，完成授权后回到 VS Code 继续。
- 挂载状态属于 Colab 运行时；更换运行时或断开后重新分配运行时，需要重新初始化。
- 本地 macOS 环境用于编辑和静态检查，不应为运行挂载代码而安装 `google-colab`，也不应假定本地可访问 `/content/drive`。

## CPU 优先与 GPU 使用

- 默认在 Colab CPU 运行时完成模型下载、文件校验、依赖解析、CUDA 安装包下载和日志分析；只有 CUDA 验证、模型加载、预热和推理阶段才需要分配 GPU。
- CPU 准备代码不得导入 torch/vLLM、调用 CUDA 或要求存在 GPU；准备 GPU 安装包时显式指定 CUDA 后端，避免自动检测选中 CPU-only 包。
- 跨运行时需要的模型、wheel 和依赖清单存放到 Drive。虚拟环境、可选模型副本和编译缓存放在 `/content` 临时盘；切换运行时后从持久化文件恢复。
- GPU 启动流程不自动联网补下载模型或依赖；发现准备成果缺失或 Python/平台不匹配时，提示回 CPU 阶段处理。
- 默认退出手动聊天时停止本项目服务。停止进程不等于释放 Colab GPU 分配，结束使用后还需断开/删除 GPU 运行时或切回 CPU。

## 代码与 Notebook 约定

- HF 上的模型及其他可由官方 CLI 下载的内容优先使用 `hf download`，内容校验使用 `hf cache verify`；依赖安装使用 uv/pip CLI。Python 用于校验、状态管理和业务逻辑，Markdown 提供可直接执行的步骤。
- 按准备、服务、聊天等职责组织文件，不为每个单独命令拆出包装脚本；保持 CLI、Python 与 Markdown 配合。
- 初始化操作应可重复执行；目录使用 `mkdir(parents=True, exist_ok=True)`，保留已有文件和模型。
- Notebook 使用 Python 3 内核，按顺序执行；复用逻辑优先放到 `code/` 中，由 Notebook 调用。
- 依赖按任务需要添加；模型下载、训练与推理步骤和工作区初始化分开。
- 保存 Notebook 时默认清空执行输出与执行计数，避免保留令牌、私人路径或大体积结果。
- 凭证通过运行时授权或环境变量传入，不写入代码和 Notebook。
- 修改后检查 Notebook JSON 格式及 Python 单元格语法；报告时区分本地检查与实际 Colab 运行结果。

## 参考

- [Google Colab 官方 Drive 挂载实现](https://github.com/googlecolab/colabtools/blob/main/google/colab/drive.py)
- [Google Colab 官方 FAQ](https://research.google.com/colaboratory/faq.html)
