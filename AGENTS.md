# Ridgewalker Colab Workspace 默认规则

## 项目用途

- 本项目用于通过 VS Code（Colab 扩展）远程连接 Google Colab，运行 Python、Notebook 及模型相关代码。
- 默认使用中文沟通，说明和注释优先使用中文；文件名、变量名使用清晰的英文名称。
- 远程开机与挂载入口为 `notebooks/colab_bootstrap.ipynb`（用于通过 VS Code Colab 扩展分配 Server 并挂载 Google Drive，之后切入 `Colab: Terminal` 执行脚本）；持久化目录初始化入口为 `setup_workspace.py`。
- Qwen4 工作流先阅读 `src/qwen4_fp8/README.md`，按 `CPU_PREPARE.md` 和 `GPU_RUN.md` 执行 CLI 与 Python 命令；主要 Python 入口为 `prepare.py`、`serve.py`、`chat.py`。

## 工作目录与持久化

- 本项目采用「**代码走 Git（Colab `/content` 临时盘）+ 数据与模型放 Google Drive**」的分层结构：
  - 本地 macOS 编写代码并推送到 GitHub；远程 Colab 终端拉取到 `/content/ridgewalker-colab-workspace`（临时盘，I/O 与 `git pull` 更快）执行。
  - Google Drive 挂载点固定为 `/content/drive`，远程持久化工作目录为 `/content/drive/MyDrive/ridgewalker-colab-workspace`（`ridgewalker-colab-workspace` 指「我的云端硬盘」下的项目文件夹），代码与 Notebook 中统一使用 `WORKSPACE_DIR` 表示。

- 代码仓库结构（Git 管理）：

  ```text
  ridgewalker-colab-workspace/
  ├── AGENTS.md                  # 默认规则
  ├── pyproject.toml             # uv 项目配置与依赖声明
  ├── uv.lock                    # uv 依赖锁文件
  ├── setup_workspace.py         # Drive 挂载校验与持久化目录初始化入口
  ├── src/                       # Python 源码及模块，对应 SRC_DIR
  └── notebooks/
      └── colab_bootstrap.ipynb # VS Code 分配 Colab Server 与挂载 Drive 的极简入口
  ```

- Google Drive 持久化目录结构（不入 Git，由 `WORKSPACE_DIR` 指向）：

  ```text
  /content/drive/MyDrive/ridgewalker-colab-workspace/
  ├── models/       # 模型权重、配置、检查点，对应 MODELS_DIR
  ├── data/         # 数据集及输入文件，对应 DATA_DIR
  ├── outputs/      # 推理结果、日志及导出文件，对应 OUTPUTS_DIR
  └── .cache/uv/    # 可选：uv 缓存目录（UV_CACHE_DIR），用于跨运行时加速恢复环境
  ```

- 新代码优先基于上述路径变量或 `pathlib.Path` 构建路径，避免依赖脚本或单元格执行前的当前目录。
- `/content` 下挂载目录以外的位置仅用于代码副本、虚拟环境（`.venv`）及编译缓存等临时文件；需要跨运行时保留的模型、数据和结果必须保存到 Drive 工作目录。
- 本地项目与 Google Drive 目录不会因挂载自动同步；代码同步统一通过 Git（本地 `git push`，远程 Colab 终端 `git pull`）完成。
- 本地工具目录与软链接（如 `.agents/`、`.claude/`、`hiduck`）以及大文件目录（`models/`、`data/`、`outputs/`）均不上传 GitHub。

## 依赖管理（uv）

- 统一使用 `uv` 管理项目依赖、Python 版本和虚拟环境，不再手工维护 `runtime_packages/` 目录或散落的 wheel 清单。
- 依赖声明写在 `pyproject.toml`，通过 `uv.lock` 锁定版本；依赖变更使用 `uv add` / `uv remove` / `uv lock`，环境安装与恢复使用 `uv sync`，运行脚本优先使用 `uv run`。
- 虚拟环境（`.venv`）放在 Colab 本地临时盘（如 `/content/ridgewalker-colab-workspace/.venv`），避免直接放在 Google Drive 上导致性能退化或硬链接问题。
- 如需跨运行时复用下载缓存，可将环境变量 `UV_CACHE_DIR` 指向 `/content/drive/MyDrive/ridgewalker-colab-workspace/.cache/uv`，切换运行时后通过 `uv sync --frozen`（或按需 `--offline`）快速重建环境。
- 涉及 PyTorch / CUDA 相关依赖时，在 `pyproject.toml` 中通过 `uv` 的显式 index / extra 配置指定目标 CUDA 后端，避免自动解析出 CPU-only 包。

## Colab 与 VS Code

- 初始化必须先确认 Drive 已真实挂载且 `MyDrive` 可访问，再创建目录或写入项目文件；禁止在挂载失败时回退到同名本地目录。
- 如果 VS Code 无法完成 Drive 授权，先在 Colab 网页端连接同一运行时并执行挂载单元格，完成授权后回到 VS Code 继续。
- 挂载状态与 `/content` 临时盘属于当前 Colab 运行时；更换运行时或断开后重新分配运行时，需要重新挂载 Drive、重新拉取代码仓库并用 `uv sync` 恢复环境。
- 本地 macOS 环境用于编辑和静态检查，不应为运行挂载代码而安装 `google-colab`，也不应假定本地可访问 `/content/drive`。

## CPU 优先与 GPU 使用

- 默认在 Colab CPU 运行时完成模型下载、文件校验、依赖解析与锁文件生成（`uv lock` / 预热 `uv` 缓存）及日志分析；只有 CUDA 验证、模型加载、预热和推理阶段才需要分配 GPU。
- CPU 准备代码不得导入 torch/vLLM、调用 CUDA 或要求存在 GPU。
- 跨运行时需要的模型、数据、结果及可选 `uv` 缓存存放到 Drive；代码仓库、`.venv`、可选模型副本和编译缓存放在 `/content` 临时盘，切换运行时后快速恢复。
- GPU 启动流程不自动重新下载模型；依赖优先按 `uv.lock` 与缓存恢复，发现模型缺失或 Python/平台不匹配时，提示回 CPU 阶段处理。
- 默认退出手动聊天时停止本项目服务。停止进程不等于释放 Colab GPU 分配，结束使用后还需断开/删除 GPU 运行时或切回 CPU。

## 代码与 Notebook 约定

- HF 上的模型及其他可由官方 CLI 下载的内容优先使用 `hf download`，内容校验使用 `hf cache verify`；依赖与环境管理统一使用 `uv` CLI。Python 用于校验、状态管理和业务逻辑，Markdown 提供可直接执行的步骤。
- 按准备、服务、聊天等职责在 `src/` 下组织模块，不为每个单独命令拆出包装脚本；保持 CLI、Python 与 Markdown 配合。
- 初始化操作应可重复执行；目录使用 `mkdir(parents=True, exist_ok=True)`，保留已有文件和模型。
- Notebook 使用 Python 3 内核，按顺序执行；复用逻辑优先放到 `src/` 中，由 Notebook 或 `uv run` 调用。
- 依赖按任务需要通过 `uv` 分组（如 dependency groups / extras）管理；模型下载、训练与推理步骤和工作区初始化分开。
- 保存 Notebook 时默认清空执行输出与执行计数，避免保留令牌、私人路径或大体积结果。
- 凭证通过运行时授权或环境变量传入，不写入代码、配置和 Notebook。
- 修改后检查 Notebook JSON 格式及 Python 单元格语法；报告时区分本地检查与实际 Colab 运行结果。

## 参考

- [Google Colab 官方 Drive 挂载实现](https://github.com/googlecolab/colabtools/blob/main/google/colab/drive.py)
- [Google Colab 官方 FAQ](https://research.google.com/colaboratory/faq.html)
- [uv 官方文档](https://docs.astral.sh/uv/)
