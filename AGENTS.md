# basic ability

@hiduck/general-rules/chinese-output.md

@hiduck/general-rules/minimal-design.md

@hiduck/general-rules/response-style.md

## attention

**`hiduck/plan`路径下的计划文档写完并提供给用户审阅后，只有用户明确发出 `落地 <完整文件名>` 或 `落地 <项目相对路径>`，且所指文件与待实施计划一致，才可开始实施。完整文件名须包含 `.md`，例如 `落地 2026-09-23-初始化uv项目.md` 或 `落地 hiduck/plan/2026-09-23-初始化uv项目.md`。仅说“开始落地”或“确认按计划实施”不构成授权。收到符合的落地指令后，勾选确认项并开始实施；该授权持续适用于同一计划的后续步骤和中断续做，无须逐项重复确认。**
# 项目规则

@hiduck/general-rule/chinese-output.md

@hiduck/general-rule/minimal-design.md

@hiduck/general-rule/response-style.md

## 计划确认

`hiduck/plan` 下的计划交给用户审阅后，只有收到明确的 `落地 <完整文件名>` 或 `落地 <项目相对路径>`，且文件与待实施计划一致，才可实施。文件名须包含 `.md`，例如 `落地 2026-09-23-初始化uv项目.md` 或 `落地 hiduck/plan/2026-09-23-初始化uv项目.md`。仅说“开始落地”或“确认按计划实施”不构成授权。收到有效指令后先勾选确认项，再开始实施。同一计划的后续步骤和中断续做沿用该授权。

## 模型与章节

- 默认在本机只编写文档、脚本和配套的 `uv` 配置并做静态校验。用户自行推送 GitHub，在目标 Colab 会话中拉取代码、下载模型到 Google Drive，再手动启动服务。未经用户明确要求，不代为推送、连接会话、下载权重或启动服务。
- 每个 `src/<模型短名>/` 是独立的 `uv` 工程。用 `uv init --no-workspace` 初始化，用 `uv add`、`uv lock`、`uv sync` 和 `uv run` 管理依赖和环境。保留项目配置、Python 版本和锁文件，忽略 `.venv/`。
- 模型级 `README.md` 说明环境准备、执行顺序和章节入口。每章用编号子目录处理一项任务，只创建用户要求的章节。
- 每章以一份 `README.md` 为操作主线。写清目的、前置条件、所在终端和工作目录。每步链接对应的 `.py` 或 `.sh` 文件，给出一条可复制的命令、预期结果和下一步。简单 CLI 命令直接写在文档中。
- 用户逐步手动执行各文件，脚本不自动进入下一章。长时间下载和常驻服务要写明如何新建、分离、重连和停止 `tmux` 会话。需要本机访问时，由用户自选端口并手动建立 SSH 隧道。

## 运行环境与持久化

- 默认使用 Python 3.13 和兼容 CUDA 13 的依赖，大语言模型默认用 vLLM 部署。
- 权重、数据和日志分别放在 Google Drive 的 `ridgewalker-colab-workspace/<用途>/<模型短名>/` 下，按需使用 `models`、`data` 和 `logs`。写入前确认 Drive 已挂载。缓存沿用工具默认位置。
- 从 Hugging Face 下载模型统一使用 `huggingface_hub` Python API。终端实时显示进度，按模型追加详细日志，保留版本、逐文件进度、耗时、警告和失败堆栈。失败时以非零状态退出。日志和终端输出不得泄露令牌或签名链接。
- 在下载章写清日志路径、查看命令和下载完成的判据。
