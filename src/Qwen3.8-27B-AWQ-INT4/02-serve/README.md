# 第 2 章，在 Colab 启动 vLLM 并从本机调用

先按[工程首页](../README.md)准备好当前会话。Drive 中应已有[第 1 章](../01-download/README.md)下载完成的 `cyankiwi/Qwen3.8-27B-AWQ-INT4`。以下第 1、2 步在 **Colab** 执行，第 3、4 步在**本机**执行。

## 1. 在 Colab 检查 GPU

```bash
cd /content/ridgewalker-colab-workspace/src/Qwen3.8-27B-AWQ-INT4
```

```bash
nvidia-smi
```

核对驱动支持 CUDA 13、显存基本空闲。[单卡 L4 公开测试](https://github.com/cadamcat/dual-radeon-vllm/blob/main/benchmarks/cuda-l4/campaign-2026-08-30c/README.md)中，vLLM 0.28.0 加载该版本时因 KV 缓存显存不足而启动失败。本工程锁定 vLLM 0.34.0，需在实际会话中确认。

## 2. 在 Colab 启动并检查服务

新建独立的服务窗口。若已存在 `qwen-serve`，按第 5 步重连查看。

```bash
tmux new-session -s qwen-serve -c "$PWD"
```

在新窗口运行 [serve.sh](serve.sh)。脚本先检查 `models/Qwen3.8-27B-AWQ-INT4/cyankiwi/` 下的配置、索引和 5 个分片，再准备 GPU 依赖并从 Drive 加载模型。服务只提供文本对话，单并发，上下文上限为 4096 个 token，含输入与输出。

```bash
bash 02-serve/serve.sh
```

若启动失败并显示 `No available memory for the cache blocks`，等进程退出后，可在同一窗口重试下面的命令。[vLLM 的 CPU 卸载参数](https://docs.vllm.ai/en/v0.34.0/cli/serve/#--cpu-offload-gb)允许将最多 2 GiB 权重放在系统内存中，可能降低生成速度。

```bash
CPU_OFFLOAD_GB=2 bash 02-serve/serve.sh
```

等待 vLLM 完成启动。按 `Ctrl+B`，松开后按小写 `d`，在 Colab 外层终端查询模型。

```bash
curl -fsS http://127.0.0.1:8000/v1/models
```

看到 `data[0].id` 为 `qwen3.8-27b` 后再开隧道。连接失败时，先按第 5 步查看服务窗口的启动日志。若通过 SSH 登录，可在分离后执行 `exit` 返回本机，服务留在 `tmux` 中。

## 3. 在本机终端 A 手动映射端口

保持下列命令在前台运行。这里用本机 `18000` 连接 Colab 的 `8000`。每次可以自选空闲的本机端口，并同步修改第 4 步的地址。

```bash
ssh -N -o ExitOnForwardFailure=yes -L 127.0.0.1:18000:127.0.0.1:8000 colab
```

## 4. 在本机终端 B 发起对话

```bash
curl -sS --fail-with-body http://127.0.0.1:18000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "qwen3.8-27b",
    "messages": [{"role": "user", "content": "用一句话介绍你自己。"}],
    "chat_template_kwargs": {"enable_thinking": false},
    "max_tokens": 256
  }'
```

查看响应中的 `choices[0].message.content`。本机服务使用兼容 OpenAI 的地址 `http://127.0.0.1:18000/v1`，模型名填 `qwen3.8-27b`。

## 5. 关闭隧道、重连或停止服务

在本机终端 A 按 `Ctrl+C` 关闭隧道。只要虚拟机和 vLLM 仍在运行，重新执行第 3 步即可恢复转发。

需要查看或停止服务时，从本机重新登录原会话。已在 Colab 终端时跳过登录。

```bash
ssh colab
```

在 Colab 终端重新进入服务窗口。

```bash
tmux attach-session -t qwen-serve
```

按 `Ctrl+C` 停止 vLLM，等提示符恢复后关闭窗口。

```bash
exit
```

停止服务后，Colab 虚拟机仍会保留，直到单独释放或会话结束。
