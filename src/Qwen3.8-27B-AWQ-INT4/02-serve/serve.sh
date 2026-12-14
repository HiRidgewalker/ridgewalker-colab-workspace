#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
model_dir=/content/drive/MyDrive/ridgewalker-colab-workspace/models/Qwen3.8-27B-AWQ-INT4/cyankiwi

if ! mountpoint -q /content/drive; then
    printf '%s\n' 'Google Drive 未挂载，请先在本机执行 colab drivemount -s colab-session。' >&2
    exit 1
fi

for filename in config.json tokenizer.json tokenizer_config.json chat_template.jinja \
    model.safetensors.index.json model-0000{1..5}-of-00005.safetensors; do
    if [[ ! -s "$model_dir/$filename" || ! -r "$model_dir/$filename" ]]; then
        printf '缺少可读的模型文件 %s/%s，请按 01-download/README.md 完成下载。\n' \
            "$model_dir" "$filename" >&2
        exit 1
    fi
done

# 仅从 Drive 加载模型，量化方式由模型配置决定。
export HF_HUB_OFFLINE=1
exec uv run --locked --extra gpu vllm serve "$model_dir" \
    --served-model-name qwen3.8-27b \
    --host 127.0.0.1 \
    --port 8000 \
    --language-model-only \
    --enable-auto-tool-choice \
    --tool-call-parser qwen3_coder \
    --reasoning-parser qwen3 \
    --max-model-len 4096 \
    --max-num-seqs 1 \
    --gpu-memory-utilization 0.93 \
    --cpu-offload-gb "${CPU_OFFLOAD_GB:-0}" \
    --enforce-eager
