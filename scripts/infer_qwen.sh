#!/usr/bin/env bash
set -euo pipefail

python inference.py \
  --base_model Qwen/Qwen2.5-0.5B-Instruct \
  --adapter_path outputs/qwen-sft-lora \
  --prompt "感冒发烧时一般应该注意什么？"

