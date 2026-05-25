#!/usr/bin/env bash
set -euo pipefail

python train_sft.py \
  --model_name_or_path Qwen/Qwen2.5-0.5B-Instruct \
  --train_file data/medical_sft_demo.jsonl \
  --validation_file data/medical_sft_demo.jsonl \
  --output_dir outputs/qwen-sft-lora \
  --max_length 512 \
  --num_train_epochs 3 \
  --per_device_train_batch_size 1 \
  --gradient_accumulation_steps 4 \
  --learning_rate 2e-4 \
  --lora_rank 8 \
  --lora_alpha 16 \
  --lora_dropout 0.05 \
  --save_steps 20 \
  --eval_steps 20

