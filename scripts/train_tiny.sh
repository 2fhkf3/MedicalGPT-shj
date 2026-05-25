#!/usr/bin/env bash
set -euo pipefail

python train_sft.py \
  --model_name_or_path sshleifer/tiny-gpt2 \
  --train_file data/medical_sft_demo.jsonl \
  --output_dir outputs/tiny-sft \
  --max_length 256 \
  --max_train_samples 8 \
  --num_train_epochs 1 \
  --per_device_train_batch_size 1 \
  --gradient_accumulation_steps 1 \
  --learning_rate 5e-4 \
  --save_steps 20

