#!/usr/bin/env python3
import argparse
import inspect
import sys
from pathlib import Path
from typing import List, Optional

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from medicalgpt2.data import SFTDataCollator, SFTDataset, ensure_tokenizer_padding, load_jsonl


COMMON_LORA_NAMES = [
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
    "c_attn",
    "c_proj",
    "c_fc",
]


def parse_args():
    parser = argparse.ArgumentParser(description="Minimal MedicalGPT SFT training script.")
    parser.add_argument("--model_name_or_path", default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--train_file", default="data/medical_sft_demo.jsonl")
    parser.add_argument("--validation_file", default="")
    parser.add_argument("--output_dir", default="outputs/sft-lora")
    parser.add_argument("--cache_dir", default=None)
    parser.add_argument("--max_length", type=int, default=512)
    parser.add_argument("--max_train_samples", type=int, default=-1)
    parser.add_argument("--max_eval_samples", type=int, default=64)
    parser.add_argument("--num_train_epochs", type=float, default=1.0)
    parser.add_argument("--per_device_train_batch_size", type=int, default=1)
    parser.add_argument("--per_device_eval_batch_size", type=int, default=1)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=4)
    parser.add_argument("--learning_rate", type=float, default=2e-4)
    parser.add_argument("--weight_decay", type=float, default=0.0)
    parser.add_argument("--warmup_steps", type=int, default=0)
    parser.add_argument("--logging_steps", type=int, default=5)
    parser.add_argument("--save_steps", type=int, default=50)
    parser.add_argument("--eval_steps", type=int, default=50)
    parser.add_argument("--save_total_limit", type=int, default=2)
    parser.add_argument("--gradient_checkpointing", action="store_true")
    parser.add_argument("--full_finetune", action="store_true", help="Train all model weights instead of LoRA.")
    parser.add_argument("--lora_rank", type=int, default=8)
    parser.add_argument("--lora_alpha", type=int, default=16)
    parser.add_argument("--lora_dropout", type=float, default=0.05)
    parser.add_argument("--lora_target_modules", default="auto", help="auto or comma-separated module names.")
    parser.add_argument("--torch_dtype", default="float32", choices=["auto", "float32", "float16", "bfloat16"])
    parser.add_argument("--bf16", action="store_true")
    parser.add_argument("--fp16", action="store_true")
    parser.add_argument("--report_to", default="none")
    parser.add_argument("--resume_from_checkpoint", default=None)
    return parser.parse_args()


def resolve_dtype(name: str):
    if name == "auto":
        return "auto"
    return {
        "float32": torch.float32,
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
    }[name]


def find_lora_targets(model, target_arg: str) -> List[str]:
    if target_arg != "auto":
        return [item.strip() for item in target_arg.split(",") if item.strip()]

    module_names = {name.split(".")[-1] for name, _ in model.named_modules()}
    targets = sorted(name for name in COMMON_LORA_NAMES if name in module_names)
    if targets:
        return targets

    linear_targets = set()
    for name, module in model.named_modules():
        if isinstance(module, torch.nn.Linear):
            short_name = name.split(".")[-1]
            if short_name != "lm_head":
                linear_targets.add(short_name)
    if not linear_targets:
        raise ValueError("Could not infer LoRA target modules. Pass --lora_target_modules manually.")
    return sorted(linear_targets)


def apply_lora(model, args):
    from peft import LoraConfig, TaskType, get_peft_model

    targets = find_lora_targets(model, args.lora_target_modules)
    print(f"LoRA target modules: {targets}")
    config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=args.lora_rank,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        target_modules=targets,
    )
    model = get_peft_model(model, config)
    model.print_trainable_parameters()
    return model


def make_training_args(args, has_eval: bool) -> TrainingArguments:
    kwargs = dict(
        output_dir=args.output_dir,
        per_device_train_batch_size=args.per_device_train_batch_size,
        per_device_eval_batch_size=args.per_device_eval_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        num_train_epochs=args.num_train_epochs,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        warmup_steps=args.warmup_steps,
        logging_steps=args.logging_steps,
        save_steps=args.save_steps,
        save_strategy="steps",
        save_total_limit=args.save_total_limit,
        report_to=[] if args.report_to == "none" else args.report_to.split(","),
        remove_unused_columns=False,
        gradient_checkpointing=args.gradient_checkpointing,
        bf16=args.bf16,
        fp16=args.fp16,
    )

    signature = inspect.signature(TrainingArguments.__init__)
    eval_key = "eval_strategy" if "eval_strategy" in signature.parameters else "evaluation_strategy"
    kwargs[eval_key] = "steps" if has_eval else "no"
    if has_eval:
        kwargs["eval_steps"] = args.eval_steps
    return TrainingArguments(**kwargs)


def main():
    args = parse_args()
    print(args)

    tokenizer = AutoTokenizer.from_pretrained(
        args.model_name_or_path,
        trust_remote_code=True,
        cache_dir=args.cache_dir,
    )
    added_tokens = ensure_tokenizer_padding(tokenizer)

    model = AutoModelForCausalLM.from_pretrained(
        args.model_name_or_path,
        trust_remote_code=True,
        torch_dtype=resolve_dtype(args.torch_dtype),
        cache_dir=args.cache_dir,
    )
    if added_tokens:
        model.resize_token_embeddings(len(tokenizer))
    model.config.use_cache = False

    if not args.full_finetune:
        model = apply_lora(model, args)

    train_records = load_jsonl(args.train_file)
    train_dataset = SFTDataset(
        train_records,
        tokenizer=tokenizer,
        max_length=args.max_length,
        max_samples=args.max_train_samples,
    )

    eval_dataset: Optional[SFTDataset] = None
    if args.validation_file:
        eval_records = load_jsonl(args.validation_file)
        eval_dataset = SFTDataset(
            eval_records,
            tokenizer=tokenizer,
            max_length=args.max_length,
            max_samples=args.max_eval_samples,
        )

    print(f"Train samples: {len(train_dataset)}")
    if eval_dataset is not None:
        print(f"Eval samples: {len(eval_dataset)}")

    trainer = Trainer(
        model=model,
        args=make_training_args(args, has_eval=eval_dataset is not None),
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=SFTDataCollator(tokenizer),
    )
    trainer.train(resume_from_checkpoint=args.resume_from_checkpoint)
    trainer.save_model(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    print(f"Saved model or LoRA adapter to: {args.output_dir}")


if __name__ == "__main__":
    main()
