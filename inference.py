#!/usr/bin/env python3
import argparse
import sys
from pathlib import Path
from typing import List

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from medicalgpt2.data import ensure_tokenizer_padding, render_messages


def parse_args():
    parser = argparse.ArgumentParser(description="Minimal MedicalGPT inference script.")
    parser.add_argument("--base_model", default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--adapter_path", default="", help="LoRA adapter directory produced by train_sft.py.")
    parser.add_argument("--prompt", default="感冒发烧时一般应该注意什么？")
    parser.add_argument("--system_prompt", default="你是一个严谨的医学科普助手。回答仅供学习参考，不能替代医生诊断。")
    parser.add_argument("--interactive", action="store_true")
    parser.add_argument("--max_new_tokens", type=int, default=256)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top_p", type=float, default=0.9)
    parser.add_argument("--torch_dtype", default="float32", choices=["auto", "float32", "float16", "bfloat16"])
    parser.add_argument("--cache_dir", default=None)
    return parser.parse_args()


def resolve_dtype(name: str):
    if name == "auto":
        return "auto"
    return {
        "float32": torch.float32,
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
    }[name]


def best_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_model(args):
    tokenizer = AutoTokenizer.from_pretrained(
        args.adapter_path or args.base_model,
        trust_remote_code=True,
        cache_dir=args.cache_dir,
    )
    ensure_tokenizer_padding(tokenizer)

    model = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        trust_remote_code=True,
        torch_dtype=resolve_dtype(args.torch_dtype),
        cache_dir=args.cache_dir,
    )
    if args.adapter_path:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, args.adapter_path)
        print(f"Loaded LoRA adapter: {args.adapter_path}")

    device = best_device()
    model.to(device)
    model.eval()
    return model, tokenizer, device


@torch.inference_mode()
def generate_answer(model, tokenizer, device, messages: List[dict], args) -> str:
    prompt_text = render_messages(messages, tokenizer, add_generation_prompt=True)
    inputs = tokenizer(prompt_text, return_tensors="pt").to(device)
    do_sample = args.temperature > 0
    output_ids = model.generate(
        **inputs,
        max_new_tokens=args.max_new_tokens,
        do_sample=do_sample,
        temperature=args.temperature if do_sample else None,
        top_p=args.top_p if do_sample else None,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=tokenizer.eos_token_id,
    )
    new_tokens = output_ids[0, inputs["input_ids"].shape[-1] :]
    return tokenizer.decode(new_tokens, skip_special_tokens=True).strip()


def main():
    args = parse_args()
    model, tokenizer, device = load_model(args)
    print(f"Device: {device}")

    history: List[dict] = []
    if args.system_prompt:
        history.append({"role": "system", "content": args.system_prompt})

    if not args.interactive:
        messages = history + [{"role": "user", "content": args.prompt}]
        print(generate_answer(model, tokenizer, device, messages, args))
        return

    print("Enter your question. Type 'exit' to quit, 'clear' to clear history.")
    while True:
        query = input("User: ").strip()
        if not query:
            continue
        if query == "exit":
            break
        if query == "clear":
            history = []
            if args.system_prompt:
                history.append({"role": "system", "content": args.system_prompt})
            print("History cleared.")
            continue

        history.append({"role": "user", "content": query})
        answer = generate_answer(model, tokenizer, device, history, args)
        history.append({"role": "assistant", "content": answer})
        print(f"Assistant: {answer}")


if __name__ == "__main__":
    main()
