import json
from pathlib import Path
from typing import Dict, Iterable, List, Sequence

import torch
from torch.utils.data import Dataset

# 把原始数据里的角色名规范化，方便后面统一处理成模型可训练的对话格式。
ROLE_MAP = {
    "human": "user",
    "user": "user",
    "gpt": "assistant",
    "assistant": "assistant",
    "system": "system",
}

# 从一个 .jsonl 文件，或者一个文件夹里的所有 .jsonl 文件中读取训练数据，并把每一行 JSON 转成 Python 字典列表。
def load_jsonl(path_or_dir: str) -> List[Dict]:
    """Load one jsonl file or all jsonl files in a directory."""
    path = Path(path_or_dir)
    if path.is_dir():#判断是不是文件夹
        # 把某个文件夹下所有 jsonl 文件找出来，并按名字排好序。
        files = sorted(path.glob("*.jsonl"))
    else:
        files = [path]

    records: List[Dict] = []
    for file in files:
        if not file.exists():#看文件存不存在
            raise FileNotFoundError(f"Data file not found: {file}")
        with file.open("r", encoding="utf-8") as f:#打开文件
            for line_no, line in enumerate(f, start=1):
                line = line.strip()#去掉每行前后的空格和换行
                if not line:
                    continue
                try:
                    records.append(json.loads(line))#把当前这一行 JSON 文本转成 Python 字典，然后放进 records 列表里。
                except json.JSONDecodeError as exc:
                    raise ValueError(f"Invalid JSON in {file}:{line_no}") from exc
    return records


def sharegpt_to_messages(record: Dict) -> List[Dict[str, str]]:
    """Convert MedicalGPT/ShareGPT style data to HF chat messages."""
    conversations = record.get("conversations") or record.get("messages")
    if conversations is None:
        # Small convenience for single-turn instruction datasets.
        instruction = record.get("instruction") or record.get("prompt")
        output = record.get("output") or record.get("response")
        if instruction and output:
            conversations = [
                {"from": "human", "value": instruction},
                {"from": "gpt", "value": output},
            ]
        else:
            raise ValueError("Record must contain conversations/messages or instruction+output.")

    messages: List[Dict[str, str]] = []
    for item in conversations:
        role = ROLE_MAP.get(item.get("from") or item.get("role"))
        content = item.get("value") if "value" in item else item.get("content")
        if role is None or content is None:
            continue
        content = str(content).strip()
        if content:
            messages.append({"role": role, "content": content})

    if not any(m["role"] == "assistant" for m in messages):
        raise ValueError("SFT sample must contain at least one assistant answer.")
    return messages


def ensure_tokenizer_padding(tokenizer) -> int:
    """Make sure the tokenizer has a pad token. Returns number of added tokens."""
    if tokenizer.pad_token is not None:
        return 0
    if tokenizer.eos_token is not None:
        tokenizer.pad_token = tokenizer.eos_token
        return 0
    tokenizer.add_special_tokens({"pad_token": "<|pad|>"})
    return 1


def _fallback_render(messages: Sequence[Dict[str, str]], tokenizer, add_generation_prompt: bool) -> str:
    role_names = {
        "system": "System",
        "user": "User",
        "assistant": "Assistant",
    }
    chunks: List[str] = []
    eos = tokenizer.eos_token or ""
    for message in messages:
        role = role_names.get(message["role"], message["role"].title())
        content = message["content"].strip()
        if message["role"] == "assistant":
            chunks.append(f"{role}:\n{content}{eos}")
        else:
            chunks.append(f"{role}:\n{content}")
    if add_generation_prompt:
        chunks.append("Assistant:\n")
    return "\n\n".join(chunks)


def render_messages(messages: Sequence[Dict[str, str]], tokenizer, add_generation_prompt: bool = False) -> str:
    """Render messages with the model chat template when available."""
    if getattr(tokenizer, "chat_template", None):
        return tokenizer.apply_chat_template(
            list(messages),
            tokenize=False,
            add_generation_prompt=add_generation_prompt,
        )
    return _fallback_render(messages, tokenizer, add_generation_prompt)


def _tokenize_text(tokenizer, text: str) -> List[int]:
    return tokenizer(text, add_special_tokens=False)["input_ids"]


def tokenize_sft_record(record: Dict, tokenizer, max_length: int) -> Dict[str, List[int]]:
    """Tokenize one SFT sample and keep loss only on assistant tokens."""
    messages = sharegpt_to_messages(record)
    full_text = render_messages(messages, tokenizer, add_generation_prompt=False)
    input_ids = _tokenize_text(tokenizer, full_text)[:max_length]
    labels = [-100] * len(input_ids)

    for idx, message in enumerate(messages):
        if message["role"] != "assistant":
            continue
        prefix_text = render_messages(messages[:idx], tokenizer, add_generation_prompt=True)
        answer_text = render_messages(messages[: idx + 1], tokenizer, add_generation_prompt=False)
        start = len(_tokenize_text(tokenizer, prefix_text))
        end = len(_tokenize_text(tokenizer, answer_text))
        if start >= max_length:
            continue
        end = min(end, max_length)
        labels[start:end] = input_ids[start:end]

    if not input_ids or all(label == -100 for label in labels):
        raise ValueError("Sample has no trainable assistant tokens after truncation.")

    return {
        "input_ids": input_ids,
        "attention_mask": [1] * len(input_ids),
        "labels": labels,
    }


class SFTDataset(Dataset):
    def __init__(self, records: Iterable[Dict], tokenizer, max_length: int, max_samples: int = -1):
        self.features: List[Dict[str, List[int]]] = []
        for idx, record in enumerate(records):
            if max_samples > 0 and idx >= max_samples:
                break
            try:
                self.features.append(tokenize_sft_record(record, tokenizer, max_length))
            except ValueError as exc:
                print(f"Skip sample {idx}: {exc}")

        if not self.features:
            raise ValueError("No usable SFT samples were loaded.")

    def __len__(self) -> int:
        return len(self.features)

    def __getitem__(self, index: int) -> Dict[str, List[int]]:
        return self.features[index]


class SFTDataCollator:
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer

    def __call__(self, features: Sequence[Dict[str, List[int]]]) -> Dict[str, torch.Tensor]:
        max_len = max(len(feature["input_ids"]) for feature in features)
        pad_id = self.tokenizer.pad_token_id

        batch = {"input_ids": [], "attention_mask": [], "labels": []}
        for feature in features:
            pad_len = max_len - len(feature["input_ids"])
            batch["input_ids"].append(feature["input_ids"] + [pad_id] * pad_len)
            batch["attention_mask"].append(feature["attention_mask"] + [0] * pad_len)
            batch["labels"].append(feature["labels"] + [-100] * pad_len)

        return {key: torch.tensor(value, dtype=torch.long) for key, value in batch.items()}

