# Medicalgpt2：从零复现 MedicalGPT 的 SFT + Inference 学习版

这个文件夹是对 `/Users/shj/Desktop/算法/MedicalGPT` 的极简复现版，只保留一条最重要的主线：

```text
ShareGPT 医疗问答数据 -> SFT 有监督微调 -> 保存 LoRA adapter -> 加载 adapter 推理
```

原项目支持 PT、SFT、DPO、RM、PPO、ORPO、GRPO、OPD、RAG、量化、工具调用等很多功能。零基础阶段先不要一次吃完，这个学习版先把最核心的 SFT 跑通。

> 医学免责声明：本项目只用于大模型训练流程学习，输出不能替代医生诊断、治疗建议或用药指导。

## 目录结构

```text
Medicalgpt2/
├── train_sft.py                  # SFT 训练入口
├── inference.py                  # 推理入口
├── requirements.txt              # 最小依赖
├── data/
│   └── medical_sft_demo.jsonl    # 少量 ShareGPT 格式医疗问答样例
├── scripts/
│   ├── train_tiny.sh             # 用极小模型验证代码能跑
│   ├── train_qwen_lora.sh        # 用 Qwen 0.5B 做 LoRA SFT
│   └── infer_qwen.sh             # 加载 Qwen + LoRA 推理
└── src/medicalgpt2/
    └── data.py                   # 数据读取、chat 模板渲染、loss mask、collator
```

## 1. 安装环境

```bash
cd /Users/shj/Desktop/算法/Medicalgpt2
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

如果你在 Mac 上运行，可以先只做 tiny smoke test。真正训练 Qwen、Llama 等模型，建议用带 NVIDIA GPU 的机器。

本学习版默认使用 `float32`，在 Mac/CPU 上更稳。到 NVIDIA GPU 环境后，可以按需加：

```bash
--torch_dtype bfloat16 --bf16
```

## 2. 先用 tiny 模型验证流程

这个命令只是验证“代码能跑通”，模型输出不会有医学能力。

```bash
bash scripts/train_tiny.sh
```

训练结束后会生成：

```text
outputs/tiny-sft/
├── adapter_config.json
├── adapter_model.safetensors
└── tokenizer files...
```

## 3. 用 Qwen 做一个最小 LoRA SFT

```bash
bash scripts/train_qwen_lora.sh
```

等价于手动运行：

```bash
python train_sft.py \
  --model_name_or_path Qwen/Qwen2.5-0.5B-Instruct \
  --train_file data/medical_sft_demo.jsonl \
  --validation_file data/medical_sft_demo.jsonl \
  --output_dir outputs/qwen-sft-lora \
  --max_length 512 \
  --num_train_epochs 3 \
  --per_device_train_batch_size 1 \
  --gradient_accumulation_steps 4 \
  --learning_rate 2e-4
```

显存充足时可以换成原项目 README 中的 `Qwen/Qwen3.5-0.8B` 或更大的模型。

## 4. 推理

```bash
bash scripts/infer_qwen.sh
```

也可以直接交互式聊天：

```bash
python inference.py \
  --base_model Qwen/Qwen2.5-0.5B-Instruct \
  --adapter_path outputs/qwen-sft-lora \
  --interactive
```

推理时加载的是：

```text
base model: Qwen/Qwen2.5-0.5B-Instruct
LoRA:       outputs/qwen-sft-lora
```

LoRA 不是完整模型，它只是训练出来的一小组增量参数，所以推理时必须同时提供 base model 和 adapter。

## 5. 数据格式

本项目使用原 MedicalGPT 支持的 ShareGPT 风格 jsonl：

```json
{"conversations":[{"from":"human","value":"感冒发烧时一般应该注意什么？"},{"from":"gpt","value":"应注意休息、补充水分..."}]}
```

字段含义：

- `human`：用户问题
- `gpt`：模型应该学习的回答
- `system`：可选，用来规定模型角色

一行是一条样本。你后续加自己的医疗数据时，只要继续往 `data/*.jsonl` 里放同样格式的数据即可。

## 6. SFT 原理

SFT 是 Supervised Fine-Tuning，有监督微调。

它做的事情很直白：给模型看很多“问题 -> 标准回答”，让模型在看到类似问题时更倾向于生成这种回答风格。

训练时不是让模型“理解医学”，而是在做下一个 token 预测：

```text
输入：User: 感冒发烧时一般应该注意什么？
目标：Assistant: 应注意休息、补充水分...
```

模型每生成一个 token，都会和标准答案里的 token 对比，产生 loss。loss 越低，说明模型越能复现训练答案。

## 7. 为什么要做 assistant-only loss

在 `src/medicalgpt2/data.py` 里，代码会把样本渲染成完整对话，但只在 assistant 回答部分计算 loss：

```text
System: ...
User: ...          # label = -100，不训练
Assistant: ...     # label = token_id，训练
```

这样模型主要学习“如何回答”，而不是浪费能力去背用户问题。

这也是复现 SFT 时非常关键的一步。

## 8. LoRA 原理

全参数微调会更新模型全部参数，显存压力很大。

LoRA 的思想是：冻结原模型，只在注意力层、MLP 层旁边加很小的可训练矩阵。训练结束后保存这些小矩阵，也就是 adapter。

优点：

- 显存需求低
- 训练速度快
- 输出文件小
- 可以为同一个 base model 训练多个不同领域 adapter

本项目默认使用 LoRA。如果想全参数训练，可以加：

```bash
--full_finetune
```

但零基础阶段不建议这么做。

## 9. 和原 MedicalGPT 的对应关系

这个学习版对应原项目里的这些部分：

```text
MedicalGPT/training/supervised_finetuning.py -> Medicalgpt2/train_sft.py
MedicalGPT/demo/inference.py                -> Medicalgpt2/inference.py
MedicalGPT/data/sft/*.jsonl                 -> Medicalgpt2/data/medical_sft_demo.jsonl
MedicalGPT/scripts/run_sft.sh               -> Medicalgpt2/scripts/train_qwen_lora.sh
```

暂时删掉的复杂功能：

- PT 增量预训练
- DPO 偏好优化
- RM/PPO/RLHF
- ORPO/GRPO/OPD
- DeepSpeed 多卡训练
- 量化训练
- RAG 文档问答
- Agent 工具调用

等你把这个版本跑通，再逐个加回来会轻松很多。

## 10. 建议学习顺序

1. 跑 `bash scripts/train_tiny.sh`
2. 看懂 `data/medical_sft_demo.jsonl`
3. 看懂 `src/medicalgpt2/data.py` 里的 loss mask
4. 跑 `bash scripts/train_qwen_lora.sh`
5. 跑 `python inference.py --base_model ... --adapter_path ... --interactive`
6. 把样例数据换成你自己的 20-100 条数据
7. 再回原 MedicalGPT 学 DPO、PPO、RAG

先跑通这一条线，你就已经真正迈进 MedicalGPT 的核心了。
