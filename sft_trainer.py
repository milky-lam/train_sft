"""
使用 Hugging Face trl 库的 SFTTrainer 实现「QLoRA + Completions-Only + NEFTune」三合一微调：
本脚本是前面手撕版（sft_completions_only.py + sft_NEFT.py）的官方高层封装版，
无需手写 DataLoader、错位对齐、loss_mask、Embedding 加噪及训练循环，工程实战中通常直接这样写。
"""

import json

import torch
from datasets import Dataset
from peft import LoraConfig, get_peft_model, TaskType
from transformers import AutoTokenizer, BitsAndBytesConfig, AutoModelForCausalLM
from trl import SFTTrainer, SFTConfig, DataCollatorForCompletionOnlyLM


# ==============================================================================
# 1. 加载分词器（Qwen2.5-0.5B-Instruct）并准备带对话模板的 Dataset
# ==============================================================================
model_path = r'E:\Users\koen\models\Qwen2.5-0.5B-Instruct'
tokenizer = AutoTokenizer.from_pretrained(model_path)
tokenizer.padding_side = "right"          # 训练时在右侧补齐 pad_token
# Qwen2.5 原生自带独立的 pad_token (<|endoftext|>)，仅在缺失时兜底
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

items = []
with open("./data/sft_data.json", "r", encoding="utf8")as f:
    for line in f:
        item = json.loads(line)
        dialog = [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": item["query"]},
            {"role": "assistant", "content": item["answer"]},
        ]
        # 套用 Qwen2.5 的 ChatML 模板渲染为完整文本，确保包含 "<|im_start|>assistant\n" 供下方 collator 匹配
        text = tokenizer.apply_chat_template(dialog, tokenize=False)
        items.append({"text": text})
dataset = Dataset.from_list(items)


# ==============================================================================
# 2. 加载 4-bit 量化基座模型并注入 LoRA 旁路（QLoRA）
# ==============================================================================
# 4-bit NF4 量化配置（主干 4-bit 存显存，计算时反量化为 bfloat16）
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_use_double_quant=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16
)
model = AutoModelForCausalLM.from_pretrained(
    model_path,
    quantization_config=bnb_config,
    device_map="auto"
)

# 配置 LoRA 低秩旁路：冻结 4-bit 主干权重，仅训练注入的 7 个线性层旁路矩阵
peft_config = LoraConfig(
    r=8,
    target_modules=["q_proj",
                    "v_proj",
                    "k_proj",
                    "o_proj",
                    "gate_proj",
                    "down_proj",
                    "up_proj"
                    ],
    task_type=TaskType.CAUSAL_LM,
    lora_alpha=16,
    lora_dropout=0.05
)
model = get_peft_model(model, peft_config)


# ==============================================================================
# 3. 配置训练超参（SFTConfig）：一行开启 NEFTune 等高级特性
# ==============================================================================
sft_config = SFTConfig(output_dir="./output_trl",    # 模型检查点（checkpoint）与日志的输出目录
                       dataset_text_field="text",    # 指定 dataset 中存放完整对话文本的列名
                       neftune_noise_alpha=10,       # 一行开启 NEFTune（往输入 Embedding 注入强度为 10 的均匀噪声，对应 sft_NEFT.py）
                       per_device_train_batch_size=2,# 每张卡每次前向处理的样本数（batch size）
                       max_seq_length=512,           # 单条样本最大 token 长度（避免回答被截断）
                       num_train_epochs=10,          # 总训练轮数
                       learning_rate=2e-4,           # LoRA 常用学习率
                       bf16=True,                    # 开启 bfloat16 混合精度训练（RTX 30/40 系原生支持）
                       logging_steps=5,              # 每隔 5 步打印一次训练 loss 等日志
                       logging_strategy="steps")     # 按 step 频率记录日志


# ==============================================================================
# 4. 配置 Completions-Only 遮罩器并启动全自动训练（SFTTrainer）
# ==============================================================================
# 标识「assistant 回答开始」的边界模板（Qwen2.5 ChatML 格式）
response_template = "<|im_start|>assistant\n"

# 官方封装的 Completions-Only 数据整理器（对应 sft_completions_only.py 里手写的 sft_collate）：
# 会自动定位 response_template，将它之前的提问部分 label 设为 -100（交由 cross_entropy 自动忽略，只算回答部分 loss）
collator = DataCollatorForCompletionOnlyLM(response_template, tokenizer=tokenizer)

# 组装 SFTTrainer：自动接管 DataLoader、混合精度、错位算 Loss、反向传播、梯度裁剪、学习率调度与权重保存
trainer = SFTTrainer(
    model=model,
    tokenizer=tokenizer,
    train_dataset=dataset,
    args=sft_config,
    data_collator=collator
)

# 一键启动训练
trainer.train()