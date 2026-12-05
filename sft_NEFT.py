"""
手撕 SFT + NEFTune（Noisy Embedding Fine-Tuning）+ Completions-Only + QLoRA 演示脚本：
在 sft_completions_only.py 基础上，训练前向传播时向输入 Embedding 注入微弱均匀噪声，
从而起到防过拟合与隐式数据增强的效果（推理阶段不加噪，零额外开销）。
"""

import functools
import json
from peft import LoraConfig, TaskType, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from torch.utils.data import DataLoader, Dataset
import torch


# ==============================================================================
# 1. 自定义 SFT 数据集：读取 JSONL 并套用对话模板（Chat Template）
# ==============================================================================
class SFTDataset(Dataset):

    def __init__(self, file_path, tokenizer):
        super().__init__()
        self.file_path = file_path
        self.examples = self._load_data(self.file_path)
        self.tokenizer = tokenizer

    @staticmethod
    def _load_data(file_path):
        items = []
        with open(file_path, "r", encoding="utf8")as f:
            for line in f:
                item = json.loads(line)
                items.append(item)
        return items

    def __getitem__(self, index):
        example = self.examples[index]
        dialog = [{"role": "system", "content": "You are a helpful assistant."},
                  {"role": "user", "content": example["query"]},
                  {"role": "assistant", "content": example["answer"]}]
        chat = self.tokenizer.apply_chat_template(dialog, tokenize=False)
        return chat

    def __len__(self):
        return len(self.examples)


# ==============================================================================
# 2. 加载本地 Qwen2.5-0.5B-Instruct（4-bit 量化）并注入 LoRA 旁路
# ==============================================================================
model_path = r'E:\Users\koen\models\Qwen2.5-0.5B-Instruct'
tokenizer = AutoTokenizer.from_pretrained(model_path)
tokenizer.padding_side = "right"
# Qwen2.5 原生自带独立的 pad_token (<|endoftext|>)，仅在缺失时兜底
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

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
model.print_trainable_parameters()

optimizer = torch.optim.AdamW(model.parameters(), lr=2e-4)


# ==============================================================================
# 3. 构造 Completions-Only 的 loss_mask（屏蔽提问与右侧 padding）
# ==============================================================================
def sft_collate(batch, tokenizer, end_str, max_length):
    inputs = tokenizer(batch, max_length=max_length, padding=True, truncation=True)
    input_ids = inputs["input_ids"]
    attention_masks = inputs["attention_mask"]
    input_len = len(input_ids[0])
    end_ids = tokenizer(end_str, add_special_tokens=False)["input_ids"]
    end_id_len = len(end_ids)

    loss_mask = []
    for input_id, attn_mask in zip(input_ids, attention_masks):
        for i in range(len(input_id) - end_id_len, -1, -1):
            if input_id[i:i + end_id_len] == end_ids:
                # 先用 attn_mask[1:] 屏蔽右侧 pad_token，再把前面提问与 assistant 头部置 0
                mask = list(attn_mask[1:])
                mask[:i + end_id_len - 1] = [0] * (i + end_id_len - 1)
                loss_mask.append(mask)
                break
            if i == 0:  # 所有回答部分都被截断
                loss_mask.append([0] * (input_len - 1))

    inputs = {k: torch.tensor(v) for k, v in inputs.items()}
    loss_mask = torch.tensor(loss_mask, dtype=torch.float32)
    return inputs, loss_mask


collate_fn = functools.partial(sft_collate,
                               tokenizer=tokenizer,
                               end_str="<|im_start|>assistant\n",
                               max_length=512)

sft_dataset = SFTDataset("./data/sft_data.json", tokenizer)
data_loader = DataLoader(sft_dataset, batch_size=2, collate_fn=collate_fn, shuffle=True)
epoch = 10
neftune_noise_alpha = 10  # NEFTune 噪声强度超参（论文常用 5 / 10 / 15）


# ==============================================================================
# 4. 训练循环：Embedding 注入均匀噪声 -> 错位对齐 -> 乘 loss_mask -> 反向传播
# ==============================================================================
for i in range(epoch):
    for inputs, loss_mask in data_loader:
        # 4.1 取出 input_ids 并搬到 GPU，通过词嵌入层得到连续词向量 [B, L, d]
        input_ids = inputs.pop("input_ids").to("cuda")
        input_embeddings = model.get_input_embeddings()(input_ids)

        # 4.2 NEFTune 核心：按 mag_norm = alpha / sqrt(L * d) 计算单元素噪声幅度，并注入均匀噪声
        dims = torch.tensor(
            input_embeddings.size(1) * input_embeddings.size(2),
            device=input_embeddings.device,
            dtype=input_embeddings.dtype
        )
        mag_norm = neftune_noise_alpha / torch.sqrt(dims)
        input_embeddings = input_embeddings + torch.zeros_like(input_embeddings).uniform_(-mag_norm, mag_norm)

        # 4.3 用加噪后的 inputs_embeds 替代 input_ids 送入模型前向传播
        inputs = {k: v.to("cuda") for k, v in inputs.items()}
        inputs["inputs_embeds"] = input_embeddings
        loss_mask = loss_mask.to("cuda")

        # 4.4 手动错位对齐并仅对有效回答 token 计算交叉熵损失
        logits = model(**inputs).logits[:, :-1, :]
        labels = input_ids[:, 1:]
        logits = logits.reshape(-1, logits.size(-1))
        labels = labels.reshape(-1)
        loss_mask = loss_mask.reshape(-1)

        loss = torch.nn.functional.cross_entropy(logits, labels, reduction="none")
        loss = loss * loss_mask
        loss = loss.sum() / loss_mask.sum().clamp(min=1)

        loss.backward()
        optimizer.step()
        optimizer.zero_grad()
    print(f"epoch {i + 1}/{epoch} | loss: {loss.item():.4f}")
