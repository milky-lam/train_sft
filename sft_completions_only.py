"""
手撕 SFT（仅回答部分算 Loss / Completions-Only）+ QLoRA 微调原理演示脚本：
核心思想：
  1. 用 4-bit 量化（QLoRA）加载基座大模型并挂载 LoRA 旁路，大幅降低显存占用；
  2. 在 collate_fn 中构造 loss_mask，将 system / user 提问部分置 0、仅 assistant 回答部分置 1；
  3. 训练循环里手动将 logits 和 labels 错开 1 位（Next-Token Prediction），乘以 loss_mask 后再反向传播。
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
        """逐行读取 JSONL 格式的问答数据，每行形如 {"query": "...", "answer": "..."}"""
        items = []
        with open(file_path, "r", encoding="utf8")as f:
            for line in f:
                item = json.loads(line)
                items.append(item)
        return items

    def __getitem__(self, index):
        """将单条问答拼成多角色对话，并用 tokenizer 自带的模板渲染成纯文本（暂不转 token ID）"""
        example = self.examples[index]
        dialog = [{"role": "system", "content": "You are a helpful assistant."},
                  {"role": "user", "content": example["query"]},
                  {"role": "assistant", "content": example["answer"]}]
        # tokenize=False：先返回拼接好的字符串，留到后面的 sft_collate 里按 batch 统一分词和 padding
        chat = self.tokenizer.apply_chat_template(dialog, tokenize=False)
        return chat

    def __len__(self):
        return len(self.examples)


# ==============================================================================
# 2. 加载分词器、4-bit 量化基座模型，并注入 LoRA 可训练旁路（QLoRA）
# ==============================================================================
model_path = r'E:\Users\koen\models\Qwen2.5-0.5B-Instruct'
tokenizer = AutoTokenizer.from_pretrained(model_path)
tokenizer.padding_side = "right"          # 训练时统一在右侧补齐 pad_token
# Qwen2.5 原生自带独立的 pad_token (<|endoftext|>)，与 eos_token (<|im_end|>) 不同，仅在缺失时兜底
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

# 4-bit NF4 量化配置（QLoRA 核心：权重以 4-bit 存显存，前向/反向计算时反量化到 bfloat16）
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_use_double_quant=True,      # 二次量化，进一步压缩量化常数本身占用的显存
    bnb_4bit_quant_type="nf4",           # NormalFloat4，专为正态分布权重设计的 4-bit 数据类型
    bnb_4bit_compute_dtype=torch.bfloat16
)
# 4-bit 量化模型通过 device_map="auto" 直接加载到 GPU（不需要再手动调用 model.to("cuda")）
model = AutoModelForCausalLM.from_pretrained(
    model_path,
    quantization_config=bnb_config,
    device_map="auto"
)

# 配置 LoRA 低秩旁路：冻结原模型主干权重 W0，仅训练注入的低秩矩阵 A、B（h = W0*x + (alpha/r)*B*A*x）
peft_config = LoraConfig(
    r=8,                                 # 低秩维度（秩越小参数量越少）
    target_modules=["q_proj",            # Attention 层的 Q / K / V / O 投影矩阵
                    "v_proj",
                    "k_proj",
                    "o_proj",
                    "gate_proj",         # MLP（SwiGLU）层的三个线性投影矩阵
                    "down_proj",
                    "up_proj"
                    ],
    task_type=TaskType.CAUSAL_LM,
    lora_alpha=16,                       # 缩放系数 alpha，实际旁路缩放比例为 lora_alpha / r = 2
    lora_dropout=0.05
)
model = get_peft_model(model, peft_config)
model.print_trainable_parameters()       # 打印可训练参数量与总参数量占比

# 只会更新 requires_grad=True 的 LoRA 参数，冻结的 4-bit 主干不分配梯度与优化器状态
optimizer = torch.optim.AdamW(model.parameters(), lr=2e-4)


# ==============================================================================
# 3. 核心：构造 Completions-Only 的 loss_mask（只让 assistant 回答部分算 Loss）
# ==============================================================================
def sft_collate(batch, tokenizer, end_str, max_length):
    """
    将一个 batch 的对话字符串统一分词、padding，并为每条样本生成对应的 loss_mask。
    - batch     : list[str]，来自 SFTDataset.__getitem__ 的对话文本列表
    - end_str   : 标识「assistant 回答即将开始」的模板边界字符串（Qwen2.5 为 "<|im_start|>assistant\n"）
    - max_length: 单条样本最大 token 长度（超出截断，不足补 pad）
    """
    # 批量分词并右侧补齐到 batch 内最长长度（上限 max_length），得到 input_ids 和 attention_mask
    inputs = tokenizer(batch, max_length=max_length, padding=True, truncation=True)
    input_ids = inputs["input_ids"]
    attention_masks = inputs["attention_mask"]
    input_len = len(input_ids[0])        # padding 后 batch 内每条序列长度相同，均为 input_len

    # 将边界标记转成 token ID 列表（不自动添加额外特殊 token），用于在每条样本的 input_ids 中做子序列匹配
    end_ids = tokenizer(end_str, add_special_tokens=False)["input_ids"]
    end_id_len = len(end_ids)

    loss_mask = []
    for input_id, attn_mask in zip(input_ids, attention_masks):
        # 从后往前滑动窗口，寻找最后一次出现 assistant 开头标记的位置 i（兼容多轮对话）
        for i in range(len(input_id) - end_id_len, -1, -1):
            if input_id[i:i + end_id_len] == end_ids:
                # 因为后续训练要做「错位预测」（用位置 t 预测 t+1），所以有效预测步数是 input_len - 1
                # 先用 attn_mask[1:] 初始化（自动把右侧补齐的 pad_token 置 0，非 pad 位置为 1）
                # 再把「提问 + assistant 头部」对应的位置全部置 0：
                #   assistant 头部最后一个 token 位于下标 (i + end_id_len - 1)，
                #   它在错位预测中正好用来预测「回答的第 1 个 token」，所以这一位必须保留为 1！
                mask = list(attn_mask[1:])
                mask[:i + end_id_len - 1] = [0] * (i + end_id_len - 1)
                loss_mask.append(mask)
                break
            if i == 0:  # 如果没找到 assistant 头部（说明提问过长，回答部分已被 max_length 截断），整条样本不参与算 loss
                loss_mask.append([0] * (input_len - 1))

    # 转成 PyTorch 张量返回：input_ids 形状 [B, L]，loss_mask 形状 [B, L-1]
    inputs = {k: torch.tensor(v) for k, v in inputs.items()}
    loss_mask = torch.tensor(loss_mask, dtype=torch.float32)
    return inputs, loss_mask


# 固定 sft_collate 的额外参数，适配 DataLoader 的 collate_fn(batch) 接口
# Qwen2.5 ChatML 模板中 assistant 回答前的边界为 "<|im_start|>assistant\n"
collate_fn = functools.partial(sft_collate,
                               tokenizer=tokenizer,
                               end_str="<|im_start|>assistant\n",
                               max_length=512)

sft_dataset = SFTDataset("./data/sft_data.json", tokenizer)
data_loader = DataLoader(sft_dataset, batch_size=2, collate_fn=collate_fn, shuffle=True)
epoch = 10


# ==============================================================================
# 4. 训练循环：前向传播 -> 手动错位对齐 -> 乘以 loss_mask -> 反向传播更新 LoRA
# ==============================================================================
for i in range(epoch):
    for inputs, loss_mask in data_loader:
        inputs = {k: v.to("cuda") for k, v in inputs.items()}
        loss_mask = loss_mask.to("cuda")

        # 4.1 前向传播并手动错位（Next-Token Prediction 核心）：
        #   - model(**inputs).logits 形状为 [B, L, V]（V 为词表大小）
        #   - logits[:, :-1, :]：去掉最后一个位置（它后面没有目标词），形状 [B, L-1, V]
        #   - labels = input_ids[:, 1:]：整段往左移 1 位，去掉最开头位置，形状 [B, L-1]
        #   对齐后，第 t 步的 logits[t] 正好预测第 t+1 个真实 token labels[t]
        logits = model(**inputs).logits[:, :-1, :]
        labels = inputs["input_ids"][:, 1:]

        # 4.2 展平为二维/一维，以适配 F.cross_entropy 的输入要求：
        #   - logits: [B*(L-1), V]
        #   - labels / loss_mask: [B*(L-1)]
        logits = logits.reshape(-1, logits.size(-1))
        labels = labels.reshape(-1)
        loss_mask = loss_mask.reshape(-1)

        # 4.3 逐 token 计算交叉熵损失（reduction="none" 表示暂不求平均，保留每个 token 各自的 loss）
        loss = torch.nn.functional.cross_entropy(logits, labels, reduction="none")

        # 4.4 乘以 loss_mask：提问部分与右侧 padding 的 loss 乘 0 被屏蔽，仅回答部分保留有效 loss
        loss = loss * loss_mask

        # 4.5 仅对有效回答 token 求平均（clamp(min=1) 防止极端全 0 mask 导致除以 0）
        loss = loss.sum() / loss_mask.sum().clamp(min=1)

        # 4.6 反向传播计算 LoRA 参数梯度 -> 优化器更新参数 -> 清空梯度进入下一步
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()
    print(f"epoch {i + 1}/{epoch} | loss: {loss.item():.4f}")