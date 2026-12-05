"""
最简手撕 SFT（监督微调）原理演示脚本：
展示一次完整的「加载模型 -> 构造对话输入与标签 -> 前向算 loss -> 反向传播更新参数 -> 保存权重」流程。
"""

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from config import Model

# 1. 指定本地预训练模型路径（统一在 config.py 中配置）
model_path = Model.path

# 2. 加载分词器与因果语言模型（bfloat16 半精度可节省约一半显存，RTX 40 系显卡原生支持）
tokenizer = AutoTokenizer.from_pretrained(model_path)
model = AutoModelForCausalLM.from_pretrained(model_path, torch_dtype=torch.bfloat16).to("cuda")

# 3. 定义全量参数优化器（本示例会更新模型的全部参数，属于全量微调 Full Fine-Tuning）
optimizer = torch.optim.AdamW(model.parameters())

# 4. 构造一条标准的多角色 SFT 训练样本（system / user / assistant）
dialog = [
    {"role": "system", "content": "You are a helpful assistant."},
    {"role": "user", "content": "天空为什么是蓝色的？"},
    {"role": "assistant", "content": "这是由于光的散射引起的。"},
]

# 5. 套用模型自带的 Chat Template 并转成 PyTorch 张量字典（包含 input_ids 和 attention_mask）
#    注意：训练时不需要 add_generation_prompt=True，因为 dialog 里已经包含 assistant 的完整回答
inputs = tokenizer.apply_chat_template(dialog, return_tensors="pt", return_dict=True)
inputs = {k: v.to("cuda") for k, v in inputs.items()}

# 6. 构造监督标签 labels（直接复制 input_ids）
#    - CausalLM 内部计算交叉熵时会自动左移一位（用第 t 个 token 预测第 t+1 个 token），无需手动错位
#    - 注意：这种最简写法会对 system、user、assistant 整段都计算 loss；
#      若只想让模型学习 assistant 回答部分，需把前面部分的 label 置为 -100（见 sft_completions_only.py）
inputs["labels"] = inputs["input_ids"].clone()

# 7. 前向传播：因为传入了 labels，模型会自动计算并返回交叉熵损失 output.loss
output = model(**inputs)

# 8. 反向传播与参数更新（标准的 PyTorch 单步训练流程）
loss = output.loss
print("loss:", loss.item())
loss.backward()       # 计算各参数梯度
optimizer.step()      # 用梯度更新模型权重
optimizer.zero_grad() # 清空梯度，避免影响下一步迭代

# 9. 保存微调产物到 output_dir 目录
#    model.save_pretrained 会生成：
#      - config.json            : 模型结构蓝图（层数、隐藏维度、注意力头数、词表大小等）
#      - generation_config.json : 推理时的默认生成参数（eos_token_id、temperature、top_p 等）
#      - model.safetensors      : 微调更新后的全部神经网络权重张量（核心参数文件）
model.save_pretrained("output_dir")

#    tokenizer.save_pretrained 会生成分词器文件（tokenizer.json、tokenizer_config.json、vocab.json 等），
#    保存后 output_dir 才是一个独立完整的模型目录，可直接用 python chat.py --model ./output_dir 加载推理
tokenizer.save_pretrained("output_dir")
