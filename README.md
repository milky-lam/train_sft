# 手撕大模型 SFT 微调（原理篇）

本项目通过 4 个由浅入深、单文件自包含的脚本，完整演示大语言模型 **监督微调（SFT）** 从最简全量训练、手撕 QLoRA + Completions-Only + NEFTune，到官方 `trl.SFTTrainer` 托管的全流程原理。默认适配本地 `Qwen2.5-0.5B-Instruct`。

## 项目结构

| 文件 | 说明 |
| :--- | :--- |
| `config.py` | 公共配置：集中管理本地模型路径（`Model.path`）、对话边界模板（`Model.response_template`）与数据路径（`Data.sft_path`） |
| `data/sft_data.json` | 10 条标准 JSON 数组格式的中文问答示例数据 |
| `sft_simple.py` | **① 最简全量微调**：单步演示「加载模型 → 套用对话模板 → 前向算 Loss → 反向传播 → 保存权重」 |
| `sft_completions_only.py` | **② 手撕 QLoRA + Completions-Only**：4-bit NF4 量化 + LoRA 旁路，手动错位并用 `loss_mask` 仅对回答部分算 Loss |
| `sft_NEFT.py` | **③ 手撕 NEFTune**：在 ② 基础上向输入 Embedding 注入均匀分布微弱噪声，防过拟合、提升生成泛化 |
| `sft_trainer.py` | **④ 官方 `trl.SFTTrainer` 封装版**：用 `SFTConfig` + `DataCollatorForCompletionOnlyLM` 一键实现 QLoRA + Completions-Only + NEFTune 三合一 |
| `chat.py` | 命令行流式对话脚本，支持测试原始基座模型或微调后的 `./output_dir` |
| `requirements.txt` | 项目核心依赖及版本约束清单 |

## 环境搭建

建议先根据本机 CUDA 版本安装对应 PyTorch，再安装其余依赖：

```powershell
# 1. 安装 PyTorch（以 CUDA 12.8 为例）
pip install torch --index-url https://download.pytorch.org/whl/cu128

# 2. 安装项目其余依赖
pip install -r requirements.txt
```

## 快速开始

1. 打开 `config.py`，将 `Model.path` 修改为你本机的预训练模型目录（默认 `Qwen2.5-0.5B-Instruct`；如更换 Llama 等其他架构，同步修改 `Model.response_template`）。
2. 按需运行对应脚本：

```powershell
# ① 最简全量微调（权重与分词器保存到 ./output_dir）
python sft_simple.py

# ② 手撕 QLoRA + 仅回答算 Loss（Completions-Only）
python sft_completions_only.py

# ③ 手撕 QLoRA + Completions-Only + NEFTune
python sft_NEFT.py

# ④ 使用 trl.SFTTrainer 一键微调（检查点保存到 ./output_trl）
python sft_trainer.py

# ⑤ 启动命令行流式对话测试
python chat.py
python chat.py --model ./output_dir
```

## 核心原理速览

- **Next-Token 错位预测**：输入 `logits[:, :-1, :]` 对齐左移 1 位的目标 `labels = input_ids[:, 1:]`，逐位置计算交叉熵损失。
- **Completions-Only**：通过 `loss_mask`（或 `-100`）屏蔽 `system`、`user` 提问与右侧 `pad_token`，只让模型为 `assistant` 的回答（及结束符）产生输出梯度。
- **QLoRA**：将基座权重以 4-bit NF4 压缩存放在显存中，计算时临时反量化回 `bfloat16`，仅训练低秩旁路矩阵 $A、B$（0.5B 模型可训练参数占比约 `0.88%`）。
- **NEFTune**：训练前向时给词向量注入幅度为 $\pm \alpha / \sqrt{L \cdot d}$ 的均匀噪声，起到隐式数据增强与正则化作用，推理阶段零额外开销。
