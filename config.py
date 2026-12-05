"""项目公共配置：统一管理本地模型路径、数据路径与对话模板边界。"""


class Model:
    path = r"E:\Users\koen\models\Qwen2.5-0.5B-Instruct"
    response_template = "<|im_start|>assistant\n"


class Data:
    sft_path = "./data/sft_data.json"
