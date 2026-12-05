import argparse
from threading import Thread

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, TextIteratorStreamer


def main():
    parser = argparse.ArgumentParser(description="命令行启动本地对话模型（支持流式输出）")
    parser.add_argument(
        "--model",
        type=str,
        default=r"E:\Users\koen\models\Qwen2.5-0.5B-Instruct",
        help="本地模型路径（默认 Qwen2.5-0.5B-Instruct，微调后可传入 ./output_dir）",
    )
    parser.add_argument("--max-new-tokens", type=int, default=512, help="单轮最大生成 token 数")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32

    print(f"正在加载模型: {args.model} ({device}, {dtype}) ...")
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=dtype).to(device)
    model.eval()
    print("加载完成！输入内容开始对话（输入 history 查看上下文，clear 清空上下文，exit/quit/q 退出）。")

    system_msg = {
        "role": "system",
        "content": "你是一个乐于助人的 AI 助手，请仔细记住并结合之前的对话历史，简洁准确地回答用户问题。",
    }
    history = [system_msg]

    while True:
        try:
            user_text = input("\n你: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\n已退出。")
            break

        if not user_text:
            continue
        if user_text.lower() in ("exit", "quit", "q"):
            print("已退出。")
            break
        if user_text.lower() == "clear":
            history = [system_msg]
            print("已清空对话历史。")
            continue
        if user_text.lower() == "history":
            print("\n--- 当前对话历史 ---")
            for idx, msg in enumerate(history):
                print(f"[{idx}] {msg['role']}: {msg['content']}")
            print("--------------------")
            continue

        history.append({"role": "user", "content": user_text})
        inputs = tokenizer.apply_chat_template(
            history,
            tokenize=True,
            add_generation_prompt=True,
            return_tensors="pt",
            return_dict=True,
        ).to(device)

        # 使用 TextIteratorStreamer 实现命令行流式打字机输出
        streamer = TextIteratorStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True)
        gen_kwargs = dict(
            **inputs,
            max_new_tokens=args.max_new_tokens,
            streamer=streamer,
            do_sample=True,
            temperature=0.3,
            top_p=0.9,
        )

        thread = Thread(target=model.generate, kwargs=gen_kwargs)
        thread.start()

        print("模型: ", end="", flush=True)
        reply_chunks = []
        for chunk in streamer:
            print(chunk, end="", flush=True)
            reply_chunks.append(chunk)
        print()
        thread.join()

        history.append({"role": "assistant", "content": "".join(reply_chunks)})


if __name__ == "__main__":
    main()
