"""Run the live bonus demo against local Qwen GGUF weights on CPU."""

import json
import os
import subprocess
import sys
from argparse import ArgumentParser
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from threading import Thread
from time import time


def chat_handler(tokenizer, model):
    import torch

    class ChatHandler(BaseHTTPRequestHandler):
        def do_POST(self):
            if self.path != "/v1/chat/completions":
                self.send_error(404)
                return
            request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            messages = request["messages"]
            if tokenizer.chat_template:
                prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            else:
                prompt = "".join(f"<|im_start|>{item['role']}\n{item['content']}<|im_end|>\n" for item in messages)
                prompt += "<|im_start|>assistant\n"
            inputs = tokenizer(prompt, return_tensors="pt", add_special_tokens=False)
            prompt_tokens = inputs.input_ids.shape[-1]
            with torch.inference_mode():
                tokens = model.generate(
                    **inputs, max_new_tokens=24, do_sample=False, temperature=None, top_p=None,
                    pad_token_id=tokenizer.eos_token_id,
                    eos_token_id=[tokenizer.convert_tokens_to_ids("<|im_end|>"), tokenizer.eos_token_id],
                )
            completion = tokens[0, prompt_tokens:]
            content = tokenizer.decode(completion, skip_special_tokens=True)
            response = {
                "id": "local-demo",
                "object": "chat.completion",
                "created": int(time()),
                "model": request["model"],
                "choices": [{
                    "index": 0,
                    "message": {"role": "assistant", "content": content},
                    "finish_reason": "stop" if len(completion) < 24 else "length",
                }],
                "usage": {
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": len(completion),
                    "total_tokens": prompt_tokens + len(completion),
                },
            }
            body = json.dumps(response).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    return ChatHandler


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("model_path", type=Path, help="Path to Qwen2.5-0.5B-Instruct GGUF.")
    model_path = parser.parse_args().model_path.resolve()
    if not model_path.is_file():
        parser.error(f"Model file not found: {model_path}")

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    print("Loading Qwen GGUF on CPU...", file=sys.stderr, flush=True)
    torch.set_num_threads(4)
    model_options = {"gguf_file": model_path.name, "local_files_only": True}
    tokenizer = AutoTokenizer.from_pretrained(model_path.parent, **model_options)
    model = AutoModelForCausalLM.from_pretrained(
        model_path.parent, **model_options, dtype=torch.float16, attn_implementation="eager",
    ).eval()

    with HTTPServer(("127.0.0.1", 0), chat_handler(tokenizer, model)) as server:
        Thread(target=server.serve_forever, daemon=True).start()
        try:
            env = dict(
                os.environ, LLM_PROVIDER="custom", LLM_MODEL="qwen2.5-0.5b-instruct",
                CUSTOM_BASE_URL=f"http://127.0.0.1:{server.server_port}/v1",
                CUSTOM_API_KEY="not-needed", LAB_FORCE_OFFLINE="0", PROFILE_DECAY_DAYS="0",
                LANGSMITH_TRACING="false", LANGCHAIN_TRACING_V2="false", PYTHONIOENCODING="utf-8",
            )
            subprocess.run(
                [sys.executable, "lab/src/benchmark.py", "--live-demo"],
                cwd=Path(__file__).resolve().parents[3], env=env, check=True, timeout=180,
            )
        finally:
            server.shutdown()


if __name__ == "__main__":
    main()
