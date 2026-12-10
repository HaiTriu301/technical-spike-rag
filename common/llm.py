# common/llm.py
import json
from time import perf_counter
from urllib.request import Request, urlopen


def ask_llm(prompt: str, model: str = "qwen2.5:7b") -> dict:
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "stream": False,
        "options": {"temperature": 0, "seed": 42},
    }
    request = Request(
        "http://localhost:11434/api/chat",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    start = perf_counter()
    with urlopen(request, timeout=300) as response:
        data = json.load(response)
    elapsed = perf_counter() - start

    return {
        "answer": data["message"]["content"].strip(),
        "model": data["model"],
        "input_tokens": data["prompt_eval_count"],
        "output_tokens": data["eval_count"],
        "llm_seconds": elapsed,
    }