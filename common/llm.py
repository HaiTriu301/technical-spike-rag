"""Gọi LLM, đồng thời đếm token và đo thời gian cho mỗi lần gọi.

Dùng được cả Ollama (chạy trên máy) lẫn OpenAI (API), vì Ollama có cổng tương thích OpenAI.
"""
import time
from dataclasses import dataclass, field

from openai import OpenAI

from config import (
    LLM_API_KEY, LLM_BASE_URL, LLM_MAX_TOKENS, LLM_MODEL, LLM_PROVIDER, LLM_TEMPERATURE,
)


@dataclass
class LLMResult:
    text: str                 # câu trả lời của LLM
    prompt_tokens: int        # số token đưa vào
    completion_tokens: int    # số token LLM sinh ra
    latency: float            # thời gian gọi, tính bằng giây


@dataclass
class LLMClient:
    model: str = LLM_MODEL
    temperature: float = LLM_TEMPERATURE
    max_tokens: int = LLM_MAX_TOKENS
    # Bộ đếm cộng dồn qua mọi lần gọi, dùng để báo cáo chi phí của cả thí nghiệm
    n_calls: int = field(default=0, init=False)
    total_prompt_tokens: int = field(default=0, init=False)
    total_completion_tokens: int = field(default=0, init=False)
    total_latency: float = field(default=0.0, init=False)

    def __post_init__(self):
        if LLM_PROVIDER == "openai" and not LLM_API_KEY:
            raise RuntimeError("Chưa đặt biến môi trường OPENAI_API_KEY (xem README).")
        if LLM_PROVIDER == "custom" and not (LLM_BASE_URL and LLM_API_KEY and self.model):
            raise RuntimeError("Dùng 'custom' thì phải đặt đủ LLM_BASE_URL, LLM_API_KEY, LLM_MODEL.")
        self._client = OpenAI(base_url=LLM_BASE_URL, api_key=LLM_API_KEY)

    def chat(self, prompt: str, system: str | None = None, retries: int = 3) -> LLMResult:
        messages = ([{"role": "system", "content": system}] if system else []) + \
                   [{"role": "user", "content": prompt}]
        for attempt in range(retries):
            try:
                start = time.perf_counter()
                resp = self._client.chat.completions.create(
                    model=self.model, messages=messages,
                    temperature=self.temperature, max_tokens=self.max_tokens, seed=42,
                )
                latency = time.perf_counter() - start
                break
            except Exception as e:  # mạng chập chờn, server bận... -> chờ rồi thử lại
                if attempt == retries - 1:
                    raise
                wait = 2 ** attempt
                print(f"[LLM lỗi: {e}] thử lại sau {wait}s...")
                time.sleep(wait)

        usage = resp.usage
        result = LLMResult(
            text=(resp.choices[0].message.content or "").strip(),
            prompt_tokens=usage.prompt_tokens if usage else 0,
            completion_tokens=usage.completion_tokens if usage else 0,
            latency=latency,
        )
        self.n_calls += 1
        self.total_prompt_tokens += result.prompt_tokens
        self.total_completion_tokens += result.completion_tokens
        self.total_latency += result.latency
        return result

    def summary(self) -> dict:
        n = max(self.n_calls, 1)
        return {
            "model": self.model,
            "n_calls": self.n_calls,
            "total_tokens": self.total_prompt_tokens + self.total_completion_tokens,
            "avg_tokens_per_call": round((self.total_prompt_tokens + self.total_completion_tokens) / n, 1),
            "avg_latency_s": round(self.total_latency / n, 2),
        }