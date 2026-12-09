"""Cấu hình chung cho toàn bộ project. Sửa ở đây, không sửa rải rác trong code."""
import os
from pathlib import Path

# ---- Đường dẫn ----
ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
RESULTS_DIR = ROOT / "results"

QUESTIONS_FILE = DATA_DIR / "questions.jsonl"
CORPUS_FILE = DATA_DIR / "corpus.jsonl"

# ---- Dữ liệu ----
SEED = 42                     # cố định để ai chạy cũng ra cùng một bộ câu hỏi
N_PER_DATASET = 200           # số câu lấy từ mỗi dataset
TARGET_CORPUS_SIZE = 10_000   # số đoạn văn mong muốn trong corpus

# ---- LLM ----
# Chọn MỘT trong hai: "ollama" (chạy trên máy, miễn phí) hoặc "openai" (gọi API, mất phí)
LLM_PROVIDER = os.environ.get("LLM_PROVIDER", "ollama")

if LLM_PROVIDER == "ollama":
    LLM_BASE_URL = "http://localhost:11434/v1"   # Ollama có sẵn cổng tương thích OpenAI
    LLM_API_KEY = "ollama"                       # Ollama không cần key, điền gì cũng được
    LLM_MODEL = os.environ.get("LLM_MODEL", "qwen2.5:7b")
else:
    LLM_BASE_URL = None                          # dùng địa chỉ mặc định của OpenAI
    LLM_API_KEY = os.environ.get("OPENAI_API_KEY", "")
    LLM_MODEL = os.environ.get("LLM_MODEL", "gpt-4o-mini")

LLM_TEMPERATURE = 0.0   # 0 để kết quả ổn định, chạy lại ra giống nhau
LLM_MAX_TOKENS = 64     # câu trả lời ngắn nên không cần nhiều