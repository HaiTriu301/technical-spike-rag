"""Cấu hình chung cho toàn bộ project. Sửa ở đây, không sửa rải rác trong code."""
import os
from pathlib import Path

# ---- Đường dẫn ----
ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
INDEX_DIR = DATA_DIR / "index"          # chỉ mục FAISS, BM25 (nặng, không đưa lên Git)
RESULTS_DIR = ROOT / "results"

QUESTIONS_FILE = DATA_DIR / "questions.jsonl"
CORPUS_FILE = DATA_DIR / "corpus.jsonl"
# 150 câu phức hợp của Project 5. Để trong p5_decompose/ (không phải data/) để chia sẻ qua Git,
# vì có phần do LLM viết lại nên mỗi máy tự tạo sẽ ra khác nhau.
COMPOUND_FILE = ROOT / "p5_decompose" / "compound.jsonl"

# ---- Dữ liệu ----
SEED = 42                     # cố định để ai chạy cũng ra cùng một bộ câu hỏi
N_PER_DATASET = 200           # số câu lấy từ mỗi dataset
TARGET_CORPUS_SIZE = 10_000   # số đoạn văn mong muốn trong corpus
DEV_PER_SOURCE = 50           # tập "dev" 150 câu (50 mỗi nguồn) để thử nhanh

# ---- LLM ----
# "ollama" (chạy trên máy, miễn phí) | "openai" (API OpenAI, mất phí)
# | "custom" (dịch vụ khác có API kiểu OpenAI: Groq, Gemini, OpenRouter...)
LLM_PROVIDER = os.environ.get("LLM_PROVIDER", "ollama")

if LLM_PROVIDER == "ollama":
    LLM_BASE_URL = "http://localhost:11434/v1"   # Ollama có sẵn cổng tương thích OpenAI
    LLM_API_KEY = "ollama"                       # Ollama không cần key, điền gì cũng được
    # qwen2.5-7b-8k = qwen2.5:7b với ngữ cảnh 8192 token, tạo bằng Modelfile (Ngày 1)
    LLM_MODEL = os.environ.get("LLM_MODEL", "qwen2.5-7b-8k")
elif LLM_PROVIDER == "openai":
    LLM_BASE_URL = None                          # dùng địa chỉ mặc định của OpenAI
    LLM_API_KEY = os.environ.get("OPENAI_API_KEY", "")
    LLM_MODEL = os.environ.get("LLM_MODEL", "gpt-4o-mini")
else:  # custom
    LLM_BASE_URL = os.environ.get("LLM_BASE_URL", "")   # ví dụ Groq: https://api.groq.com/openai/v1
    LLM_API_KEY = os.environ.get("LLM_API_KEY", "")
    LLM_MODEL = os.environ.get("LLM_MODEL", "")         # tên mô hình theo trang của dịch vụ

LLM_TEMPERATURE = 0.0   # 0 để kết quả ổn định, chạy lại ra giống nhau
LLM_MAX_TOKENS = 64     # câu trả lời ngắn nên không cần nhiều

# Mô hình dùng để chấm điểm (LLM-as-judge, Project 3). Mặc định dùng chính LLM ở trên.
JUDGE_MODEL = os.environ.get("JUDGE_MODEL", LLM_MODEL)

# ---- Embedding và reranker (Project 1, 2) ----
# Tên ngắn -> tên mô hình trên Hugging Face. Lần đầu dùng, mô hình tự tải về (1–2 GB mỗi mô hình).
EMBED_MODELS = {
    "bge-m3": os.environ.get("EMBED_BGE_M3", "BAAI/bge-m3"),
    "e5-base": os.environ.get("EMBED_E5_BASE", "intfloat/multilingual-e5-base"),
}
# Một số mô hình cần tiền tố trước câu hỏi / đoạn văn (đọc model card của mô hình)
EMBED_PREFIXES = {
    "e5-base": ("query: ", "passage: "),
}
EMBED_MAX_SEQ_LEN = 512          # cắt văn bản dài hơn mức này khi encode
RERANK_MODEL = os.environ.get("RERANK_MODEL", "BAAI/bge-reranker-v2-m3")

# Retriever tốt nhất, chốt sau buổi họp Ngày 4 (xem common/retrievers.py để biết cách viết).
# Project 4 và 5 dùng retriever này.
BEST_RETRIEVER = os.environ.get("BEST_RETRIEVER", "dense:bge-m3_cfull")
BEST_K = int(os.environ.get("BEST_K", "5"))