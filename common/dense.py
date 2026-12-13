"""Chỉ mục dense: biến mỗi chunk thành vector bằng mô hình embedding, tìm bằng FAISS.

Mỗi chỉ mục có một tên dạng "<mô hình>_c<kích thước chunk>", ví dụ:
  bge-m3_c96    : mô hình bge-m3, chunk 96 từ
  bge-m3_cfull  : mô hình bge-m3, giữ nguyên đoạn văn (không chia)
Chỉ mục lưu trong data/index/<tên>/ gồm embeddings.npy và chunks.jsonl.
"""
import json
import time

import faiss
import numpy as np

from common.chunking import build_chunks
from config import EMBED_MAX_SEQ_LEN, EMBED_MODELS, EMBED_PREFIXES, INDEX_DIR

_MODELS = {}   # nạp mô hình một lần, dùng lại cho các lần sau


def get_device() -> str:
    import torch
    return "cuda" if torch.cuda.is_available() else "cpu"


def load_embedder(model_key: str):
    if model_key not in EMBED_MODELS:
        raise ValueError(f"Không có mô hình '{model_key}'. Các tên hợp lệ: {list(EMBED_MODELS)}")
    if model_key not in _MODELS:
        from sentence_transformers import SentenceTransformer
        device = get_device()
        print(f"[nạp mô hình] {EMBED_MODELS[model_key]} trên {device}")
        model = SentenceTransformer(EMBED_MODELS[model_key], device=device)
        model.max_seq_length = min(model.max_seq_length or EMBED_MAX_SEQ_LEN, EMBED_MAX_SEQ_LEN)
        _MODELS[model_key] = model
    return _MODELS[model_key]


def index_name(model_key: str, chunk_size: int | None) -> str:
    return f"{model_key}_c{chunk_size if chunk_size else 'full'}"


class DenseIndex:
    def __init__(self, model_key: str, chunk_size: int | None = None):
        self.model_key = model_key
        self.chunk_size = chunk_size
        self.name = index_name(model_key, chunk_size)
        self.dir = INDEX_DIR / self.name
        self.index = None
        self.chunks: list[dict] = []
        q_prefix, p_prefix = EMBED_PREFIXES.get(model_key, ("", ""))
        self.q_prefix, self.p_prefix = q_prefix, p_prefix

    @classmethod
    def from_name(cls, name: str) -> "DenseIndex":
        """Tạo từ tên, ví dụ "bge-m3_c96" hoặc "bge-m3_cfull"."""
        model_key, size = name.rsplit("_c", 1)
        return cls(model_key, None if size == "full" else int(size))

    def exists(self) -> bool:
        return (self.dir / "embeddings.npy").exists() and (self.dir / "chunks.jsonl").exists()

    def build(self, corpus: dict, batch_size: int = 32) -> "DenseIndex":
        self.chunks = build_chunks(corpus, self.chunk_size)
        print(f"[xây chỉ mục] {self.name}: {len(self.chunks)} chunk từ {len(corpus)} đoạn")
        model = load_embedder(self.model_key)
        texts = [f"{self.p_prefix}{c['title']}. {c['text']}" for c in self.chunks]
        start = time.perf_counter()
        emb = model.encode(texts, batch_size=batch_size, normalize_embeddings=True,
                           convert_to_numpy=True, show_progress_bar=True).astype("float32")
        print(f"[xây chỉ mục] encode xong trong {time.perf_counter() - start:.0f}s")
        self.dir.mkdir(parents=True, exist_ok=True)
        np.save(self.dir / "embeddings.npy", emb)
        with open(self.dir / "chunks.jsonl", "w", encoding="utf-8") as f:
            for c in self.chunks:
                f.write(json.dumps(c, ensure_ascii=False) + "\n")
        self._make_faiss(emb)
        return self

    def load(self) -> "DenseIndex":
        if not self.exists():
            raise FileNotFoundError(f"Chưa có chỉ mục {self.name}. Chạy p1_naive_rag/build_index.py trước.")
        with open(self.dir / "chunks.jsonl", encoding="utf-8") as f:
            self.chunks = [json.loads(line) for line in f]
        self._make_faiss(np.load(self.dir / "embeddings.npy"))
        return self

    def _make_faiss(self, emb: np.ndarray) -> None:
        # Vector đã chuẩn hóa nên tích vô hướng (inner product) = độ tương đồng cosine
        self.index = faiss.IndexFlatIP(emb.shape[1])
        self.index.add(emb)

    def search(self, query: str, k: int) -> list[dict]:
        return self.search_batch([query], k)[0]

    def search_batch(self, queries: list[str], k: int) -> list[list[dict]]:
        model = load_embedder(self.model_key)
        q_emb = model.encode([self.q_prefix + q for q in queries], normalize_embeddings=True,
                             convert_to_numpy=True, show_progress_bar=False).astype("float32")
        scores, ids = self.index.search(q_emb, k)
        return [[{**self.chunks[i], "score": float(s)} for s, i in zip(row_s, row_i) if i >= 0]
                for row_s, row_i in zip(scores, ids)]