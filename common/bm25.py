"""Chỉ mục BM25: tìm theo từ khóa trùng khớp, có tính độ hiếm của từ.

Đơn vị tìm kiếm là nguyên đoạn văn (không chia chunk), giống chỉ mục dense "_cfull",
để Project 2 so sánh công bằng và gộp được kết quả (hybrid).
"""
import pickle
import re

from rank_bm25 import BM25Okapi

from config import INDEX_DIR

# Các từ quá phổ biến, gần như không giúp phân biệt tài liệu -> bỏ
STOPWORDS = set("""a an the of in on at to for from by with and or but is are was were be been being
this that these those it its as into than then there their they he she his her him them what which who
whom whose when where why how do does did has have had not no yes can could would should will shall
may might must about over under after before between during through up down out off""".split())


def tokenize(text: str) -> list[str]:
    return [t for t in re.findall(r"\w+", text.lower())]


class BM25Index:
    name = "bm25"

    def __init__(self):
        self.path = INDEX_DIR / "bm25.pkl"
        self.bm25 = None
        self.docs: list[dict] = []

    def exists(self) -> bool:
        return self.path.exists()

    def build(self, corpus: dict) -> "BM25Index":
        self.docs = [{"chunk_id": f"{pid}#0", "passage_id": pid, "title": p["title"], "text": p["text"]}
                     for pid, p in corpus.items()]
        self.bm25 = BM25Okapi([tokenize(f"{d['title']} {d['text']}") for d in self.docs])
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.path, "wb") as f:
            pickle.dump({"bm25": self.bm25, "docs": self.docs}, f)
        return self

    def load(self) -> "BM25Index":
        if not self.exists():
            raise FileNotFoundError("Chưa có chỉ mục BM25. Chạy p2_retrieval/build_bm25.py trước.")
        with open(self.path, "rb") as f:
            data = pickle.load(f)
        self.bm25, self.docs = data["bm25"], data["docs"]
        return self

    def search(self, query: str, k: int) -> list[dict]:
        scores = self.bm25.get_scores(tokenize(query))
        top = scores.argsort()[::-1][:k]
        return [{**self.docs[i], "score": float(scores[i])} for i in top]