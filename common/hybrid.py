"""Hybrid retrieval: gộp kết quả của nhiều retriever bằng Reciprocal Rank Fusion (RRF).

Điểm RRF của một đoạn = tổng 1 / (k_rrf + thứ hạng) qua mọi danh sách có chứa đoạn đó.
Chỉ dùng THỨ HẠNG, không dùng điểm gốc, vì điểm BM25 và điểm cosine có thang đo khác nhau.
"""
from collections import defaultdict


def rrf_fuse(result_lists: list[list[dict]], k_rrf: int = 60) -> list[dict]:
    scores = defaultdict(float)
    first_hit = {}
    for hits in result_lists:
        seen = set()
        for rank, h in enumerate(hits, start=1):
            pid = h["passage_id"]
            if pid in seen:          # một đoạn chỉ tính thứ hạng tốt nhất trong mỗi danh sách
                continue
            seen.add(pid)
            scores[pid] += 1.0 / (k_rrf + rank)
            first_hit.setdefault(pid, h)
    ranked = sorted(scores, key=scores.get, reverse=True)
    return [{**first_hit[pid], "score": scores[pid]} for pid in ranked]


class HybridRetriever:
    def __init__(self, retrievers: list, depth: int = 50, k_rrf: int = 60):
        self.retrievers = retrievers
        self.depth = depth          # mỗi retriever lấy bao nhiêu kết quả trước khi gộp
        self.k_rrf = k_rrf

    def search(self, query: str, k: int) -> list[dict]:
        lists = [r.search(query, max(self.depth, k)) for r in self.retrievers]
        return rrf_fuse(lists, self.k_rrf)[:k]
