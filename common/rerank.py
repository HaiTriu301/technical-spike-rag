"""Reranker: lấy nhiều ứng viên từ một retriever, rồi chấm lại bằng cross-encoder.

Cross-encoder đọc câu hỏi và đoạn văn CÙNG LÚC nên chính xác hơn bi-encoder,
nhưng phải chạy một lần cho mỗi cặp (câu hỏi, đoạn) nên chậm: chỉ dùng cho vài chục ứng viên.
"""
from config import RERANK_MODEL

_MODEL = None


def load_reranker():
    global _MODEL
    if _MODEL is None:
        from sentence_transformers import CrossEncoder

        from common.dense import get_device
        print(f"[nạp mô hình] {RERANK_MODEL} trên {get_device()}")
        _MODEL = CrossEncoder(RERANK_MODEL, max_length=512, device=get_device())
    return _MODEL


class RerankRetriever:
    def __init__(self, base, depth: int = 20):
        self.base = base            # retriever lấy ứng viên
        self.depth = depth          # số ứng viên đưa vào reranker

    def search(self, query: str, k: int) -> list[dict]:
        candidates = self.base.search(query, max(self.depth, k))
        if not candidates:
            return []
        model = load_reranker()
        scores = model.predict([(query, f"{c['title']}. {c['text']}") for c in candidates],
                               show_progress_bar=False)
        ranked = sorted(zip(scores, candidates), key=lambda x: float(x[0]), reverse=True)
        return [{**c, "score": float(s)} for s, c in ranked[:k]]
