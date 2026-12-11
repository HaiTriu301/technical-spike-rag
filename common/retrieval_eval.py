"""Đánh giá RIÊNG bước truy xuất, không cần gọi LLM.

Một "retriever" là bất kỳ object nào có hàm search(query, k) trả về danh sách hit,
mỗi hit là dict có ít nhất: passage_id, title, text, score.
"""
import time

from common.metrics import mrr


def passage_ids(hits: list[dict]) -> list[str]:
    """Danh sách id đoạn văn theo thứ tự, bỏ trùng (nhiều chunk có thể cùng một đoạn)."""
    return list(dict.fromkeys(h["passage_id"] for h in hits))


def gold_recall(hits: list[dict], gold_ids: list[str]) -> float:
    """Tỉ lệ đoạn đúng xuất hiện trong các hit đã lấy."""
    got = {h["passage_id"] for h in hits}
    return sum(g in got for g in gold_ids) / len(gold_ids) if gold_ids else 0.0


def evaluate_retriever(retriever, questions: list[dict], ks=(1, 3, 5, 10)) -> list[dict]:
    """Chạy retriever trên từng câu hỏi, tính Recall@k (theo số hit k), MRR và thời gian."""
    rows = []
    for q in questions:
        start = time.perf_counter()
        hits = retriever.search(q["question"], max(ks))
        latency = time.perf_counter() - start
        row = {"id": q["id"], "source": q["source"], "hops": q["hops"],
               "mrr": mrr(passage_ids(hits), q["gold_passage_ids"]),
               "latency_s": latency,
               "top_passages": passage_ids(hits)[:10]}
        for k in ks:
            row[f"recall@{k}"] = gold_recall(hits[:k], q["gold_passage_ids"])
        rows.append(row)
    return rows