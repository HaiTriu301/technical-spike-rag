"""Các thước đo dùng chung.

- exact_match, f1: chấm câu trả lời (cách tính chuẩn của SQuAD)
- recall_at_k, mrr: chấm bước truy xuất, so với gold_passage_ids
"""
import re
import string
from collections import Counter


def normalize_answer(s: str) -> str:
    """Chữ thường, bỏ dấu câu, bỏ a/an/the, gộp khoảng trắng."""
    s = s.lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def exact_match(prediction: str, answers: list[str]) -> float:
    """1.0 nếu câu trả lời trùng khớp MỘT trong các đáp án sau khi chuẩn hóa, ngược lại 0.0."""
    pred = normalize_answer(prediction)
    return float(any(pred == normalize_answer(a) for a in answers))


def _f1_single(prediction: str, answer: str) -> float:
    pred_tokens = normalize_answer(prediction).split()
    gold_tokens = normalize_answer(answer).split()
    if not pred_tokens or not gold_tokens:
        return float(pred_tokens == gold_tokens)
    common = Counter(pred_tokens) & Counter(gold_tokens)
    n_same = sum(common.values())
    if n_same == 0:
        return 0.0
    precision = n_same / len(pred_tokens)
    recall = n_same / len(gold_tokens)
    return 2 * precision * recall / (precision + recall)


def f1(prediction: str, answers: list[str]) -> float:
    """F1 theo từng từ, lấy giá trị cao nhất trên các đáp án."""
    return max(_f1_single(prediction, a) for a in answers)


def recall_at_k(retrieved_ids: list[str], gold_ids: list[str], k: int) -> float:
    """Tỉ lệ đoạn đúng nằm trong k đoạn đầu tiên được truy xuất."""
    if not gold_ids:
        return 0.0
    top_k = set(retrieved_ids[:k])
    return sum(g in top_k for g in gold_ids) / len(gold_ids)


def mrr(retrieved_ids: list[str], gold_ids: list[str]) -> float:
    """1 / thứ hạng của đoạn đúng đầu tiên (0 nếu không có đoạn đúng nào)."""
    gold = set(gold_ids)
    for rank, pid in enumerate(retrieved_ids, start=1):
        if pid in gold:
            return 1.0 / rank
    return 0.0