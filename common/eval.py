# common/eval.py
import re
import string
from collections import Counter
from statistics import mean


def normalize(text: str) -> str:
    """Chuẩn hóa cho bộ câu hỏi tiếng Anh của thí nghiệm."""
    text = text.lower().translate(str.maketrans("", "", string.punctuation))
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    return " ".join(text.split())


def answer_scores(prediction: str, answers: list[str]) -> tuple[int, float]:
    """Trả về EM và F1 tốt nhất trên các đáp án chuẩn của một câu."""
    if not answers:
        raise ValueError("Câu hỏi thiếu đáp án chuẩn")

    predicted = normalize(prediction)
    pred_words = predicted.split()
    pred_counts = Counter(pred_words)
    best_em, best_f1 = 0, 0.0

    for answer in answers:
        gold = normalize(answer)
        gold_words = gold.split()
        best_em = max(best_em, int(predicted == gold))

        overlap = sum((pred_counts & Counter(gold_words)).values())
        if overlap:
            f1 = 2 * overlap / (len(pred_words) + len(gold_words))
            best_f1 = max(best_f1, f1)

    return best_em, best_f1


def recall_at_k(ranked_ids: list[str], gold_ids: list[str], k: int) -> float:
    if k < 1:
        raise ValueError("k phải từ 1 trở lên")
    gold = set(gold_ids)
    if not gold:
        raise ValueError("Câu hỏi thiếu gold_passage_ids")

    found = gold.intersection(ranked_ids[:k])
    return len(found) / len(gold)


def reciprocal_rank(ranked_ids: list[str], gold_ids: list[str]) -> float:
    gold = set(gold_ids)
    if not gold:
        raise ValueError("Câu hỏi thiếu gold_passage_ids")

    for rank, passage_id in enumerate(ranked_ids, start=1):
        if passage_id in gold:
            return 1.0 / rank
    return 0.0


def mrr(rankings: list[list[str]], gold_lists: list[list[str]]) -> float:
    if not rankings or len(rankings) != len(gold_lists):
        raise ValueError("Cần một danh sách ID chuẩn cho mỗi câu truy xuất")
    return mean(
        reciprocal_rank(ranked, gold)
        for ranked, gold in zip(rankings, gold_lists)
    )