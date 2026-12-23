"""Chấm điểm bằng LLM (LLM-as-judge) và kiểm tra faithfulness. Dùng chung từ Project 3 trở đi.

- llm_judge   : câu trả lời có ĐÚNG không (so với đáp án chuẩn), chấp nhận cách diễn đạt khác
- faithfulness: câu trả lời có được tài liệu đã truy xuất CHỨNG MINH không (không cần đáp án chuẩn)
"""
from common.llm import LLMClient
from common.prompts import format_documents
from common.rag import is_unknown
from config import JUDGE_MODEL

JUDGE_PROMPT = """You are grading the answer of a question answering system.

Question: {question}
Gold answers: {gold}
Predicted answer: {prediction}

The prediction is correct if it has the same meaning as any gold answer, even if worded differently.
It is incorrect if it is wrong, refers to a different entity, or says the answer is unknown.
Reply with exactly one word: correct or incorrect."""

FAITH_PROMPT = """Documents:
{documents}

Answer: {prediction}

Is the answer supported by the documents above? Reply with exactly one word: yes or no."""

_JUDGE = None


def get_judge() -> LLMClient:
    """LLM dùng để chấm, chỉ cần trả lời 1 từ nên max_tokens nhỏ."""
    global _JUDGE
    if _JUDGE is None:
        _JUDGE = LLMClient(model=JUDGE_MODEL, max_tokens=5)
    return _JUDGE


def llm_judge(question: str, answers: list[str], prediction: str, judge: LLMClient | None = None) -> bool:
    if is_unknown(prediction):
        return False
    judge = judge or get_judge()
    r = judge.chat(JUDGE_PROMPT.format(question=question, gold=" | ".join(answers), prediction=prediction))
    text = r.text.lower()
    return "incorrect" not in text and "correct" in text


def faithfulness(prediction: str, passages: list[dict], judge: LLMClient | None = None) -> bool | None:
    """None khi câu trả lời là "unknown" hoặc không có tài liệu (không có gì để kiểm tra)."""
    if is_unknown(prediction) or not passages:
        return None
    judge = judge or get_judge()
    r = judge.chat(FAITH_PROMPT.format(documents=format_documents(passages), prediction=prediction))
    return r.text.strip().lower().startswith("yes")