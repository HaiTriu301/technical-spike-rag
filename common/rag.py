"""Pipeline RAG cơ bản. Mọi hàm trả về cùng một dạng dict để dễ so sánh chi phí:

  prediction          câu trả lời đã làm sạch
  retrieved_ids       id các đoạn văn đã đưa vào prompt, theo thứ tự
  tokens              tổng token (vào + ra) của mọi lần gọi LLM
  latency_s           tổng thời gian (truy xuất + LLM)
  n_llm_calls         số lần gọi LLM
  n_retrievals        số lần truy xuất
"""
import re
import time

from common.prompts import PROMPT_NO_CONTEXT, PROMPT_WITH_CONTEXT, SYSTEM_SHORT, format_documents
from common.retrieval_eval import passage_ids


def clean_answer(text: str) -> str:
    """Lấy dòng đầu, bỏ "Answer:", dấu chấm cuối, dấu ngoặc kép."""
    line = next((ln.strip() for ln in text.splitlines() if ln.strip()), "")
    line = re.sub(r"^(final answer|answer|the answer is)\s*[:\-]?\s*", "", line, flags=re.I)
    return line.strip().strip('"').strip("'").rstrip(".").strip()


def is_unknown(prediction: str) -> bool:
    p = prediction.lower()
    return p == "" or "unknown" in p or "not mentioned" in p or "do not contain" in p


def _pack(prediction: str, passages: list[dict], llm_results: list, retrieval_time: float,
          n_retrievals: int) -> dict:
    return {
        "prediction": clean_answer(prediction),
        "retrieved_ids": [p["passage_id"] for p in passages],
        "tokens": sum(r.prompt_tokens + r.completion_tokens for r in llm_results),
        "latency_s": retrieval_time + sum(r.latency for r in llm_results),
        "n_llm_calls": len(llm_results),
        "n_retrievals": n_retrievals,
    }


def answer_no_retrieval(question: str, llm) -> dict:
    """Chiến lược A: LLM trả lời bằng kiến thức có sẵn."""
    r = llm.chat(PROMPT_NO_CONTEXT.format(question=question), system=SYSTEM_SHORT)
    return _pack(r.text, [], [r], 0.0, 0)


def answer_with_passages(question: str, passages: list[dict], llm) -> dict:
    """Trả lời dựa trên các đoạn văn cho trước (dùng cho oracle và thí nghiệm nhiễu)."""
    prompt = PROMPT_WITH_CONTEXT.format(documents=format_documents(passages), question=question)
    r = llm.chat(prompt, system=SYSTEM_SHORT)
    return _pack(r.text, passages, [r], 0.0, 0)


def answer_single_retrieval(question: str, retriever, k: int, llm) -> dict:
    """Chiến lược B (Naive RAG): truy xuất một lần lấy k chunk, rồi sinh câu trả lời."""
    start = time.perf_counter()
    hits = retriever.search(question, k)
    t_retrieval = time.perf_counter() - start
    out = answer_with_passages(question, hits, llm)
    out["latency_s"] += t_retrieval
    out["n_retrievals"] = 1
    out["retrieved_ids"] = passage_ids(hits)
    return out