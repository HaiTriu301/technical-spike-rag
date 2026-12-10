"""Bước 4: kiểm tra mọi thứ của ngày 1 đã chạy đúng.

Chạy:  python scripts/day1_smoke_test.py

Script làm 3 việc:
  1. Kiểm tra các hàm chấm điểm cho ra kết quả đúng trên ví dụ biết trước
  2. Kiểm tra questions.jsonl và corpus.jsonl hợp lệ
  3. Gọi LLM trả lời 5 câu theo 2 cách và chấm điểm:
       - LLM-only: không đưa tài liệu nào
       - Oracle:   đưa đúng các đoạn chứa đáp án (truy xuất "hoàn hảo")
"""
import json
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))
from common.data import load_corpus, load_questions  # noqa: E402
from common.llm import LLMClient  # noqa: E402
from common.metrics import exact_match, f1, mrr, recall_at_k  # noqa: E402
from config import RESULTS_DIR  # noqa: E402

SYSTEM = "You are a question answering assistant. Answer with a short phrase only, no explanation."

PROMPT_NO_CONTEXT = "Question: {question}\nAnswer:"

PROMPT_WITH_CONTEXT = """Answer the question using only the documents below.
If the documents do not contain the answer, reply "unknown".

{documents}

Question: {question}
Answer:"""


def check_metrics() -> None:
    print("1) Kiểm tra hàm chấm điểm...")
    assert exact_match("The Eiffel Tower", ["eiffel tower"]) == 1.0
    assert exact_match("Paris, France", ["Paris"]) == 0.0
    assert abs(f1("Paris, France", ["Paris"]) - 2 / 3) < 1e-9
    assert recall_at_k(["p1", "p2", "p3"], ["p2", "p9"], k=2) == 0.5
    assert mrr(["p1", "p2", "p3"], ["p3"]) == 1 / 3
    print("   OK\n")


def check_data() -> tuple[list[dict], dict]:
    print("2) Kiểm tra dữ liệu...")
    questions = load_questions()
    corpus = load_corpus()
    missing = [q["id"] for q in questions if not set(q["gold_passage_ids"]) <= corpus.keys()]
    assert not missing, f"Có câu trỏ tới đoạn không tồn tại: {missing[:3]}"
    print(f"   {len(questions)} câu hỏi, {len(corpus)} đoạn văn, mọi đoạn đúng đều có trong corpus. OK\n")
    return questions, corpus


def format_documents(passage_ids: list[str], corpus: dict) -> str:
    return "\n\n".join(
        f"[Document {i}] {corpus[pid]['title']}\n{corpus[pid]['text']}"
        for i, pid in enumerate(passage_ids, start=1)
    )


def main() -> None:
    check_metrics()
    questions, corpus = check_data()

    # Lấy 5 câu: 2 SQuAD, 2 HotpotQA, 1 MuSiQue
    sample = ([q for q in questions if q["source"] == "squad"][:2]
              + [q for q in questions if q["source"] == "hotpotqa"][:2]
              + [q for q in questions if q["source"] == "musique"][:1])

    print("3) Gọi LLM trả lời 5 câu...")
    llm = LLMClient()
    rows = []
    for q in sample:
        no_ctx = llm.chat(PROMPT_NO_CONTEXT.format(question=q["question"]), system=SYSTEM)
        oracle = llm.chat(PROMPT_WITH_CONTEXT.format(
            documents=format_documents(q["gold_passage_ids"], corpus),
            question=q["question"]), system=SYSTEM)

        row = {
            "id": q["id"], "source": q["source"], "question": q["question"],
            "gold": q["answers"],
            "llm_only": no_ctx.text, "llm_only_f1": round(f1(no_ctx.text, q["answers"]), 2),
            "oracle": oracle.text, "oracle_f1": round(f1(oracle.text, q["answers"]), 2),
            "oracle_em": exact_match(oracle.text, q["answers"]),
            "oracle_tokens": oracle.prompt_tokens + oracle.completion_tokens,
            "oracle_latency_s": round(oracle.latency, 2),
        }
        rows.append(row)
        print(f"\n[{q['source']}] {q['question']}")
        print(f"   Đáp án đúng : {q['answers'][0]}")
        print(f"   LLM-only    : {no_ctx.text!r}  (F1={row['llm_only_f1']})")
        print(f"   Oracle      : {oracle.text!r}  (F1={row['oracle_f1']}, "
              f"{row['oracle_tokens']} token, {row['oracle_latency_s']}s)")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out = RESULTS_DIR / "day1_smoke.jsonl"
    with open(out, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    avg = lambda key: round(sum(r[key] for r in rows) / len(rows), 2)  # noqa: E731
    print("\n----- Tổng kết -----")
    print(f"F1 trung bình  LLM-only: {avg('llm_only_f1')}   Oracle: {avg('oracle_f1')}")
    print("Chi phí:", llm.summary())
    print(f"Đã lưu kết quả vào {out}")
    print("\nNgày 1 hoàn thành nếu bạn thấy dòng này mà không có lỗi.")


if __name__ == "__main__":
    main()