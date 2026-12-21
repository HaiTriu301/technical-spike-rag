"""[A - Ngày 3] Chạy pipeline RAG trên một tập câu hỏi, chấm điểm và lưu kết quả.

Ba chế độ:
  --mode rag       truy xuất k chunk rồi trả lời (Naive RAG)
  --mode llm_only  không truy xuất
  --mode oracle    đưa thẳng các đoạn đúng vào prompt (truy xuất hoàn hảo)

Ví dụ:
  python p1_naive_rag/run_rag.py --mode rag --index bge-m3_c96 --k 5 --subset dev
  python p1_naive_rag/run_rag.py --mode llm_only --subset dev
  python p1_naive_rag/run_rag.py --mode oracle --subset dev
  # Từ Ngày 4 có thể dùng mọi retriever theo cú pháp trong common/retrievers.py:
  python p1_naive_rag/run_rag.py --mode rag --retriever "hybrid:bge-m3_cfull" --k 5 --subset dev
"""
import argparse
import sys
from pathlib import Path

from tqdm import tqdm

sys.path.append(str(Path(__file__).resolve().parent.parent))
from common.data import load_corpus, load_subset  # noqa: E402
from common.llm import LLMClient  # noqa: E402
from common.metrics import exact_match, f1  # noqa: E402
from common.rag import answer_no_retrieval, answer_single_retrieval, answer_with_passages  # noqa: E402
from common.report import print_table, save_run, summarize  # noqa: E402

METRICS = ["em", "f1", "recall", "tokens", "latency_s"]


def make_retriever(index: str | None, retriever: str | None):
    if retriever:
        from common.retrievers import get_retriever
        return get_retriever(retriever), retriever
    from common.dense import DenseIndex
    return DenseIndex.from_name(index).load(), f"dense:{index}"


def run(mode: str, subset: str, k: int = 5, index: str | None = "bge-m3_cfull",
        retriever: str | None = None, name: str | None = None) -> dict:
    """Chạy một cấu hình, trả về summary. Các script thí nghiệm gọi hàm này."""
    questions = load_subset(subset)
    llm = LLMClient()
    r, spec = (None, None)
    corpus = None
    if mode == "rag":
        r, spec = make_retriever(index, retriever)
    elif mode == "oracle":
        corpus = load_corpus()

    rows = []
    for q in tqdm(questions, desc=f"{mode} {spec or ''}"):
        if mode == "rag":
            out = answer_single_retrieval(q["question"], r, k, llm)
        elif mode == "llm_only":
            out = answer_no_retrieval(q["question"], llm)
        elif mode == "oracle":
            out = answer_with_passages(q["question"], [{**corpus[p], "passage_id": p}
                                                       for p in q["gold_passage_ids"]], llm)
        else:
            raise ValueError(mode)
        gold = set(q["gold_passage_ids"])
        rows.append({
            "id": q["id"], "source": q["source"], "hops": q["hops"],
            "question": q["question"], "answers": q["answers"],
            **out,
            "em": exact_match(out["prediction"], q["answers"]),
            "f1": f1(out["prediction"], q["answers"]),
            "recall": (sum(g in out["retrieved_ids"] for g in gold) / len(gold)) if mode != "llm_only" else None,
        })

    if name is None:
        tag = spec.replace(":", "-") if spec else mode
        name = f"p1_{mode}_{tag}_k{k}_{subset}" if mode == "rag" else f"p1_{mode}_{subset}"
    config = {"mode": mode, "subset": subset, "retriever": spec, "k": k, "llm": llm.model}
    summary = summarize(rows, METRICS)
    save_run(name, config, rows, summary)
    print_table(summary, METRICS, title=f"{name}")
    print(f"Đã lưu results/{name}.jsonl và .summary.json | chi phí: {llm.summary()}")
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["rag", "llm_only", "oracle"], default="rag")
    ap.add_argument("--subset", choices=["dev", "all"], default="dev")
    ap.add_argument("--index", default="bge-m3_cfull", help="tên chỉ mục dense (Ngày 3)")
    ap.add_argument("--retriever", default=None, help="spec retriever (từ Ngày 4), ghi đè --index")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--name", default=None, help="tên run, mặc định tự đặt")
    args = ap.parse_args()
    run(args.mode, args.subset, args.k, args.index, args.retriever, args.name)


if __name__ == "__main__":
    main()