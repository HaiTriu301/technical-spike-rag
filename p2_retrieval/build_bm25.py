"""[B - Ngày 2] Xây chỉ mục BM25 và đo chất lượng truy xuất (không cần LLM).

Chạy:  python p2_retrieval/build_bm25.py
Thêm --force để xây lại dù chỉ mục đã có.
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))
from common.bm25 import BM25Index  # noqa: E402
from common.data import load_corpus, load_questions  # noqa: E402
from common.report import print_table, save_run, summarize  # noqa: E402
from common.retrieval_eval import evaluate_retriever  # noqa: E402

METRICS = ["recall@1", "recall@3", "recall@5", "recall@10", "mrr", "latency_s"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    index = BM25Index()
    if index.exists() and not args.force:
        print("[đã có] chỉ mục BM25, nạp lại")
        index.load()
    else:
        start = time.perf_counter()
        index.build(load_corpus())
        print(f"[xây chỉ mục] BM25 xong trong {time.perf_counter() - start:.1f}s")

    rows = evaluate_retriever(index, load_questions())
    summary = summarize(rows, METRICS)
    save_run("p2_retrieval_bm25", {"retriever": "bm25"}, rows, summary)
    print_table(summary, METRICS, title="Truy xuất với BM25")

    # Xem thử 1 câu để hiểu BM25 trả về gì
    q = load_questions(limit=1)[0]
    print(f"\nVí dụ: {q['question']}")
    for h in index.search(q["question"], 3):
        mark = "ĐÚNG" if h["passage_id"] in q["gold_passage_ids"] else "    "
        print(f"  [{mark}] {h['score']:.2f}  {h['title']}: {h['text'][:80]}...")


if __name__ == "__main__":
    main()