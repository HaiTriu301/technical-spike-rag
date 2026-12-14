"""[B - Ngày 3, 4] So sánh nhiều retriever trên cùng tập câu hỏi (không cần LLM).

Ví dụ:
  # Ngày 3: BM25, dense, hybrid
  python p2_retrieval/eval_retrievers.py --specs bm25 dense:bge-m3_cfull hybrid:bge-m3_cfull
  # Ngày 4: thêm reranker
  python p2_retrieval/eval_retrievers.py --specs "rerank:20:hybrid:bge-m3_cfull" "rerank:50:hybrid:bge-m3_cfull"
Mỗi spec lưu thành results/p2_retrieval_<spec>.jsonl; cuối cùng in bảng so sánh.
"""
import argparse
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))
from common.data import load_subset  # noqa: E402
from common.report import markdown_table, print_table, save_run, summarize  # noqa: E402
from common.retrieval_eval import evaluate_retriever  # noqa: E402
from common.retrievers import get_retriever  # noqa: E402

METRICS = ["recall@1", "recall@3", "recall@5", "recall@10", "mrr", "latency_s"]


def run_name(spec: str) -> str:
    return "p2_retrieval_" + spec.replace(":", "-")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--specs", nargs="+", required=True)
    ap.add_argument("--subset", choices=["dev", "all"], default="all")
    args = ap.parse_args()

    questions = load_subset(args.subset)
    results = []
    for spec in args.specs:
        retriever = get_retriever(spec)
        retriever.search("warm up", 1)   # nạp mô hình trước, để không tính vào latency_s của câu đầu
        rows = evaluate_retriever(retriever, questions)
        summary = summarize(rows, METRICS)
        save_run(run_name(spec), {"retriever": spec, "subset": args.subset}, rows, summary)
        print_table(summary, METRICS, title=f"Retriever: {spec}")
        results.append((spec, summary))

    for group in ["all", "squad", "hotpotqa", "musique"]:
        print(f"\n### Nhóm: {group}\n")
        print(markdown_table(results, METRICS, group))


if __name__ == "__main__":
    main()
