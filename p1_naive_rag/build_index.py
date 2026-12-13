"""[A - Ngày 2] Xây chỉ mục dense và đo ngay chất lượng truy xuất (không cần LLM).

Ví dụ:
  python p1_naive_rag/build_index.py --model bge-m3 --chunk full
  python p1_naive_rag/build_index.py --model bge-m3 --chunk 96
  python p1_naive_rag/build_index.py --model bge-m3 --chunk 48
Thêm --force để xây lại dù chỉ mục đã có.
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))
from common.data import load_corpus, load_questions  # noqa: E402
from common.dense import DenseIndex  # noqa: E402
from common.report import print_table, save_run, summarize  # noqa: E402
from common.retrieval_eval import evaluate_retriever  # noqa: E402

METRICS = ["recall@1", "recall@3", "recall@5", "recall@10", "mrr", "latency_s"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="bge-m3", help="tên ngắn trong config.EMBED_MODELS")
    ap.add_argument("--chunk", default="full", help="số từ mỗi chunk, hoặc 'full' để giữ nguyên đoạn")
    ap.add_argument("--force", action="store_true", help="xây lại dù đã có")
    args = ap.parse_args()

    chunk = None if args.chunk == "full" else int(args.chunk)
    index = DenseIndex(args.model, chunk)
    if index.exists() and not args.force:
        print(f"[đã có] {index.name}, nạp lại (thêm --force để xây lại)")
        index.load()
    else:
        index.build(load_corpus())

    questions = load_questions()
    start = time.perf_counter()
    rows = evaluate_retriever(index, questions)
    print(f"[đánh giá] {len(questions)} câu trong {time.perf_counter() - start:.0f}s")

    summary = summarize(rows, METRICS)
    run = f"p1_retrieval_{index.name}"
    save_run(run, {"index": index.name, "n_chunks": len(index.chunks)}, rows, summary)
    print_table(summary, METRICS, title=f"Truy xuất với {index.name} ({len(index.chunks)} chunk)")
    print(f"\nĐã lưu results/{run}.summary.json")


if __name__ == "__main__":
    main()