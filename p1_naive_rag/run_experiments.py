"""[A - Ngày 4] Chạy các thí nghiệm E1.1 – E1.4 của Project 1.

  python p1_naive_rag/run_experiments.py e1_1   # kích thước chunk: 48, 96, nguyên đoạn (tập dev)
  python p1_naive_rag/run_experiments.py e1_2   # top-k: 1, 3, 5, 10 với chunk tốt nhất (tập dev)
  python p1_naive_rag/run_experiments.py e1_3   # mô hình embedding: bge-m3 và e5-base (tập dev)
  python p1_naive_rag/run_experiments.py e1_4   # LLM-only, Naive RAG tốt nhất, Oracle (cả 600 câu)
  python p1_naive_rag/run_experiments.py table  # in lại tất cả bảng từ kết quả đã có

Cấu hình "tốt nhất" được chọn tự động theo F1 trung bình của thí nghiệm trước.
Có thể ghi đè bằng --chunk, --k, --model.
"""
import argparse
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))
from common.data import load_corpus  # noqa: E402
from common.dense import DenseIndex  # noqa: E402
from common.report import load_summary, markdown_table  # noqa: E402
from config import RESULTS_DIR  # noqa: E402
from p1_naive_rag.run_rag import run  # noqa: E402

CHUNKS = ["48", "96", "full"]
KS = [1, 3, 5, 10]
MODELS = ["bge-m3", "e5-base"]
METRICS = ["em", "f1", "recall", "tokens", "latency_s"]


def ensure_index(model: str, chunk: str) -> str:
    index = DenseIndex(model, None if chunk == "full" else int(chunk))
    if not index.exists():
        index.build(load_corpus())
    return index.name


def best_of(names: list[str], values: list) -> object:
    """Trả về giá trị ứng với run có F1 trung bình cao nhất."""
    scores = []
    for n, v in zip(names, values):
        if (RESULTS_DIR / f"{n}.summary.json").exists():
            scores.append((load_summary(n)["summary"]["all"]["f1"], v))
    if not scores:
        sys.exit(f"Chưa có kết quả {names}. Chạy thí nghiệm trước đó trước.")
    return max(scores, key=lambda x: x[0])[1]


def best_chunk() -> str:
    return best_of([f"p1_e1_1_c{c}" for c in CHUNKS], CHUNKS)


def best_k() -> int:
    return best_of([f"p1_e1_2_k{k}" for k in KS], KS)


def best_model() -> str:
    return best_of([f"p1_e1_3_{m}" for m in MODELS], MODELS)


def table(title: str, runs: list[tuple[str, str]]) -> str:
    """runs = [(nhãn, tên run)]. Bảng tổng + bảng F1 theo nguồn."""
    have = [(label, load_summary(n)["summary"]) for label, n in runs
            if (RESULTS_DIR / f"{n}.summary.json").exists()]
    if not have:
        return ""
    out = [f"## {title}", "", "Toàn bộ:", "", markdown_table(have, METRICS, "all"), ""]
    out += ["F1 theo nguồn:", "",
            "| Cấu hình | squad | hotpotqa | musique |", "| --- | --- | --- | --- |"]
    for label, s in have:
        cells = [f"{s[g]['f1']:.3f}" if g in s else "-" for g in ["squad", "hotpotqa", "musique"]]
        out.append(f"| {label} | " + " | ".join(cells) + " |")
    return "\n".join(out) + "\n"


def all_tables() -> None:
    parts = [
        table("E1.1 Kích thước chunk (bge-m3, k=5, tập dev)", [(f"chunk {c}", f"p1_e1_1_c{c}") for c in CHUNKS]),
        table("E1.2 Top-k (tập dev)", [(f"k = {k}", f"p1_e1_2_k{k}") for k in KS]),
        table("E1.3 Mô hình embedding (tập dev)", [(m, f"p1_e1_3_{m}") for m in MODELS]),
        table("E1.4 Ba mốc so sánh (600 câu)", [("LLM-only", "p1_e1_4_llm_only"),
                                                ("Naive RAG tốt nhất", "p1_e1_4_rag"),
                                                ("Oracle", "p1_e1_4_oracle")]),
    ]
    text = "# Kết quả Project 1\n\n" + "\n".join(p for p in parts if p)
    (RESULTS_DIR / "p1_experiments.md").write_text(text, encoding="utf-8")
    print(text)
    print(f"Đã lưu {RESULTS_DIR / 'p1_experiments.md'}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("exp", choices=["e1_1", "e1_2", "e1_3", "e1_4", "table"])
    ap.add_argument("--chunk", default=None)
    ap.add_argument("--k", type=int, default=None)
    ap.add_argument("--model", default=None)
    args = ap.parse_args()

    if args.exp == "e1_1":
        for c in CHUNKS:
            run("rag", "dev", k=5, index=ensure_index("bge-m3", c), name=f"p1_e1_1_c{c}")
    elif args.exp == "e1_2":
        chunk = args.chunk or best_chunk()
        print(f"Chunk tốt nhất: {chunk}")
        for k in KS:
            run("rag", "dev", k=k, index=ensure_index("bge-m3", chunk), name=f"p1_e1_2_k{k}")
    elif args.exp == "e1_3":
        chunk, k = args.chunk or best_chunk(), args.k or best_k()
        print(f"Chunk tốt nhất: {chunk}, k tốt nhất: {k}")
        for m in MODELS:
            run("rag", "dev", k=k, index=ensure_index(m, chunk), name=f"p1_e1_3_{m}")
    elif args.exp == "e1_4":
        chunk, k, model = args.chunk or best_chunk(), args.k or best_k(), args.model or best_model()
        print(f"Cấu hình Naive RAG tốt nhất: {model}, chunk {chunk}, k = {k}")
        run("llm_only", "all", name="p1_e1_4_llm_only")
        run("rag", "all", k=k, index=ensure_index(model, chunk), name="p1_e1_4_rag")
        run("oracle", "all", name="p1_e1_4_oracle")
    all_tables()


if __name__ == "__main__":
    main()