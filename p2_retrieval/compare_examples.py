"""[B - Ngày 4] Tìm câu mà BM25 thắng dense và ngược lại, xuất ra để đọc và giải thích.

  python p2_retrieval/compare_examples.py
  python p2_retrieval/compare_examples.py --a bm25 --b dense:bge-m3_cfull --n 5

Cần chạy eval_retrievers.py cho hai retriever này trước.
"""
import argparse
import random
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))
from common.data import load_corpus, load_questions  # noqa: E402
from common.report import load_run  # noqa: E402
from config import RESULTS_DIR, SEED  # noqa: E402
from p2_retrieval.eval_retrievers import run_name  # noqa: E402


def section(title: str, items: list, qs: dict, ra: dict, rb: dict, a: str, b: str, corpus: dict) -> list[str]:
    lines = [f"## {title}", ""]
    for i, qid in enumerate(items, 1):
        q = qs[qid]
        gold_titles = [corpus[p]["title"] for p in q["gold_passage_ids"]]
        lines += [f"### {i}. ({q['source']}) {q['question']}", "",
                  f"- **Đoạn đúng:** {' | '.join(gold_titles)}",
                  f"- **{a}** Recall@5 = {ra[qid]['recall@5']:.2f}, top-3: "
                  + " | ".join(corpus[p]["title"] for p in ra[qid]["top_passages"][:3]),
                  f"- **{b}** Recall@5 = {rb[qid]['recall@5']:.2f}, top-3: "
                  + " | ".join(corpus[p]["title"] for p in rb[qid]["top_passages"][:3]),
                  "- **Giải thích (bạn tự viết):** ", ""]
    return lines


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", default="bm25")
    ap.add_argument("--b", default="dense:bge-m3_cfull")
    ap.add_argument("--n", type=int, default=5)
    args = ap.parse_args()

    ra = {r["id"]: r for r in load_run(run_name(args.a))}
    rb = {r["id"]: r for r in load_run(run_name(args.b))}
    common_ids = [i for i in ra if i in rb]
    a_wins = [i for i in common_ids if ra[i]["recall@5"] > rb[i]["recall@5"]]
    b_wins = [i for i in common_ids if rb[i]["recall@5"] > ra[i]["recall@5"]]
    print(f"{args.a} thắng {len(a_wins)} câu, {args.b} thắng {len(b_wins)} câu, "
          f"hòa {len(common_ids) - len(a_wins) - len(b_wins)} câu (theo Recall@5)")

    rng = random.Random(SEED)
    qs = {q["id"]: q for q in load_questions()}
    corpus = load_corpus()
    lines = [f"# {args.a} và {args.b}: ví dụ thắng thua", ""]
    lines += section(f"{args.a} thắng", rng.sample(a_wins, min(args.n, len(a_wins))), qs, ra, rb, args.a, args.b, corpus)
    lines += section(f"{args.b} thắng", rng.sample(b_wins, min(args.n, len(b_wins))), qs, ra, rb, args.a, args.b, corpus)
    out = RESULTS_DIR / "p2_examples.md"
    out.write_text("\n".join(lines), encoding="utf-8")
    print(f"Đã xuất ví dụ vào {out}")


if __name__ == "__main__":
    main()
