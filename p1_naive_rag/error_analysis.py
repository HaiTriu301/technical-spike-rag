"""[A - Ngày 4] Phân loại lỗi của một run Naive RAG và xuất ví dụ để đọc tay.

  python p1_naive_rag/error_analysis.py --run p1_e1_4_rag

Một câu bị coi là SAI khi F1 < 0.5. Mỗi câu sai được xếp vào một trong ba loại:
  - truy_xuat : không đoạn đúng nào được đưa vào prompt (Recall = 0)
  - thieu_buoc: chỉ lấy được một phần đoạn đúng (0 < Recall < 1), thường gặp ở câu nhiều bước
  - sinh      : đã có đủ đoạn đúng (Recall = 1) mà LLM vẫn trả lời sai
"""
import argparse
import random
import sys
from collections import Counter
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))
from common.data import load_corpus  # noqa: E402
from common.report import load_run  # noqa: E402
from config import RESULTS_DIR, SEED  # noqa: E402

LABELS = {"truy_xuat": "Lỗi truy xuất", "thieu_buoc": "Thiếu bước (lấy được một phần)",
          "sinh": "Lỗi sinh (đã đủ đoạn đúng)"}


def classify(row: dict) -> str | None:
    if row["f1"] >= 0.5:
        return None
    if row["recall"] == 0:
        return "truy_xuat"
    return "thieu_buoc" if row["recall"] < 1 else "sinh"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="p1_e1_4_rag")
    ap.add_argument("--n", type=int, default=10, help="số ví dụ xuất ra để đọc tay")
    args = ap.parse_args()

    rows = load_run(args.run)
    corpus = load_corpus()
    for r in rows:
        r["error"] = classify(r)
    wrong = [r for r in rows if r["error"]]

    print(f"Run {args.run}: {len(wrong)}/{len(rows)} câu sai (F1 < 0.5)\n")
    print(f"{'nguồn':10s} " + " ".join(f"{k:>11s}" for k in LABELS) + "    tổng sai")
    for src in ["squad", "hotpotqa", "musique", "all"]:
        rs = [r for r in wrong if src == "all" or r["source"] == src]
        c = Counter(r["error"] for r in rs)
        print(f"{src:10s} " + " ".join(f"{c[k]:>11d}" for k in LABELS) + f"    {len(rs):>8d}")

    # Lấy ví dụ đều giữa các loại lỗi
    rng = random.Random(SEED)
    picked = []
    for kind in LABELS:
        pool = [r for r in wrong if r["error"] == kind]
        picked += rng.sample(pool, min(len(pool), max(1, args.n // len(LABELS) + 1)))
    rest = [r for r in wrong if r not in picked]          # thiếu thì lấy thêm cho đủ n ví dụ
    picked += rng.sample(rest, min(len(rest), max(0, args.n - len(picked))))
    picked = picked[:args.n]

    lines = [f"# Ví dụ lỗi của {args.run}", "",
             "Đọc từng ví dụ và điền cột **Nhận xét** bằng lời của bạn: vì sao sai, máy phân loại có đúng không.", ""]
    for i, r in enumerate(picked, 1):
        lines += [f"## {i}. [{LABELS[r['error']]}] ({r['source']}, {r['hops']} bước)", "",
                  f"- **Câu hỏi:** {r['question']}",
                  f"- **Đáp án đúng:** {' | '.join(r['answers'])}",
                  f"- **Dự đoán:** {r['prediction']}",
                  f"- **Recall:** {r['recall']:.2f}",
                  "- **Các đoạn đã đưa vào prompt:**"]
        for pid in r["retrieved_ids"]:
            lines.append(f"    - {corpus[pid]['title']}")
        lines += ["- **Nhận xét:** ", ""]
    out = RESULTS_DIR / f"{args.run}_errors.md"
    out.write_text("\n".join(lines), encoding="utf-8")
    print(f"\nĐã xuất {len(picked)} ví dụ vào {out}")


if __name__ == "__main__":
    main()