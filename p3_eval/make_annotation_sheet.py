"""[A - Ngày 5] Tạo file CSV 50 câu để HAI NGƯỜI tự chấm tay (chấm độc lập, không xem nhau).

  python p3_eval/make_annotation_sheet.py --run p1_e1_2_k5_judged

Tạo results/p3_annotation_A.csv và results/p3_annotation_B.csv (nội dung giống nhau).
Mỗi người mở file của mình bằng Excel hoặc Google Sheets, điền cột human_correct:
  1 = câu trả lời đúng (cùng nghĩa với đáp án, dù diễn đạt khác)
  0 = sai, thiếu, hoặc "unknown"
Cột điểm của máy được ẩn đi để không ảnh hưởng người chấm.
"""
import argparse
import csv
import random
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))
from common.report import load_run  # noqa: E402
from config import RESULTS_DIR, SEED  # noqa: E402

FIELDS = ["id", "source", "question", "gold_answers", "prediction", "human_correct"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--n", type=int, default=50)
    args = ap.parse_args()

    rows = load_run(args.run)
    picked = random.Random(SEED).sample(rows, min(args.n, len(rows)))
    for who in ["A", "B"]:
        path = RESULTS_DIR / f"p3_annotation_{who}.csv"
        if path.exists():
            print(f"[bỏ qua] {path.name} đã có, không ghi đè (có thể bạn đã chấm)")
            continue
        # utf-8-sig để Excel đọc đúng ký tự
        with open(path, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=FIELDS)
            w.writeheader()
            for r in picked:
                w.writerow({"id": r["id"], "source": r["source"], "question": r["question"],
                            "gold_answers": " | ".join(r["answers"]),
                            "prediction": r["prediction"], "human_correct": ""})
        print(f"Đã tạo {path}")


if __name__ == "__main__":
    main()