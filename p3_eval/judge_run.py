"""[A - Ngày 5] Chấm lại một run bằng LLM-judge (và faithfulness nếu muốn).

  python p3_eval/judge_run.py --run p1_e1_2_k5 --faith

Tạo run mới <tên run>_judged có thêm 2 cột:
  judge    : 1 nếu LLM-judge cho là đúng, 0 nếu sai
  faithful : 1 nếu câu trả lời được tài liệu chứng minh, 0 nếu không, trống nếu không áp dụng
"""
import argparse
import sys
from pathlib import Path

from tqdm import tqdm

sys.path.append(str(Path(__file__).resolve().parent.parent))
from common.data import load_corpus  # noqa: E402
from common.eval import faithfulness, get_judge, llm_judge  # noqa: E402
from common.report import load_run, print_table, save_run, summarize  # noqa: E402

METRICS = ["em", "f1", "judge", "faithful"]


def judge_rows(rows: list[dict], with_faith: bool = False) -> list[dict]:
    corpus = load_corpus() if with_faith else None
    for r in tqdm(rows, desc="chấm điểm"):
        r["judge"] = int(llm_judge(r["question"], r["answers"], r["prediction"]))
        if with_faith:
            passages = [{**corpus[p], "passage_id": p} for p in r.get("retrieved_ids", [])]
            fa = faithfulness(r["prediction"], passages)
            r["faithful"] = None if fa is None else int(fa)
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="tên run đã có trong results/")
    ap.add_argument("--faith", action="store_true", help="chấm thêm faithfulness")
    args = ap.parse_args()

    rows = judge_rows(load_run(args.run), args.faith)
    summary = summarize(rows, METRICS)
    name = f"{args.run}_judged"
    save_run(name, {"from_run": args.run, "judge": get_judge().model}, rows, summary)
    print_table(summary, METRICS, title=name)

    # Những câu EM và LLM-judge không đồng ý: đáng đọc nhất
    diff = [r for r in rows if bool(r["em"]) != bool(r["judge"])]
    print(f"\nEM và LLM-judge không đồng ý ở {len(diff)}/{len(rows)} câu. Vài ví dụ:")
    for r in diff[:5]:
        print(f"  - Q: {r['question']}\n    gold: {r['answers'][0]} | dự đoán: {r['prediction']} "
              f"| EM={int(r['em'])} judge={r['judge']}")
    print(f"\nĐã lưu results/{name}.jsonl")


if __name__ == "__main__":
    main()