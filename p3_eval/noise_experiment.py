"""[B - Ngày 5] Thí nghiệm gây nhiễu: thay đổi tài liệu đưa vào prompt, giữ nguyên câu hỏi.

  python p3_eval/noise_experiment.py

Các điều kiện (tập dev 150 câu):
  oracle        chỉ các đoạn đúng
  oracle_noise  đoạn đúng + 4 đoạn gây nhiễu, xáo trộn thứ tự
  noise_only    chỉ 5 đoạn gây nhiễu (LLM nên trả lời "unknown")
  pos_start     10 đoạn, đoạn đúng ở ĐẦU danh sách
  pos_middle    10 đoạn, đoạn đúng ở GIỮA
  pos_end       10 đoạn, đoạn đúng ở CUỐI

Đoạn gây nhiễu là các đoạn KHÔNG đúng nhưng BM25 xếp cao nhất cho câu hỏi đó,
tức là đoạn "trông có vẻ liên quan", khó hơn nhiều so với đoạn ngẫu nhiên.
Kết quả mỗi điều kiện lưu ở results/p3_noise_<điều kiện>.jsonl. Chấm bằng LLM-judge ở Ngày 6.
"""
import random
import sys
from pathlib import Path

from tqdm import tqdm

sys.path.append(str(Path(__file__).resolve().parent.parent))
from common.bm25 import BM25Index  # noqa: E402
from common.data import load_corpus, load_subset  # noqa: E402
from common.llm import LLMClient  # noqa: E402
from common.metrics import exact_match, f1  # noqa: E402
from common.rag import answer_with_passages, is_unknown  # noqa: E402
from common.report import print_table, save_run, summarize  # noqa: E402
from config import SEED  # noqa: E402

CONDITIONS = ["oracle", "oracle_noise", "noise_only", "pos_start", "pos_middle", "pos_end"]
METRICS = ["em", "f1", "unknown"]


def build_context(cond: str, gold: list[dict], distractors: list[dict], rng: random.Random) -> list[dict]:
    if cond == "oracle":
        return gold
    if cond == "oracle_noise":
        docs = gold + distractors[:4]
        rng.shuffle(docs)
        return docs
    if cond == "noise_only":
        return distractors[:5]
    n_noise = 10 - len(gold)
    noise = distractors[:n_noise]
    if cond == "pos_start":
        return gold + noise
    if cond == "pos_end":
        return noise + gold
    half = len(noise) // 2                      # pos_middle
    return noise[:half] + gold + noise[half:]


def main() -> None:
    questions = load_subset("dev")
    corpus = load_corpus()
    bm25 = BM25Index().load()
    llm = LLMClient()

    # Chuẩn bị đoạn đúng và đoạn gây nhiễu cho từng câu một lần
    prepared = []
    for q in questions:
        gold = [{**corpus[p], "passage_id": p} for p in q["gold_passage_ids"]]
        hits = bm25.search(q["question"], 30)
        distractors = [h for h in hits if h["passage_id"] not in q["gold_passage_ids"]][:10]
        prepared.append((q, gold, distractors))

    for cond in CONDITIONS:
        rng = random.Random(SEED)
        rows = []
        for q, gold, distractors in tqdm(prepared, desc=cond):
            docs = build_context(cond, gold, distractors, rng)
            out = answer_with_passages(q["question"], docs, llm)
            rows.append({"id": q["id"], "source": q["source"], "question": q["question"],
                         "answers": q["answers"], "condition": cond, **out,
                         "em": exact_match(out["prediction"], q["answers"]),
                         "f1": f1(out["prediction"], q["answers"]),
                         "unknown": int(is_unknown(out["prediction"]))})
        summary = summarize(rows, METRICS)
        save_run(f"p3_noise_{cond}", {"condition": cond}, rows, summary)
        print_table(summary, METRICS, title=f"Điều kiện: {cond}")


if __name__ == "__main__":
    main()
