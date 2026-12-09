"""Bước 2: từ 3 file gốc, tạo data/questions.jsonl và data/corpus.jsonl.

Chạy:  python scripts/build_dataset.py

Kết quả:
  - questions.jsonl: 600 câu hỏi (200 SQuAD + 200 HotpotQA + 200 MuSiQue), mỗi dòng một câu
  - corpus.jsonl:    khoảng 10.000 đoạn văn, mỗi dòng một đoạn
Mọi câu hỏi đều tìm trên CÙNG một corpus.
"""
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))
from config import (  # noqa: E402
    CORPUS_FILE, N_PER_DATASET, QUESTIONS_FILE, RAW_DIR, SEED, TARGET_CORPUS_SIZE,
)

# Câu SQuAD chứa các đại từ này thường phụ thuộc ngữ cảnh ("ông ấy", "nó"...) -> bỏ
PRONOUNS = {"he", "she", "it", "they", "him", "her", "his", "its", "their", "them",
            "this", "these", "that", "those"}


# ---------------------------------------------------------------------------
# Đọc từng dataset về CÙNG một dạng:
#   {"record": <thông tin câu hỏi>, "passages": [(title, text, is_gold), ...]}
# ---------------------------------------------------------------------------
def load_squad(path: Path, rng: random.Random) -> list[dict]:
    data = json.loads(path.read_text(encoding="utf-8"))["data"]
    items = []
    for article in data:
        title = article["title"].replace("_", " ")
        for para in article["paragraphs"]:
            candidates = []
            for qa in para["qas"]:
                if qa.get("is_impossible"):          # SQuAD 2.0 có câu không có đáp án -> bỏ
                    continue
                q = qa["question"].strip()
                words = re.findall(r"[a-z]+", q.lower())
                if len(words) < 6 or PRONOUNS & set(words):
                    continue
                answers = list(dict.fromkeys(a["text"].strip() for a in qa["answers"]))
                if answers:
                    candidates.append((qa["id"], q, answers))
            if not candidates:
                continue
            # Mỗi đoạn văn chỉ lấy 1 câu để câu hỏi đa dạng hơn
            qid, q, answers = rng.choice(candidates)
            items.append({
                "record": {"id": f"squad_{qid}", "source": "squad", "hops": 1,
                           "question": q, "answers": answers},
                "passages": [(title, para["context"].strip(), True)],
            })
    return items


def load_hotpot(path: Path) -> list[dict]:
    data = json.loads(path.read_text(encoding="utf-8"))
    items = []
    for ex in data:
        gold_titles = {t for t, _ in ex["supporting_facts"]}
        passages = [(title, "".join(sents).strip(), title in gold_titles)
                    for title, sents in ex["context"]]
        items.append({
            "record": {"id": f"hotpot_{ex['_id']}", "source": "hotpotqa", "hops": 2,
                       "type": ex.get("type"), "question": ex["question"].strip(),
                       "answers": [ex["answer"].strip()]},
            "passages": passages,
        })
    return items


def load_musique(path: Path) -> list[dict]:
    items = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            ex = json.loads(line)
            if not ex.get("answerable", True):
                continue
            paras = ex["paragraphs"]
            passages = [(p["title"].strip(), p["paragraph_text"].strip(), bool(p["is_supporting"]))
                        for p in paras]
            # Cách tách câu chuẩn: "#1", "#2" là đáp án của câu con thứ 1, 2 (dùng cho Project 5)
            decomposition = [{"question": d["question"], "answer": d["answer"],
                              "_support_idx": d.get("paragraph_support_idx")}
                             for d in ex.get("question_decomposition", [])]
            answers = [ex["answer"].strip()] + [a.strip() for a in ex.get("answer_aliases", [])]
            items.append({
                "record": {"id": f"musique_{ex['id']}", "source": "musique",
                           "hops": int(ex["id"][0]),        # id dạng "2hop__...", "3hop1__..."
                           "question": ex["question"].strip(),
                           "answers": list(dict.fromkeys(answers)),
                           "decomposition": decomposition},
                "passages": passages,
                "idx_to_pos": {p["idx"]: i for i, p in enumerate(paras)},
            })
    return items


# ---------------------------------------------------------------------------
# Dựng corpus chung
# ---------------------------------------------------------------------------
class Corpus:
    """Lưu đoạn văn, tự bỏ trùng (cùng tiêu đề + cùng nội dung = một đoạn)."""

    def __init__(self):
        self.passages: list[dict] = []
        self._key_to_id: dict[tuple, str] = {}

    def add(self, title: str, text: str) -> str:
        key = (title.lower(), " ".join(text.split()).lower())
        if key not in self._key_to_id:
            pid = f"p_{len(self.passages):06d}"
            self._key_to_id[key] = pid
            self.passages.append({"id": pid, "title": title, "text": text})
        return self._key_to_id[key]

    def __len__(self):
        return len(self.passages)


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> None:
    rng = random.Random(SEED)
    paths = {
        "squad": RAW_DIR / "squad_dev_v2.0.json",
        "hotpotqa": RAW_DIR / "hotpot_dev_distractor_v1.json",
        "musique": RAW_DIR / "musique_ans_v1.0_dev.jsonl",
    }
    for name, p in paths.items():
        if not p.exists():
            sys.exit(f"Thiếu file {p}. Chạy scripts/download_data.py hoặc tải tay theo README.")

    print("Đang đọc dữ liệu gốc...")
    pools = {
        "squad": load_squad(paths["squad"], rng),
        "hotpotqa": load_hotpot(paths["hotpotqa"]),
        "musique": load_musique(paths["musique"]),
    }
    for name, items in pools.items():
        print(f"  {name:9s}: {len(items):5d} câu dùng được")

    # 1) Chọn ngẫu nhiên N câu mỗi dataset (seed cố định -> ai chạy cũng ra giống nhau)
    selected, leftover = [], []
    for name, items in pools.items():
        rng.shuffle(items)
        selected += items[:N_PER_DATASET]
        leftover += items[N_PER_DATASET:]

    # 2) Đưa toàn bộ đoạn văn của các câu được chọn vào corpus, ghi lại id đoạn đúng
    corpus = Corpus()
    questions = []
    for item in selected:
        ids = [corpus.add(t, txt) for t, txt, _ in item["passages"]]
        rec = dict(item["record"])
        rec["gold_passage_ids"] = list(dict.fromkeys(
            pid for pid, (_, _, gold) in zip(ids, item["passages"]) if gold))
        if rec["source"] == "musique":
            for d in rec["decomposition"]:
                pos = item["idx_to_pos"].get(d.pop("_support_idx"))
                d["support_passage_id"] = ids[pos] if pos is not None else None
        questions.append(rec)

    # 3) Thêm đoạn của các câu KHÔNG được chọn làm nhiễu, đến khi đủ kích thước mong muốn
    rng.shuffle(leftover)
    for item in leftover:
        if len(corpus) >= TARGET_CORPUS_SIZE:
            break
        for t, txt, _ in item["passages"]:
            if len(corpus) >= TARGET_CORPUS_SIZE:
                break
            corpus.add(t, txt)

    # 4) Kiểm tra và ghi file
    all_ids = {p["id"] for p in corpus.passages}
    bad = [q["id"] for q in questions if not q["gold_passage_ids"]
           or not set(q["gold_passage_ids"]) <= all_ids]
    if bad:
        sys.exit(f"Lỗi: {len(bad)} câu không có đoạn đúng hợp lệ, ví dụ {bad[:3]}")

    write_jsonl(QUESTIONS_FILE, questions)
    write_jsonl(CORPUS_FILE, corpus.passages)

    # 5) In thống kê để kiểm tra nhanh
    print(f"\nĐã ghi {len(questions)} câu hỏi -> {QUESTIONS_FILE}")
    print(f"Đã ghi {len(corpus)} đoạn văn  -> {CORPUS_FILE}")
    print("Số câu theo nguồn:", dict(Counter(q["source"] for q in questions)))
    print("Số câu theo số bước:", dict(sorted(Counter(q["hops"] for q in questions).items())))
    print("Số đoạn đúng TB mỗi câu:",
          round(sum(len(q["gold_passage_ids"]) for q in questions) / len(questions), 2))
    lens = [len(p["text"].split()) for p in corpus.passages]
    print("Độ dài đoạn văn (số từ): TB", round(sum(lens) / len(lens)), "| dài nhất", max(lens))


if __name__ == "__main__":
    main()