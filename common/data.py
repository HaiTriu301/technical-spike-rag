"""Đọc questions.jsonl và corpus.jsonl. Mọi project đều dùng các hàm này."""
import json
from pathlib import Path

from config import CORPUS_FILE, DEV_PER_SOURCE, QUESTIONS_FILE


def read_jsonl(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_questions(source: str | None = None, limit: int | None = None) -> list[dict]:
    """Đọc câu hỏi. source = "squad" | "hotpotqa" | "musique" để lọc theo nguồn."""
    qs = read_jsonl(QUESTIONS_FILE)
    if source:
        qs = [q for q in qs if q["source"] == source]
    return qs[:limit] if limit else qs


def load_subset(name: str) -> list[dict]:
    """name = "dev": 150 câu (50 đầu tiên của mỗi nguồn), dùng để thử nhanh.
    name = "all": cả 600 câu."""
    qs = load_questions()
    if name == "all":
        return qs
    if name == "dev":
        out, count = [], {}
        for q in qs:
            if count.get(q["source"], 0) < DEV_PER_SOURCE:
                out.append(q)
                count[q["source"]] = count.get(q["source"], 0) + 1
        return out
    raise ValueError(f"Tập con không hợp lệ: {name} (chỉ có 'dev' hoặc 'all')")


def load_corpus() -> dict[str, dict]:
    """Trả về dict: id đoạn -> {"id", "title", "text"} để tra cứu nhanh theo id."""
    return {p["id"]: p for p in read_jsonl(CORPUS_FILE)}