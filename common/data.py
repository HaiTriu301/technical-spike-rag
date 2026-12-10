"""Đọc questions.jsonl và corpus.jsonl. Mọi project đều dùng hai hàm này."""
import json
from pathlib import Path

from config import CORPUS_FILE, QUESTIONS_FILE


def read_jsonl(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_questions(source: str | None = None, limit: int | None = None) -> list[dict]:
    """Đọc câu hỏi. source = "squad" | "hotpotqa" | "musique" để lọc theo nguồn."""
    qs = read_jsonl(QUESTIONS_FILE)
    if source:
        qs = [q for q in qs if q["source"] == source]
    return qs[:limit] if limit else qs


def load_corpus() -> dict[str, dict]:
    """Trả về dict: id đoạn -> {"id", "title", "text"} để tra cứu nhanh theo id."""
    return {p["id"]: p for p in read_jsonl(CORPUS_FILE)}