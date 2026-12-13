"""Chia đoạn văn thành các "chunk" nhỏ hơn để truy xuất.

Để đơn giản, kích thước chunk tính bằng SỐ TỪ (tách theo khoảng trắng), xấp xỉ số token.
"""


def chunk_text(text: str, size: int, overlap: int) -> list[str]:
    """Cắt văn bản thành các khúc dài `size` từ, khúc sau chồng lên khúc trước `overlap` từ."""
    words = text.split()
    if len(words) <= size:
        return [text]
    step = size - overlap
    chunks = []
    for start in range(0, len(words), step):
        piece = words[start:start + size]
        chunks.append(" ".join(piece))
        if start + size >= len(words):
            break
    return chunks


def build_chunks(corpus: dict, size: int | None, overlap: int | None = None) -> list[dict]:
    """Chia toàn bộ corpus. size=None nghĩa là giữ nguyên mỗi đoạn là một chunk.

    Mỗi chunk nhớ đoạn gốc (passage_id) để vẫn chấm được Recall@k theo gold_passage_ids.
    """
    if size is not None and overlap is None:
        overlap = size // 4          # mặc định chồng lấn 25%
    chunks = []
    for pid, p in corpus.items():
        pieces = [p["text"]] if size is None else chunk_text(p["text"], size, overlap)
        for i, piece in enumerate(pieces):
            chunks.append({"chunk_id": f"{pid}#{i}", "passage_id": pid,
                           "title": p["title"], "text": piece})
    return chunks