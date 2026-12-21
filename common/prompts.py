"""Các prompt dùng chung. Giữ cố định trong mọi thí nghiệm để so sánh công bằng."""

SYSTEM_SHORT = ("You are a question answering assistant. "
                "Answer with a short phrase only (a few words), no explanation.")

PROMPT_NO_CONTEXT = "Question: {question}\nAnswer:"

PROMPT_WITH_CONTEXT = """Answer the question using only the documents below.
If the documents do not contain the answer, reply "unknown".

{documents}

Question: {question}
Answer:"""


def format_documents(passages: list[dict]) -> str:
    """passages: danh sách dict có title, text."""
    return "\n\n".join(f"[Document {i}] {p['title']}\n{p['text']}"
                       for i, p in enumerate(passages, start=1))