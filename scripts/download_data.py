"""Bước 1: tải 3 file dataset gốc vào data/raw/.

Chạy:  python scripts/download_data.py
Nếu mạng chặn hoặc lỗi, tải tay theo link trong README rồi đặt vào data/raw/ với đúng tên file.

Riêng HotpotQA: link gốc của nhóm tác giả đã ngừng hoạt động, nên ta tải bản chính thức
trên Hugging Face (định dạng Parquet) rồi tự chuyển về định dạng JSON gốc.
"""
import json
import sys
from pathlib import Path

import pyarrow.parquet as pq
import requests
from tqdm import tqdm

sys.path.append(str(Path(__file__).resolve().parent.parent))
from config import RAW_DIR  # noqa: E402

FILES = {
    "squad_dev_v2.0.json":
        "https://rajpurkar.github.io/SQuAD-explorer/dataset/dev-v2.0.json",
    "hotpot_dev_distractor.parquet":
        "https://huggingface.co/datasets/hotpotqa/hotpot_qa/resolve/main/distractor/validation-00000-of-00001.parquet",
    "musique_ans_v1.0_dev.jsonl":
        "https://huggingface.co/datasets/dgslibisey/MuSiQue/resolve/main/musique_ans_v1.0_dev.jsonl",
}

HOTPOT_PARQUET = "hotpot_dev_distractor.parquet"
HOTPOT_JSON = "hotpot_dev_distractor_v1.json"


def download(url: str, dest: Path) -> None:
    if dest.exists() and dest.stat().st_size > 0:
        print(f"[bỏ qua] {dest.name} đã có")
        return
    print(f"[tải] {dest.name}")
    with requests.get(url, stream=True, timeout=60) as r:
        r.raise_for_status()
        total = int(r.headers.get("content-length", 0))
        tmp = dest.with_suffix(dest.suffix + ".part")
        with open(tmp, "wb") as f, tqdm(total=total, unit="B", unit_scale=True) as bar:
            for chunk in r.iter_content(chunk_size=1 << 20):
                f.write(chunk)
                bar.update(len(chunk))
        tmp.rename(dest)   # chỉ đổi tên khi tải xong, tránh file dở dang


def convert_hotpot(parquet_path: Path, json_path: Path) -> None:
    """Chuyển HotpotQA từ Parquet (Hugging Face) về đúng định dạng JSON gốc của nhóm tác giả.

    Hugging Face lưu:  context = {"title": [...], "sentences": [[...], ...]}
    Bản gốc lưu:       context = [[title, [câu, câu, ...]], ...]
    (supporting_facts cũng tương tự)
    """
    if json_path.exists() and json_path.stat().st_size > 0:
        print(f"[bỏ qua] {json_path.name} đã có")
        return
    print(f"[chuyển đổi] {parquet_path.name} -> {json_path.name}")
    rows = pq.read_table(parquet_path).to_pylist()
    out = []
    for r in rows:
        ctx, sf = r["context"], r["supporting_facts"]
        out.append({
            "_id": r["id"],
            "question": r["question"],
            "answer": r["answer"],
            "type": r["type"],
            "level": r["level"],
            "supporting_facts": [[t, s] for t, s in zip(sf["title"], sf["sent_id"])],
            "context": [[t, sents] for t, sents in zip(ctx["title"], ctx["sentences"])],
        })
    json_path.write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    print(f"   {len(out)} câu HotpotQA")


def main() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    failed = []
    for name, url in FILES.items():
        try:
            download(url, RAW_DIR / name)
        except Exception as e:  # tải lỗi một file thì vẫn thử các file còn lại
            print(f"[LỖI] {name}: {e}")
            failed.append(name)

    if (RAW_DIR / HOTPOT_PARQUET).exists():
        convert_hotpot(RAW_DIR / HOTPOT_PARQUET, RAW_DIR / HOTPOT_JSON)

    if failed:
        print("\nCác file chưa tải được, hãy tải tay theo README:", ", ".join(failed))
    else:
        print("\nĐã đủ dữ liệu trong", RAW_DIR)


if __name__ == "__main__":
    main()