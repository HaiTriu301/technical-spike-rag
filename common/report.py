"""Lưu kết quả thí nghiệm và in bảng tổng hợp. Mọi project dùng chung.

Mỗi lần chạy (một "run") tạo 2 file trong results/:
  - <tên>.jsonl         : từng câu một (dự đoán, điểm, chi phí...) để phân tích lỗi
  - <tên>.summary.json  : cấu hình + điểm trung bình theo từng nguồn, để làm bảng
"""
import json
from collections import defaultdict
from pathlib import Path

from config import RESULTS_DIR


def summarize(rows: list[dict], metrics: list[str], by: str = "source") -> dict:
    """Trung bình từng thước đo, theo nhóm (mặc định theo nguồn) và cho toàn bộ ("all")."""
    groups = defaultdict(list)
    for r in rows:
        groups[r.get(by, "?")].append(r)
        groups["all"].append(r)
    out = {}
    for g, rs in groups.items():
        out[g] = {"n": len(rs)}
        for m in metrics:
            vals = [r[m] for r in rs if r.get(m) is not None]
            out[g][m] = round(sum(vals) / len(vals), 4) if vals else None
    return out


def save_run(name: str, config: dict, rows: list[dict], summary: dict) -> Path:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(RESULTS_DIR / f"{name}.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    path = RESULTS_DIR / f"{name}.summary.json"
    path.write_text(json.dumps({"name": name, "config": config, "summary": summary},
                               ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def load_run(name: str) -> list[dict]:
    with open(RESULTS_DIR / f"{name}.jsonl", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_summary(name: str) -> dict:
    return json.loads((RESULTS_DIR / f"{name}.summary.json").read_text(encoding="utf-8"))


def print_table(summary: dict, metrics: list[str], title: str = "") -> None:
    """In bảng: mỗi dòng một nhóm (squad, hotpotqa, musique, all), mỗi cột một thước đo."""
    if title:
        print(f"\n{title}")
    order = [g for g in ["squad", "hotpotqa", "musique"] if g in summary]
    order += [g for g in summary if g not in order and g != "all"] + ["all"]
    header = f"{'nhóm':10s} {'n':>4s} " + " ".join(f"{m:>12s}" for m in metrics)
    print(header)
    print("-" * len(header))
    for g in order:
        s = summary[g]
        cells = " ".join(f"{s[m]:>12.3f}" if isinstance(s.get(m), (int, float)) else f"{'-':>12s}"
                         for m in metrics)
        print(f"{g:10s} {s['n']:>4d} {cells}")


def markdown_table(runs: list[tuple[str, dict]], metrics: list[str], group: str = "all") -> str:
    """Bảng markdown so sánh nhiều run trên một nhóm. runs = [(nhãn, summary), ...]"""
    lines = ["| Cấu hình | " + " | ".join(metrics) + " |",
             "| --- | " + " | ".join("---" for _ in metrics) + " |"]
    for label, summary in runs:
        s = summary.get(group, {})
        cells = [f"{s[m]:.3f}" if isinstance(s.get(m), (int, float)) else "-" for m in metrics]
        lines.append(f"| {label} | " + " | ".join(cells) + " |")
    return "\n".join(lines)