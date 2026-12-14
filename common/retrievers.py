"""Tạo retriever từ một chuỗi mô tả ("spec"), để chọn retriever bằng tham số dòng lệnh.

Cú pháp spec:
  bm25                              BM25 trên nguyên đoạn
  dense:<tên chỉ mục>               ví dụ dense:bge-m3_cfull, dense:bge-m3_c96
  hybrid:<tên chỉ mục dense>        BM25 + dense, gộp bằng RRF
  rerank:<số ứng viên>:<spec khác>  ví dụ rerank:20:hybrid:bge-m3_cfull
"""
from common.bm25 import BM25Index
from common.dense import DenseIndex
from common.hybrid import HybridRetriever

_CACHE = {}


def get_retriever(spec: str):
    if spec in _CACHE:
        return _CACHE[spec]
    kind, _, rest = spec.partition(":")
    if kind == "bm25":
        r = BM25Index().load()
    elif kind == "dense":
        r = DenseIndex.from_name(rest).load()
    elif kind == "hybrid":
        r = HybridRetriever([get_retriever("bm25"), get_retriever(f"dense:{rest}")])
    elif kind == "rerank":
        from common.rerank import RerankRetriever
        depth, _, inner = rest.partition(":")
        r = RerankRetriever(get_retriever(inner), depth=int(depth))
    else:
        raise ValueError(f"Spec retriever không hợp lệ: {spec}")
    _CACHE[spec] = r
    return r
