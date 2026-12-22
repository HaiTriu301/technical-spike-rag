# Kết quả Project 1

## E1.1 Kích thước chunk (bge-m3, k=5, tập dev)

Toàn bộ:

| Cấu hình | em | f1 | recall | tokens | latency_s |
| --- | --- | --- | --- | --- | --- |
| chunk 48 | 0.380 | 0.456 | 0.777 | 441.393 | 2.813 |
| chunk 96 | 0.427 | 0.520 | 0.792 | 673.853 | 3.620 |
| chunk full | 0.420 | 0.500 | 0.792 | 887.393 | 4.686 |

F1 theo nguồn:

| Cấu hình | squad | hotpotqa | musique |
| --- | --- | --- | --- |
| chunk 48 | 0.803 | 0.361 | 0.203 |
| chunk 96 | 0.864 | 0.522 | 0.174 |
| chunk full | 0.807 | 0.494 | 0.199 |

## E1.2 Top-k (tập dev)

Toàn bộ:

| Cấu hình | em | f1 | recall | tokens | latency_s |
| --- | --- | --- | --- | --- | --- |
| k = 1 | 0.267 | 0.313 | 0.518 | 194.853 | 2.444 |
| k = 3 | 0.373 | 0.451 | 0.724 | 435.140 | 2.324 |
| k = 5 | 0.420 | 0.510 | 0.792 | 673.713 | 2.358 |
| k = 10 | 0.420 | 0.501 | 0.844 | 1282.260 | 2.795 |

F1 theo nguồn:

| Cấu hình | squad | hotpotqa | musique |
| --- | --- | --- | --- |
| k = 1 | 0.680 | 0.201 | 0.057 |
| k = 3 | 0.820 | 0.403 | 0.129 |
| k = 5 | 0.857 | 0.495 | 0.177 |
| k = 10 | 0.873 | 0.462 | 0.168 |

## E1.3 Mô hình embedding (tập dev)

Toàn bộ:

| Cấu hình | em | f1 | recall | tokens | latency_s |
| --- | --- | --- | --- | --- | --- |
| bge-m3 | 0.433 | 0.520 | 0.792 | 673.800 | 1.217 |
| e5-base | 0.427 | 0.510 | 0.818 | 661.620 | 2.347 |

F1 theo nguồn:

| Cấu hình | squad | hotpotqa | musique |
| --- | --- | --- | --- |
| bge-m3 | 0.864 | 0.522 | 0.174 |
| e5-base | 0.894 | 0.478 | 0.159 |

## E1.4 Ba mốc so sánh (600 câu)

Toàn bộ:

| Cấu hình | em | f1 | recall | tokens | latency_s |
| --- | --- | --- | --- | --- | --- |
| LLM-only | 0.112 | 0.214 | - | 61.505 | 0.421 |
| Naive RAG tốt nhất | 0.407 | 0.510 | 0.783 | 669.640 | 1.071 |
| Oracle | 0.567 | 0.673 | 1.000 | 345.398 | 0.530 |

F1 theo nguồn:

| Cấu hình | squad | hotpotqa | musique |
| --- | --- | --- | --- |
| LLM-only | 0.265 | 0.266 | 0.112 |
| Naive RAG tốt nhất | 0.820 | 0.484 | 0.225 |
| Oracle | 0.868 | 0.656 | 0.495 |
