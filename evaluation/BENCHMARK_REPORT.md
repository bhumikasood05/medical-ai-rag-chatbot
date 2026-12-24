# MedRAG AI — Retrieval Benchmark Report

- **Corpus:** 10 documents (12 chunks)
- **Dataset:** 55 queries (45 answerable, 10 absent/out-of-corpus)
- **Dense Backend:** `TF-IDF Cosine Vector`
- **Fusion:** Reciprocal Rank Fusion (`k = 60`)

> All numbers below are **genuinely measured** by running `python -m evaluation.retrieval_benchmark`.

## Overall Comparison Table

| Metric | BM25 Keyword | Vector Semantic | Hybrid RRF |
|---|---:|---:|---:|
| Recall@1 | 63.9% | 65.0% | 65.0% |
| Recall@3 | 86.1% | 86.1% | 86.1% |
| Recall@5 | 87.2% | 87.2% | 87.2% |
| Precision@3 | 46.7% | 46.7% | 46.7% |
| MRR | 0.856 | 0.867 | 0.867 |
| Absent Zero-Hit Rate | 70.0% | 70.0% | 70.0% |
| Latency p50 (ms) | 0.095 | 0.097 | 0.142 |
| Latency p95 (ms) | 0.159 | 0.235 | 0.188 |

## Visual Comparison

![Retrieval Benchmark Comparison](benchmark_comparison.png)

## Category-Level MRR Breakdown

| Category | BM25 MRR | Vector MRR | Hybrid RRF MRR |
|---|---:|---:|---:|
| `ambiguous` | 0.800 | 0.800 | 0.800 |
| `layman_symptom` | 0.650 | 0.650 | 0.650 |
| `multi_condition` | 0.900 | 0.950 | 0.950 |
| `paraphrased` | 0.950 | 0.950 | 0.950 |

## Honest Observations

- Queries where **BM25 outperformed Hybrid RRF**: `0` (none)
- Queries where **Vector outperformed Hybrid RRF**: `0` (none)
- Paraphrased and layman-symptom queries expose lexical-vocabulary limits when dense neural embeddings (`all-MiniLM-L6-v2`) are not installed and the pure-Python TF-IDF fallback is active.
- Absent-query zero-hit rates measure raw retriever behavior *before* the clinical safety & relevance-threshold refusal layer in `src/rag_pipeline.py`.
