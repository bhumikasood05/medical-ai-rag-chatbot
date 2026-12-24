# MedRAG AI — Retrieval Benchmark Report

- **Corpus:** 14 documents (20 chunks)
- **Dataset:** 65 queries (55 answerable, 10 absent/out-of-corpus)
- **Dense Backend:** `TF-IDF Cosine Vector`
- **Fusion:** Reciprocal Rank Fusion (`k = 60`)

> All numbers below are **genuinely measured** by running `python -m evaluation.retrieval_benchmark`.

## Overall Comparison Table

| Metric | BM25 Keyword | Vector Semantic | Hybrid RRF |
|---|---:|---:|---:|
| Recall@1 | 62.6% | 64.8% | 63.9% |
| Recall@3 | 86.4% | 85.5% | 85.5% |
| Recall@5 | 88.0% | 88.5% | 88.0% |
| Precision@3 | 43.3% | 42.7% | 42.7% |
| MRR | 0.849 | 0.861 | 0.852 |
| Absent Zero-Hit Rate | 70.0% | 70.0% | 70.0% |
| Retrieval Latency p50 (ms) | 0.045 | 0.048 | 0.056 |
| Retrieval Latency p95 (ms) | 0.084 | 0.082 | 0.137 |
| End-to-End Latency p50 (ms) | 0.570 | 0.590 | 0.580 |
| End-to-End Latency p95 (ms) | 0.933 | 0.759 | 0.884 |

## Visual Comparison

![Retrieval Benchmark Comparison](benchmark_comparison.png)

## Category-Level MRR Breakdown

| Category | BM25 MRR | Vector MRR | Hybrid RRF MRR |
|---|---:|---:|---:|
| `ambiguous` | 0.800 | 0.700 | 0.700 |
| `layman_symptom` | 0.714 | 0.714 | 0.714 |
| `multi_condition` | 0.903 | 0.958 | 0.917 |
| `paraphrased` | 0.910 | 0.931 | 0.931 |

## Honest Observations

- Queries where **BM25 outperformed Hybrid RRF**: `1` (A02)
- Queries where **Vector outperformed Hybrid RRF**: `1` (M09)
- Paraphrased and layman-symptom queries expose lexical-vocabulary limits when dense neural embeddings (`all-MiniLM-L6-v2`) are not installed and the pure-Python TF-IDF fallback is active.
- Absent-query zero-hit rates measure raw retriever behavior *before* the clinical safety & relevance-threshold refusal layer in `src/rag_pipeline.py`.
