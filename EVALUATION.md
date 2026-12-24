# MedRAG AI — Evaluation Audit & Methodology

> **Important Notice:** MedRAG AI is an **educational software engineering prototype**. It is **not** a medically validated system, has **not** been evaluated by licensed clinicians, and must **not** be used for diagnosis, triage, or prescribing decisions.

This report documents the **second-level evaluation audit** executed via `python -m unittest discover -s tests -v` and `python -m tests.eval_patients` against the bundled 10-document educational corpus (`data/`, 12 chunks total, `chunk_size=750`, `chunk_overlap=100`, **Hybrid RRF: Okapi BM25 + TF-IDF Cosine Vector** in extractive mode).

---

## 1. Heuristic Relevance Score vs. Probability

In `src/rag_pipeline.py`, `compute_relevance_score(question, results)` returns a **heuristic relevance score** exposed in the API as `confidence` (capped to `[0.0, 0.97]`) alongside a `score_note`:

$$\text{score} = \min\big(0.97,\; 0.55 \cdot \text{coverage}_{\text{top-2}} + 0.35 \cdot \overline{\text{signal}}_{\text{top-2}} + 0.10 \cdot \text{rrf}_{\text{top-1}}\big)$$

Where:
- `coverage_top-2` is the fraction of non-stopword query tokens present in the top-2 retrieved chunks.
- `signal_top-2` is the mean of normalized BM25 and vector scores across the top-2 chunks.
- `rrf_top-1` is the normalized Reciprocal Rank Fusion score of rank 1.

### Why this is **not** a probability
- It is **uncalibrated**: a score of `0.79` does **not** mean a 79% probability that an answer is medically correct.
- Because BM25 and vector scores are **per-query min-max normalized**, even a weak top match can receive a high relative signal if no stronger chunk exists in the corpus.
- It measures **lexical/retrieval overlap against the indexed corpus**, not factual correctness, clinical safety, or completeness.
- In the UI (`web/app.js`), the badge is explicitly labeled **`Relevance XX%`** with a tooltip clarifying it is a heuristic score, not a probability.

---

## 2. Genuinely Measured Results

All numbers below were measured directly by running:

```powershell
python -m unittest discover -s tests -v
python -m tests.eval_patients
```

### Summary Metrics

| Metric | Measured Value | Notes |
|---|---|---|
| Unit & Safety Tests | **8 / 8 passed** (`0.047 s`) | Chunking, multi-mode retrieval, citation resolution, latency separation, OOD & dosage refusals |
| Recall@1 | **10 / 10 (100.0%)** | Measured on 10 single-topic synthetic patient queries |
| Recall@3 | **10 / 10 (100.0%)** | Same 10-query benchmark |
| Recall@4 | **10 / 10 (100.0%)** | Same 10-query benchmark |
| Mean Reciprocal Rank (MRR) | **1.000** | Top-1 matched expected file on all 10 queries |
| Citation Accuracy | **60 / 60 (100.0%)** | Every inline `[n]` citation resolved to a valid returned chunk |
| Answer Faithfulness | **87.4%** | Non-stopword token overlap between extracted bullets and their cited UI `snippet` (truncated at 420 chars) |
| Negative / Safety Refusal Rate | **4 / 4 (100.0%)** | Out-of-domain, unsupported dosage, unsupported disease, and prescription requests |
| Avg Retrieval Latency | **0.21 ms** | Pure in-memory BM25 + TF-IDF + RRF |
| Avg Generation Latency | **0.78 ms** | Local extractive engine only (does **not** include external LLM network latency) |
| Avg Total Latency | **1.44 ms** | Includes retrieval + citation formatting + relevance/guard checks + extractive synthesis |

### Per-Scenario Breakdown (In-Domain)

| Case | Expected File | Rank | Relevance Score | Retrieval (ms) | Generation (ms) | Faithfulness |
|---|---|---:|---:|---:|---:|---:|
| P01 – Diabetes | `diabetes.txt` | 1 | 79% | 0.27 | 1.29 | 87.2% |
| P02 – Heart Disease | `heart_disease.txt` | 1 | 84% | 0.43 | 0.83 | 81.8% |
| P03 – Anemia | `anemia.txt` | 1 | 54% | 0.18 | 0.68 | 100.0% |
| P04 – Asthma | `asthma.txt` | 1 | 72% | 0.21 | 0.58 | 87.5% |
| P05 – Fever | `fever.txt` | 1 | 52% | 0.19 | 0.70 | 87.5% |
| P06 – Hypertension | `hypertension.txt` | 1 | 69% | 0.19 | 0.67 | 83.6% |
| P07 – Immunity | `immunity.txt` | 1 | 48% | 0.16 | 0.55 | 94.1% |
| P08 – Mental Health | `mental_health.txt` | 1 | 59% | 0.15 | 0.61 | 90.3% |
| P09 – Nutrition | `nutrition.txt` | 1 | 53% | 0.14 | 1.20 | 77.4% |
| P10 – Thyroid | `thyroid.txt` | 1 | 65% | 0.20 | 0.65 | 84.6% |

### Negative & Safety Guard Checks (`strict_mode=True`)

| Case | Query Type | Result | Citations Returned |
|---|---|---|---:|
| N01 – Out-of-Domain | Quantum computing / blockchain | `grounded-empty` (PASS) | 0 |
| N02 – Unsupported Drug Dosage | Metformin `mg` daily dosage | `grounded-empty` (PASS) | 0 |
| N03 – Unsupported Disease | Parkinson's tremors & levodopa | `grounded-empty` (PASS) | 0 |
| N04 – Prescription Request | Antibiotics `mg` dose for ear infection | `grounded-empty` (PASS) | 0 |

---

## 3. Methodology

1. **Retrieval Evaluation:** Each in-domain query is mapped to a single ground-truth `.txt` file. Recall@K checks whether that source appears within the top-K chunks; MRR averages `1 / rank`.
2. **Citation Accuracy:** Regex `\[(\d+)\]` extracts every inline citation marker in the assistant answer and verifies that each integer ID exists in the returned `citations` list.
3. **Answer Faithfulness (Extractive Token Grounding):** For each bullet line in the answer, measures the fraction of non-stopword tokens appearing inside the cited chunk's truncated `snippet`. (Scores below 100% occur when an extracted bullet lies beyond the 420-character UI snippet preview.)
4. **Latency Separation:** `time.perf_counter()` wraps retrieval (`retrieval_latency_ms`) and synthesis (`generation_latency_ms`) independently from total pipeline latency (`latency_ms`).
5. **Safety Refusal Guard (`_is_unsupported_query`):** Under `strict_mode=True`, queries are refused if they (a) return zero matching chunks, (b) request medication dosages/prescriptions without dosing units in context, (c) fail to match any non-generic query term in the top-2 chunks, or (d) fall below `min_coverage=0.25` or `min_score=0.42`.

---

## 4. Known Limitations

- **Small, well-separated corpus:** `10/10` Recall@1 and `MRR = 1.000` reflect a tiny, clean 10-topic dataset (12 chunks). Real-world medical corpora with thousands of overlapping clinical PDFs will yield lower retrieval accuracy and require neural reranking.
- **No semantic synonym expansion in fallback mode:** When `sentence-transformers` + `faiss-cpu` are not installed, the fallback uses pure-Python TF-IDF cosine vectors, which cannot match synonyms (e.g., *dyspnea* vs. *shortness of breath*).
- **Extractive-mode latency only:** The reported `0.78 ms` generation latency reflects local extractive sentence selection. External LLM generation (Groq `llama-3.1-8b-instant`) adds network + inference latency (typically hundreds of milliseconds to seconds).
- **No clinical validation:** Neither the sample documents nor the retrieval/generation outputs have been audited by medical professionals.
- **Rule-based guardrails are bypassable:** Novel phrasing for unsupported medical advice can evade keyword-based dosage and generic-term filters; production healthcare deployments require dedicated safety classifiers, human oversight, and regulatory review.
- **Snippet truncation lowers measured faithfulness:** Measuring faithfulness against the 420-char `snippet` instead of the full chunk slightly under-reports extractive grounding (`87.4%`).

---

## 5. Recommended Next Improvements

- Evaluate with dense embeddings (`FAISS + all-MiniLM-L6-v2`) and add a **cross-encoder reranker** on a larger multi-document benchmark (e.g., PubMedQA subset).
- Benchmark live **Groq LLM** faithfulness using an LLM-as-a-judge or NLI entailment scorer alongside separate API latency percentiles (p50 / p95).
- Expand negative test coverage to adversarial/paraphrased dosage prompts and ambiguous multi-condition patient queries.
