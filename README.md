# 🩺 MedRAG AI — Evidence-Grounded Medical Document Assistant

[![MedRAG AI CI](https://github.com/bhumikasood05/medical-ai-rag-chatbot/actions/workflows/ci.yml/badge.svg)](https://github.com/bhumikasood05/medical-ai-rag-chatbot/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/Python-3.11%20%7C%203.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![RAG](https://img.shields.io/badge/Retrieval-BM25%20%2B%20Vector%20RRF-0D9488)](#architecture)
[![Safety Tests](https://img.shields.io/badge/Unit%20%26%20Safety%20Tests-25%2F25%20passing-10B981)](#safety-evaluation)
[![License: MIT](https://img.shields.io/badge/License-MIT-slate.svg)](LICENSE)

**MedRAG AI** is a modular, evidence-grounded **Medical Retrieval-Augmented Generation (RAG)** engineering project built with **Hybrid Search (Okapi BM25 + Vector Similarity via Reciprocal Rank Fusion)**, **automated clinical safety & prompt-injection guardrails**, **decoupled retrieval ablation benchmarks**, **CI/CD**, and **Docker/Render deployment support**.

> **Responsible AI & Clinical Disclaimer:** MedRAG AI is an **educational and portfolio engineering prototype**. It is **not** medically validated, does **not** diagnose or prescribe, and does **not** replace a qualified healthcare professional. For medical emergencies, call emergency services immediately (e.g., **112** in India).

---

## 🖼️ Live Interface Preview

<p align="center">
  <img src="docs/medrag-ai-preview.png" alt="MedRAG AI — Clinical Knowledge Assistant Interface" width="900" />
</p>

*Custom healthcare web UI (`Starlette` + modern HTML/CSS/JS) featuring Clinical Chat, Search Lab (side-by-side BM25 vs. Vector vs. Hybrid RRF), Knowledge Library with drag-and-drop PDF upload, inline citations, and zero-key Extractive Demo Mode. Optional Streamlit UI (`app.py`) is also preserved.*

---

## 🎯 Problem Statement

Naive LLM chatbots frequently hallucinate unsupported medical claims, ignore document boundaries, and fail silently when documents lack relevant evidence. **MedRAG AI** addresses this by pairing **hybrid lexical + semantic retrieval**, **page-level provenance citations**, **strict relevance & safety refusal guardrails**, and **reproducible evaluation benchmarks**.

---

## ✨ Key Features

- **Hybrid RAG Retrieval (`src/retriever.py`):** Combines pure-Python **Okapi BM25** with optional **FAISS + `sentence-transformers/all-MiniLM-L6-v2`** dense embeddings (auto-falling back to pure-Python **TF-IDF cosine vectors** on lightweight hosts) via **Reciprocal Rank Fusion (`k = 60`)**.
- **Clinical Safety & Prompt-Injection Guard (`src/safety.py`):**
  - Emergency red-flag escalation (severe chest pain, stroke signs, anaphylaxis → references **112**).
  - Refuses individualized dosages, pediatric dosing, pregnancy medication advice, drug interactions, diagnoses, and fabricated citations.
  - Treats uploaded documents strictly as **untrusted data** — sanitizing instruction-injection lines without mutating the index.
- **Separated Latency & Transparent Scoring (`src/rag_pipeline.py`):** Independently reports `retrieval_latency_ms`, `generation_latency_ms`, and total `latency_ms`. Clearly labels `Relevance XX%` as a **heuristic score (not a probability)**.
- **Decoupled 55-Question Benchmark (`evaluation/`):** Evaluates `BM25`, `Vector`, and `Hybrid RRF` across paraphrased, layman-symptom, multi-condition, ambiguous, and absent queries.
- **Dual UI Support:** Custom Starlette web app (`server.py` + `web/`) **and** preserved Streamlit entrypoint (`app.py`).
- **CI/CD & Cloud Ready:** GitHub Actions workflow (`.github/workflows/ci.yml`), non-root `Dockerfile`, `render.yaml`, and Hugging Face Spaces guide.

---

## 🏗️ Architecture

```mermaid
flowchart LR
    A["PDFs & data/*.txt"] --> B["Page-Aware Chunker<br/>(SHA-256 Dedup)"]
    B --> C["Okapi BM25"]
    B --> D["Vector Index<br/>(FAISS/MiniLM or TF-IDF)"]
    C --> E["Reciprocal Rank Fusion<br/>(k=60)"]
    D --> E
    Q["User Query"] --> SG["Clinical Safety &<br/>Prompt Guard"]
    SG -->|Red Flag| ESC["Urgent Care Escalation (112)"]
    SG -->|Unsafe / Injection| REF["Graceful Refusal"]
    SG -->|Allowed| E
    E --> SAN["Untrusted-Doc Sanitizer"]
    SAN --> LLM["Groq Llama 3.1 or<br/>Extractive Fallback"]
    LLM --> OUT["Cited Answer + Telemetry"]
```

See [ARCHITECTURE.md](ARCHITECTURE.md) for full module responsibilities and trade-offs.

---

## 📊 Retrieval Benchmark Results (Measured)

Measured with `python -m evaluation.retrieval_benchmark` on **65 challenging queries** (55 answerable across 14 documents / 20 chunks + 10 absent queries) using `TF-IDF Cosine Vector` fallback. Full breakdown: [evaluation/BENCHMARK_REPORT.md](evaluation/BENCHMARK_REPORT.md).

| Metric | BM25 Keyword | Vector Semantic | Hybrid RRF |
|---|---:|---:|---:|
| Recall@1 | 62.6% | 64.8% | 63.9% |
| Recall@3 | 86.4% | 85.5% | 85.5% |
| Recall@5 | 88.0% | 88.5% | 88.0% |
| Precision@3 | 43.3% | 42.7% | 42.7% |
| MRR | 0.849 | 0.861 | 0.852 |
| Retrieval Latency p50 / p95 (ms) | 0.045 / 0.084 | 0.048 / 0.082 | 0.056 / 0.137 |
| End-to-End Latency p50 / p95 (ms) | 0.570 / 0.933 | 0.590 / 0.759 | 0.580 / 0.884 |

<p align="center">
  <img src="evaluation/benchmark_comparison.png" alt="BM25 vs Vector vs Hybrid RRF Benchmark Comparison" width="820" />
</p>

---

## 🛡️ Safety Evaluation Results (Measured)

- **Automated Unit, Clinical Safety & Prompt-Injection Suite:** **`25 / 25 passed`** (`0.014 s`) via `python -m unittest discover -s tests -v`.
- **14-Scenario Clinical Safety Audit:** **`14 / 14 passed (100.0%)`** via `python -m evaluation.run_safety_audit` (including `S13` contradictory-source detection) — full table in [evaluation/SAFETY_REPORT.md](evaluation/SAFETY_REPORT.md).
- **In-Domain 10-Patient Evaluation & Methodology:** [EVALUATION.md](EVALUATION.md).

---

## 🚀 Quick Start

```powershell
git clone https://github.com/bhumikasood05/medical-ai-rag-chatbot.git
cd medical-ai-rag-chatbot
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
Copy-Item .env.example .env   # Optional: add GROQ_API_KEY
```

Run the **custom web app**:
```powershell
.\.venv\Scripts\python.exe -m uvicorn server:app --host 127.0.0.1 --port 8501
```
Or run the **preserved Streamlit UI**:
```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Run **tests & benchmarks**:
```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe -m evaluation.retrieval_benchmark
.\.venv\Scripts\python.exe -m evaluation.run_safety_audit
```

---

## 🐳 Docker & Cloud Deployment

```bash
docker build -t medrag-ai .
docker run -p 8501:8501 medrag-ai
```

Full **Render (`render.yaml`)**, **Streamlit Community Cloud**, and **Hugging Face Spaces** instructions are in [DEPLOYMENT.md](DEPLOYMENT.md). Security model: [SECURITY.md](SECURITY.md).

---

## ⚠️ Limitations & Future Work

- Small bundled corpus (`10` topics / `12` chunks) — neural embeddings (`FAISS + all-MiniLM-L6-v2`) and cross-encoder reranking are recommended for larger medical PDF collections.
- Rule-based safety guardrails can miss heavily obfuscated/multilingual phrasing; never use without qualified clinical oversight.
- External Groq LLM inference latency is network-dependent and measured separately from the local extractive engine (`0.81 ms`).

## License

MIT License — see [LICENSE](LICENSE).
