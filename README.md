# 🩺 MedRAG Studio — Hybrid RAG Medical AI Assistant

[![Python](https://img.shields.io/badge/Python-3.11+-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/UI-Streamlit-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![RAG](https://img.shields.io/badge/Architecture-Hybrid%20RAG%20(BM25%20%2B%20Vector%20RRF)-0D9488)](#architecture)
[![LLM](https://img.shields.io/badge/LLM-Groq%20Llama%203.1-F55036)](https://groq.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-slate.svg)](LICENSE)

**MedRAG Studio** is a modular, production-patterned **Medical Retrieval-Augmented Generation (RAG)** application featuring **Hybrid Search (Okapi BM25 + Semantic Vector fused with Reciprocal Rank Fusion)**, **page-level provenance citations**, a **side-by-side Retrieval Inspector**, and **strict hallucination guardrails**.

> **Educational Disclaimer:** For educational and portfolio demonstration purposes only. MedRAG Studio is **not** a medical diagnostic tool and does not replace professional healthcare advice.

---

## 🖼️ Live Interface Preview

<p align="center">
  <img src="docs/medrag-ai-preview.png" alt="MedRAG AI — Clinical Knowledge Assistant Interface" width="900" />
</p>

*Custom healthcare web UI (`Starlette` + modern HTML/CSS/JS) featuring Hybrid BM25 + Vector RRF search, Search Lab, Knowledge Library, inline provenance citations, and zero-key Extractive Demo Mode.*

---

## ✨ Key Highlights

- **Hybrid RAG Retrieval Engine (`src/retriever.py`)**: Combines **Okapi BM25** lexical search with **FAISS + `sentence-transformers/all-MiniLM-L6-v2`** dense embeddings (with an automatic pure-Python TF-IDF cosine fallback for lightweight demos) using **Reciprocal Rank Fusion (`k=60`)**.
- **Clinical SaaS Workspace (`app.py`, `src/styles.py`)**: Polished responsive UI with hero status banner, live KPI cards, starter clinical prompts, expandable **Evidence Citation Cards** showing per-signal BM25 vs Vector score bars, and Markdown conversation export.
- **Side-by-Side Retrieval Inspector**: Compare `BM25 Keyword`, `Semantic Vector`, and `Hybrid (RRF)` rankings live on any query to audit recall and fusion quality.
- **Multi-PDF + Curated Library Ingestion (`src/document_loader.py`)**: SHA-256 deduplicated multi-PDF upload with page-level metadata preservation alongside 10 preloaded educational medical reference topics under `data/`.
- **Strict Grounding & Graceful Fallback (`src/rag_pipeline.py`)**: Uses **Groq (`llama-3.1-8b-instant` / `llama-3.3-70b-versatile`)** with strict context-only prompting when a `GROQ_API_KEY` is provided, and seamlessly degrades to a **Grounded Extractive Synthesis Engine** when running offline or without an API key.
- **Automated Test Suite (`tests/test_rag_pipeline.py`)**: Unit tests verifying overlap-aware chunking, multi-mode retrieval ranking, zero-evidence hallucination guards, and citation generation.

---

## 🏗️ Architecture

```mermaid
flowchart LR
    A["PDFs & Curated Medical Docs"] --> B["Page-Aware Chunker<br/>(Overlap + SHA-256 Dedup)"]
    B --> C["Okapi BM25<br/>Lexical Index"]
    B --> D["Dense Vector Index<br/>(FAISS / MiniLM or TF-IDF)"]
    C --> E["Reciprocal Rank Fusion<br/>(RRF, k=60)"]
    D --> E
    E --> F["Top-K Evidence Chunks"]
    F --> G["Groq Llama 3.1 LLM<br/>or Extractive Fallback"]
    G --> H["Grounded Answer +<br/>Inline Citations & Telemetry"]
```

---

## 📁 Project Structure

```text
medical-ai-rag-chatbot/
├── server.py                # Starlette + Uvicorn API backend serving the custom web UI
├── web/
│   ├── index.html           # MedRAG AI custom healthcare interface
│   ├── styles.css           # Teal/cyan glassmorphic design system
│   └── app.js               # Interactive chat, citations, Search Lab, Library & Settings
├── src/
│   ├── __init__.py
│   ├── document_loader.py   # Multi-PDF / TXT ingestion & boundary-aware chunker
│   ├── retriever.py         # Hybrid Okapi BM25 + Vector (FAISS/TF-IDF) RRF engine
│   ├── rag_pipeline.py      # Groq LLM, extractive fallback, safety guard & separated latency
│   └── styles.py            # Styles for optional Streamlit app.py entrypoint
├── tests/
│   ├── test_rag_pipeline.py # 8 automated unit & safety refusal tests
│   └── eval_patients.py     # Reproducible Recall@K, MRR, faithfulness & latency benchmark
├── docs/
│   └── medrag-ai-preview.png # Live UI screenshot
├── data/                    # 10 curated educational medical reference files
├── experiments/             # Archived early learning prototypes & LlamaIndex scripts
├── EVALUATION.md            # Full methodology, formulas, measured results & limitations
├── app.py                   # Optional legacy Streamlit entrypoint
├── .env.example             # Safe API key template
├── requirements.txt
└── README.md
```

---

## 🚀 Run Locally (Custom Web App)

```bash
git clone https://github.com/bhumikasood05/medical-ai-rag-chatbot.git
cd medical-ai-rag-chatbot
python -m venv .venv
```

Install dependencies and launch **MedRAG AI**:

```powershell
# Windows PowerShell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
Copy-Item .env.example .env   # Optional: add GROQ_API_KEY for Llama 3.1 generation
.\.venv\Scripts\python.exe -m uvicorn server:app --host 127.0.0.1 --port 8501
```

Open **`http://127.0.0.1:8501`** in your browser.

Run automated unit tests & the 10-patient clinical evaluation benchmark:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe -m tests.eval_patients
```

*(A legacy Streamlit entrypoint `app.py` is also included for optional 1-click deployment on Streamlit Community Cloud.)*

---

## 📊 Evaluation Audit (Measured Results)

Second-level evaluation audit measured on the bundled 10-document educational corpus (12 chunks, **Hybrid RRF: Okapi BM25 + TF-IDF Cosine Vector**, local extractive engine — **not** clinically validated). Full methodology, formulas, and limitations are documented in [EVALUATION.md](EVALUATION.md).

| Metric | Measured Value |
|---|---|
| Unit & Safety Tests | **8 / 8 passed** (`0.047 s`) |
| Recall@1 / Recall@3 / Recall@4 | **10 / 10 (100.0%)** *(small 10-topic corpus)* |
| Mean Reciprocal Rank (MRR) | **1.000** |
| Citation Accuracy | **60 / 60 (100.0%)** |
| Answer Faithfulness (snippet token grounding) | **87.4%** |
| Negative / Safety Refusal Rate | **4 / 4 (100.0%)** *(OOD, dosage, unsupported disease, prescription)* |
| Avg Retrieval Latency | **0.21 ms** |
| Avg Generation Latency (extractive engine) | **0.78 ms** *(excludes external LLM network latency)* |
| Avg Total Latency | **1.44 ms** |

> **Score Interpretation:** The UI's `Relevance XX%` value (API field `confidence`) is a **heuristic lexical/retrieval overlap score** in `[0.0, 0.97]`, **not** a calibrated probability of medical correctness.

---

## ☁️ One-Click Deploy (Streamlit Community Cloud)

1. Push the updated repository to GitHub (`main` branch).
2. Visit [share.streamlit.io](https://share.streamlit.io/) and select **`bhumikasood05/medical-ai-rag-chatbot`**.
3. Set **Main file path** to `app.py`.
4. *(Optional)* Add `GROQ_API_KEY` under **Advanced settings → Secrets** to enable live Groq Llama 3.1 responses.
5. Deploy — add the generated live URL to your GitHub repo **About** section and your resume!

---

## 📄 Resume Bullet Points

- *Built **MedRAG Studio**, a modular Medical AI RAG assistant featuring **Hybrid Retrieval (Okapi BM25 + FAISS/MiniLM vector search fused via Reciprocal Rank Fusion)** with page-level provenance citations and strict hallucination guardrails.*
- *Engineered an interactive **Retrieval Inspector** and clinical SaaS frontend (Streamlit + custom CSS) displaying per-signal BM25 vs. semantic score breakdowns, latency telemetry, multi-PDF SHA-256 deduplication, and Markdown export.*
- *Designed graceful production fallbacks (Groq `llama-3.1-8b-instant` with grounded extractive synthesis mode) backed by automated unit tests covering chunking, ranking quality, and zero-evidence refusal.*

---

## License

MIT License — see [LICENSE](LICENSE).
