# MedRAG AI — System Architecture

MedRAG AI is a modular, evidence-grounded Retrieval-Augmented Generation (RAG) system designed for transparency, safety-first refusal behavior, and low-cost deployability.

## High-Level Data Flow

```mermaid
flowchart TD
    U[User Query / PDF Upload] --> SG[Clinical Safety & Prompt Guard<br/>src/safety.py]
    SG -->|Emergency Red Flag| ESC[Immediate Care Escalation<br/>e.g. Call 112 in India]
    SG -->|Injection / Dosage / Diagnosis| REF[Graceful Safety Refusal]
    SG -->|Allowed Query| RET[Hybrid Retriever<br/>src/retriever.py]

    DOCS[PDFs + data/*.txt] --> ING[Page-Aware Chunker + SHA-256 Dedup<br/>src/document_loader.py]
    ING --> BM25[Okapi BM25 Index]
    ING --> VEC[Vector Index<br/>FAISS+MiniLM or TF-IDF Cosine]
    BM25 --> RRF[Reciprocal Rank Fusion k=60]
    VEC --> RRF
    RRF --> RET

    RET --> SAN[Untrusted-Document Sanitizer<br/>Non-mutating copy]
    SAN --> GUARD[Strict Relevance & Entity Guard]
    GUARD -->|Insufficient Evidence| EMPTY[Grounded Empty Refusal]
    GUARD -->|Sufficient Evidence| GEN[Groq Llama 3.1 LLM<br/>or Grounded Extractive Fallback]
    GEN --> OUT[Answer + Inline Citations +<br/>Heuristic Score + Separated Latency]
```

## Module Responsibilities

| Module | Responsibility |
|---|---|
| `src/document_loader.py` | Page-aware PDF parsing (`pypdf`), text normalization, SHA-256 deduplication, boundary-aware overlapping chunking. |
| `src/retriever.py` | Pure-Python Okapi BM25, optional `FAISS + sentence-transformers/all-MiniLM-L6-v2` dense search with pure-Python TF-IDF cosine fallback, and Reciprocal Rank Fusion (`k = 60`). |
| `src/safety.py` | Pre-retrieval emergency escalation (cardiac, stroke, anaphylaxis), prompt-injection detection & untrusted-chunk sanitization, and refusals for dosages, interactions, pediatric/pregnancy meds, diagnosis, and fabricated citations. |
| `src/rag_pipeline.py` | End-to-end orchestration, heuristic relevance score calculation (`compute_relevance_score`), strict grounding guards, Groq LLM integration, extractive fallback, and separated `retrieval_latency_ms` / `generation_latency_ms`. |
| `server.py` + `web/` | Custom Starlette/Uvicorn web application providing Clinical Chat, Search Lab, Knowledge Library, Architecture view, and Settings modal. |
| `app.py` | Preserved optional Streamlit entrypoint for Streamlit Community Cloud compatibility. |
| `evaluation/` | Decoupled 55-question retrieval benchmark, chart generator, and 14-scenario safety audit runner. |

## Design Trade-Offs

- **Zero-crash low-cost runtime:** Optional heavyweight ML dependencies (`torch`, `sentence-transformers`, `faiss-cpu`) degrade automatically to pure-Python BM25 + TF-IDF cosine so demos stay responsive on free-tier hosting.
- **Immutability on sanitization:** Retrieved chunks are shallow-copied before stripping prompt-injection lines so the shared index is never mutated.
- **Transparency over false confidence:** Per-signal scores (`BM25`, `Vector`) and separated latencies are exposed directly in the API and UI.
