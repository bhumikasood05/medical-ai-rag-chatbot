"""MedRAG Studio — Clean, minimalist Medical AI RAG assistant."""

from __future__ import annotations

import os
from datetime import datetime
from pathlib import Path
from typing import Dict, List

import pandas as pd
import streamlit as st

from src.document_loader import (
    DocumentChunk,
    SourceDocument,
    ingest_pdf_bytes,
    list_sample_topics,
    load_sample_knowledge_base,
)
from src.rag_pipeline import RAGResponse, answer_question
from src.retriever import HybridRetriever
from src.styles import CUSTOM_CSS, render_quiet_meta, render_sources, render_topbar

ROOT_DIR = Path(__file__).resolve().parent
DATA_DIR = ROOT_DIR / "data"

STARTER_PROMPTS = [
    "Symptoms & types of diabetes",
    "Heart disease risk factors",
    "Managing anemia effectively",
    "Asthma triggers & prevention",
]

st.set_page_config(
    page_title="MedRAG Studio",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded",
)
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

try:
    from dotenv import load_dotenv  # type: ignore

    load_dotenv()
except ImportError:
    pass

if "messages" not in st.session_state:
    st.session_state.messages = []
if "pending_prompt" not in st.session_state:
    st.session_state.pending_prompt = None


def _export_markdown(messages: List[Dict]) -> str:
    lines = [
        "# MedRAG Studio Conversation",
        f"_Exported {datetime.now().strftime('%Y-%m-%d %H:%M')}_",
        "",
    ]
    for msg in messages:
        role = "You" if msg["role"] == "user" else "MedRAG"
        lines.extend([f"**{role}:**", msg["content"], ""])
    return "\n".join(lines)


# ---------------- MINIMAL SIDEBAR ----------------
with st.sidebar:
    st.markdown(
        """
        <div class="brand-row">
          <div class="brand-mark">M+</div>
          <div>
            <div class="brand-name">MedRAG Studio</div>
            <div class="brand-sub">Medical RAG Assistant</div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if st.button("+ New chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

    st.markdown('<div class="side-label">Sources</div>', unsafe_allow_html=True)
    uploaded_files = st.file_uploader(
        "Upload PDF",
        type=["pdf"],
        accept_multiple_files=True,
        label_visibility="collapsed",
        help="Upload one or more text-based medical PDFs.",
    )

    sample_topics = list_sample_topics(DATA_DIR)
    topic_labels = {fname: title for fname, title in sample_topics}
    use_samples = st.toggle("Use 10 built-in guides", value=True)
    selected_samples = [f for f, _ in sample_topics] if use_samples else []

    if use_samples and sample_topics:
        with st.expander("Filter topics", expanded=False):
            selected_samples = st.multiselect(
                "Active guides",
                options=[f for f, _ in sample_topics],
                default=[f for f, _ in sample_topics],
                format_func=lambda f: topic_labels.get(f, f),
                label_visibility="collapsed",
            )

    with st.expander("Settings", expanded=False):
        retrieval_choice = st.radio(
            "Retrieval method",
            options=["Hybrid RRF", "Semantic", "BM25"],
            index=0,
        )
        top_k = st.slider("Evidence chunks", 2, 8, 4)
        chunk_size = st.slider("Chunk size", 400, 1100, 750, step=50)
        chunk_overlap = st.slider("Chunk overlap", 40, 200, 100, step=20)
        strict_mode = st.toggle("Strict context only", value=True)
        user_api_key = st.text_input(
            "Groq API Key (optional)",
            value="",
            type="password",
            placeholder="gsk_...",
        )
        model_name = st.selectbox(
            "Model",
            options=["llama-3.1-8b-instant", "llama-3.3-70b-versatile"],
            index=0,
            disabled=not (user_api_key or os.getenv("GROQ_API_KEY", "")),
        )

    if st.session_state.messages:
        st.download_button(
            "Export chat (.md)",
            data=_export_markdown(st.session_state.messages),
            file_name="medrag_chat.md",
            mime="text/markdown",
            use_container_width=True,
        )

mode_map = {"Hybrid RRF": "hybrid", "Semantic": "semantic", "BM25": "bm25"}
retrieval_mode = mode_map[retrieval_choice]
active_groq_key = (user_api_key or os.getenv("GROQ_API_KEY", "")).strip()

# ---------------- INDEX DOCUMENTS ----------------
documents: List[SourceDocument] = []
chunks: List[DocumentChunk] = []

if use_samples and selected_samples:
    s_docs, s_chunks = load_sample_knowledge_base(
        DATA_DIR,
        selected_names=selected_samples,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    documents.extend(s_docs)
    chunks.extend(s_chunks)

if uploaded_files:
    for uf in uploaded_files:
        try:
            p_doc, p_chunks = ingest_pdf_bytes(
                uf.name,
                uf.getvalue(),
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
            )
            documents.append(p_doc)
            chunks.extend(p_chunks)
        except Exception as exc:
            st.error(f"Could not read {uf.name}: {exc}")

retriever = HybridRetriever(chunks, enable_dense_embeddings=True)
_, vocab_size, dense_backend = retriever.stats()

# ---------------- CLEAN TOP BAR ----------------
st.markdown(
    render_topbar(len(documents), retrieval_choice, bool(active_groq_key)),
    unsafe_allow_html=True,
)

tab_chat, tab_compare, tab_about = st.tabs(["Chat", "Compare Search", "How it works"])

# ---------------- TAB 1: CHAT ----------------
with tab_chat:
    if not st.session_state.messages:
        st.markdown(
            """
            <div class="empty-hero">
              <div class="empty-title">Ask your medical documents</div>
              <p class="empty-sub">
                Answers are retrieved strictly from your uploaded PDFs and built-in guides
                using hybrid BM25 + vector search, with inline source citations.
              </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        c1, c2 = st.columns(2)
        for i, q in enumerate(STARTER_PROMPTS):
            with (c1 if i % 2 == 0 else c2):
                if st.button(q, key=f"q_{i}", use_container_width=True):
                    st.session_state.pending_prompt = q
                    st.rerun()

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg["role"] == "assistant" and msg.get("meta"):
                m = msg["meta"]
                st.markdown(
                    render_quiet_meta(m["confidence"], m["latency_ms"], m["model_name"]),
                    unsafe_allow_html=True,
                )
            if msg.get("citations"):
                with st.expander(f"Sources ({len(msg['citations'])})", expanded=False):
                    st.markdown(render_sources(msg["citations"]), unsafe_allow_html=True)

    user_input = st.chat_input("Ask a question...")
    query = user_input or st.session_state.pending_prompt
    if st.session_state.pending_prompt:
        st.session_state.pending_prompt = None

    if query:
        if not documents:
            st.warning("Upload a PDF or turn on the built-in guides in the sidebar.")
        else:
            st.session_state.messages.append({"role": "user", "content": query})
            with st.chat_message("user"):
                st.markdown(query)

            with st.chat_message("assistant"):
                with st.spinner("Searching documents..."):
                    res: RAGResponse = answer_question(
                        retriever=retriever,
                        question=query,
                        chat_history=st.session_state.messages,
                        top_k=top_k,
                        retrieval_mode=retrieval_mode,
                        strict_mode=strict_mode,
                        groq_api_key=active_groq_key,
                        model_name=model_name,
                    )
                st.markdown(res.answer)
                st.markdown(
                    render_quiet_meta(res.confidence, res.latency_ms, res.model_name),
                    unsafe_allow_html=True,
                )
                if res.citations:
                    with st.expander(f"Sources ({len(res.citations)})", expanded=False):
                        st.markdown(render_sources(res.citations), unsafe_allow_html=True)

            st.session_state.messages.append(
                {
                    "role": "assistant",
                    "content": res.answer,
                    "citations": res.citations,
                    "meta": {
                        "model_name": res.model_name,
                        "latency_ms": res.latency_ms,
                        "confidence": res.confidence,
                    },
                }
            )

    st.markdown(
        '<div class="quiet-disclaimer">Educational prototype only — not medical advice or diagnosis.</div>',
        unsafe_allow_html=True,
    )

# ---------------- TAB 2: COMPARE SEARCH ----------------
with tab_compare:
    st.caption("Compare how BM25 keyword search, vector search, and Hybrid RRF rank the same query.")
    test_q = st.text_input("Query", value="frequent urination fatigue blood sugar")
    if test_q.strip() and documents:
        col_a, col_b, col_c = st.columns(3)
        for col, title, mode in [
            (col_a, "BM25", "bm25"),
            (col_b, "Vector", "semantic"),
            (col_c, "Hybrid RRF", "hybrid"),
        ]:
            with col:
                st.markdown(f"**{title}**")
                hits = retriever.search(test_q, top_k=4, mode=mode)
                if hits:
                    st.dataframe(
                        pd.DataFrame(
                            [
                                {"#": h.rank, "Source": h.chunk.source, "Score": f"{h.score:.2f}"}
                                for h in hits
                            ]
                        ),
                        hide_index=True,
                        use_container_width=True,
                    )
                else:
                    st.caption("No matches.")

# ---------------- TAB 3: HOW IT WORKS ----------------
with tab_about:
    st.markdown(
        f"""
        <div class="step-row">
          <div class="step-num">01</div>
          <div>
            <div class="step-title">Page-aware ingestion</div>
            <div class="step-desc">Multi-PDF uploads and {len(documents)} indexed documents ({len(chunks)} overlapping chunks, {vocab_size:,} unique terms) with SHA-256 deduplication.</div>
          </div>
        </div>
        <div class="step-row">
          <div class="step-num">02</div>
          <div>
            <div class="step-title">Hybrid retrieval (BM25 + Vector RRF)</div>
            <div class="step-desc">Combines Okapi BM25 lexical search with {dense_backend} using Reciprocal Rank Fusion (k=60).</div>
          </div>
        </div>
        <div class="step-row">
          <div class="step-num">03</div>
          <div>
            <div class="step-title">Grounded generation &amp; citations</div>
            <div class="step-desc">Uses Groq Llama 3.1 when an API key is provided, or grounded extractive synthesis in Demo Mode — always returning verifiable source snippets.</div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    if documents:
        st.markdown("#### Indexed files")
        st.dataframe(
            pd.DataFrame(
                [
                    {"File": d.name, "Type": d.doc_type.upper(), "Pages": d.pages, "Chunks": d.chunks}
                    for d in documents
                ]
            ),
            hide_index=True,
            use_container_width=True,
        )
