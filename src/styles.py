"""Minimalist Clinical AI CSS (Perplexity / Claude inspired) for MedRAG Studio."""

from __future__ import annotations

import html
from typing import Sequence

from src.rag_pipeline import Citation

CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
}

.stApp {
    background: #FFFFFF;
    color: #0F172A;
}

/* Clean centered reading column */
.block-container {
    max-width: 820px;
    padding-top: 4rem;
    padding-bottom: 5rem;
}

/* Hide Streamlit chrome noise */
#MainMenu, footer, [data-testid="stDeployButton"] { display: none !important; }
header[data-testid="stHeader"] { background: transparent !important; height: 2.5rem; }

/* Minimal calm sidebar */
section[data-testid="stSidebar"] {
    background: #F8FAFC;
    border-right: 1px solid #EDF2F7;
}
section[data-testid="stSidebar"] .block-container {
    padding-top: 1.4rem;
    padding-left: 1.15rem;
    padding-right: 1.15rem;
}

.brand-row {
    display: flex;
    align-items: center;
    gap: 0.6rem;
    margin-bottom: 1.1rem;
}
.brand-mark {
    width: 30px;
    height: 30px;
    border-radius: 8px;
    background: #0F766E;
    color: #FFFFFF;
    display: flex;
    align-items: center;
    justify-content: center;
    font-weight: 700;
    font-size: 0.85rem;
    letter-spacing: -0.02em;
}
.brand-name {
    font-size: 0.96rem;
    font-weight: 700;
    color: #0F172A;
    line-height: 1.1;
}
.brand-sub {
    font-size: 0.7rem;
    color: #64748B;
}

.side-label {
    font-size: 0.7rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: #94A3B8;
    margin: 1rem 0 0.45rem 0;
}

/* Subtle top bar */
.topbar {
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding-bottom: 0.85rem;
    margin-bottom: 0.6rem;
    border-bottom: 1px solid #F1F5F9;
}
.topbar-title {
    font-size: 1.12rem;
    font-weight: 700;
    color: #0F172A;
    letter-spacing: -0.015em;
}
.topbar-meta {
    display: flex;
    align-items: center;
    gap: 0.45rem;
    flex-wrap: wrap;
}
.soft-pill {
    font-size: 0.72rem;
    font-weight: 500;
    color: #475569;
    background: #F1F5F9;
    padding: 0.22rem 0.62rem;
    border-radius: 999px;
}
.soft-pill-live {
    background: #F0FDFA;
    color: #0F766E;
}

/* Clean underline tabs */
div[data-baseweb="tab-list"] {
    gap: 1.25rem;
    border-bottom: 1px solid #E2E8F0;
    margin-bottom: 1.5rem;
    background: transparent;
}
button[data-baseweb="tab"] {
    padding: 0.45rem 0 0.65rem 0 !important;
    font-size: 0.85rem !important;
    font-weight: 500 !important;
    color: #64748B !important;
    background: transparent !important;
    border: none !important;
}
button[data-baseweb="tab"][aria-selected="true"] {
    color: #0F172A !important;
    font-weight: 600 !important;
}
div[data-baseweb="tab-highlight"] {
    background-color: #0F766E !important;
    height: 2px !important;
}

/* Calm centered empty state */
.empty-hero {
    text-align: center;
    padding: 2.4rem 1rem 1.7rem 1rem;
}
.empty-title {
    font-size: 1.65rem;
    font-weight: 700;
    color: #0F172A;
    letter-spacing: -0.025em;
    margin: 0 0 0.5rem 0;
}
.empty-sub {
    font-size: 0.92rem;
    color: #64748B;
    max-width: 500px;
    margin: 0 auto;
    line-height: 1.55;
}

/* Subtle buttons */
div.stButton > button {
    border-radius: 10px !important;
    border: 1px solid #E2E8F0 !important;
    background: #FFFFFF !important;
    color: #1E293B !important;
    font-size: 0.83rem !important;
    font-weight: 500 !important;
    padding: 0.6rem 0.9rem !important;
    box-shadow: 0 1px 2px rgba(15, 23, 42, 0.03) !important;
    transition: all 0.15s ease !important;
    text-align: left !important;
}
div.stButton > button:hover {
    border-color: #0F766E !important;
    background: #F0FDFA !important;
    color: #0F766E !important;
}

/* Clean airy chat messages */
div[data-testid="stChatMessage"] {
    background: transparent !important;
    border: none !important;
    padding: 0.75rem 0 !important;
    box-shadow: none !important;
}

/* Tiny quiet telemetry line */
.quiet-meta {
    font-size: 0.73rem;
    color: #94A3B8;
    margin: 0.35rem 0 0.5rem 0;
    font-weight: 500;
}
.quiet-meta b {
    color: #0F766E;
    font-weight: 600;
}

/* Clean minimal source citation items */
.src-item {
    background: #F8FAFC;
    border: 1px solid #E2E8F0;
    border-radius: 10px;
    padding: 0.75rem 0.95rem;
    margin-bottom: 0.55rem;
}
.src-top {
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 0.5rem;
    margin-bottom: 0.3rem;
}
.src-name {
    font-size: 0.8rem;
    font-weight: 600;
    color: #0F172A;
}
.src-score {
    font-size: 0.71rem;
    font-weight: 600;
    color: #0F766E;
}
.src-text {
    font-size: 0.79rem;
    color: #475569;
    line-height: 1.5;
    margin-bottom: 0.35rem;
}
.src-bars {
    font-size: 0.69rem;
    color: #94A3B8;
}

/* Subtle footer disclaimer */
.quiet-disclaimer {
    text-align: center;
    font-size: 0.71rem;
    color: #94A3B8;
    margin-top: 1.1rem;
}

/* Clean About step list */
.step-row {
    display: flex;
    gap: 0.9rem;
    padding: 0.85rem 0;
    border-bottom: 1px solid #F1F5F9;
}
.step-num {
    font-size: 0.75rem;
    font-weight: 700;
    color: #0F766E;
    background: #F0FDFA;
    border-radius: 6px;
    padding: 0.2rem 0.5rem;
    height: fit-content;
    flex-shrink: 0;
}
.step-title {
    font-size: 0.9rem;
    font-weight: 600;
    color: #0F172A;
    margin-bottom: 0.15rem;
}
.step-desc {
    font-size: 0.82rem;
    color: #64748B;
    line-height: 1.48;
}
</style>
"""


def render_topbar(doc_count: int, mode_label: str, llm_active: bool) -> str:
    engine = "Groq Llama 3.1" if llm_active else "Demo Mode"
    return f"""
<div class="topbar">
  <div class="topbar-title">MedRAG Studio</div>
  <div class="topbar-meta">
    <span class="soft-pill soft-pill-live">{html.escape(engine)}</span>
    <span class="soft-pill">{html.escape(mode_label)}</span>
    <span class="soft-pill">{doc_count} doc{'s' if doc_count != 1 else ''}</span>
  </div>
</div>
"""


def render_quiet_meta(confidence: float, latency_ms: float, model_name: str) -> str:
    pct = int(round(confidence * 100))
    return (
        f'<div class="quiet-meta">'
        f'<b>{pct}% grounded</b> · {latency_ms:.1f} ms · {html.escape(model_name)}'
        f'</div>'
    )


def render_sources(citations: Sequence[Citation]) -> str:
    blocks = []
    for c in citations:
        pct = int(round(min(1.0, max(0.0, c.score)) * 100))
        b_pct = int(round(min(1.0, max(0.0, c.bm25_score)) * 100))
        v_pct = int(round(min(1.0, max(0.0, c.vector_score)) * 100))
        snippet = html.escape(c.snippet).replace("\n", "<br>")
        blocks.append(
            f"""
<div class="src-item">
  <div class="src-top">
    <span class="src-name">[{c.ref_id}] {html.escape(c.source)} · Page {c.page}</span>
    <span class="src-score">{pct}% match</span>
  </div>
  <div class="src-text">{snippet}</div>
  <div class="src-bars">BM25 {b_pct}% &nbsp;·&nbsp; Vector {v_pct}%</div>
</div>
"""
        )
    return "\n".join(blocks)
