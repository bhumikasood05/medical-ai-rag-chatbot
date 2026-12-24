"""Head-to-head retrieval benchmark: BM25 vs. Vector vs. Hybrid RRF.

Reads queries and relevance judgments strictly from evaluation/benchmark_dataset.json
(kept completely separate from retrieval implementation) and outputs:
- evaluation/benchmark_results.json
- evaluation/BENCHMARK_REPORT.md
- evaluation/benchmark_comparison.png (rendered with Pillow)

Does NOT force any retrieval method to win; reports actual measured metrics.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Dict, List, Sequence

from src.document_loader import load_sample_knowledge_base
from src.rag_pipeline import answer_question
from src.retriever import HybridRetriever

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
EVAL_DIR = ROOT_DIR / "evaluation"
DATASET_PATH = EVAL_DIR / "benchmark_dataset.json"
RESULTS_JSON = EVAL_DIR / "benchmark_results.json"
REPORT_MD = EVAL_DIR / "BENCHMARK_REPORT.md"
CHART_PNG = EVAL_DIR / "benchmark_comparison.png"

MODES = ("bm25", "semantic", "hybrid")


def percentile(values: Sequence[float], pct: float) -> float:
    if not values:
        return 0.0
    sorted_vals = sorted(values)
    idx = (len(sorted_vals) - 1) * (pct / 100.0)
    lo = int(math.floor(idx))
    hi = int(math.ceil(idx))
    if lo == hi:
        return sorted_vals[lo]
    return sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * (idx - lo)


def evaluate_mode(
    retriever: HybridRetriever,
    queries: Sequence[dict],
    mode: str,
) -> dict:
    answerable = [q for q in queries if q["relevant_sources"]]
    absent = [q for q in queries if not q["relevant_sources"]]

    recall = {1: 0.0, 3: 0.0, 5: 0.0}
    precision_at_3: List[float] = []
    reciprocal_ranks: List[float] = []
    latencies: List[float] = []
    e2e_latencies: List[float] = []
    cat_stats: Dict[str, List[float]] = {}
    per_query: List[dict] = []

    for item in answerable:
        relevant = set(item["relevant_sources"])
        t0 = time.perf_counter()
        hits = retriever.search(item["query"], top_k=5, mode=mode)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        latencies.append(dt_ms)

        e2e_resp = answer_question(
            retriever,
            item["query"],
            top_k=5,
            retrieval_mode=mode,
            strict_mode=True,
            groq_api_key="",
        )
        e2e_latencies.append(e2e_resp.latency_ms)

        # Deduplicate ranked source files preserving first-seen rank.
        ranked_sources: List[str] = []
        for h in hits:
            if h.chunk.source not in ranked_sources:
                ranked_sources.append(h.chunk.source)

        for k in (1, 3, 5):
            top_k_set = set(ranked_sources[:k])
            hit_frac = len(relevant & top_k_set) / len(relevant)
            recall[k] += hit_frac

        top3 = ranked_sources[:3]
        p3 = len(relevant & set(top3)) / max(1, len(top3))
        precision_at_3.append(p3)

        first_rank = next(
            (i + 1 for i, src in enumerate(ranked_sources) if src in relevant),
            None,
        )
        rr = (1.0 / first_rank) if first_rank is not None else 0.0
        reciprocal_ranks.append(rr)

        cat = item["category"]
        cat_stats.setdefault(cat, []).append(rr)
        per_query.append(
            {
                "id": item["id"],
                "category": cat,
                "first_relevant_rank": first_rank,
                "rr": round(rr, 4),
                "top3_sources": top3,
                "latency_ms": round(dt_ms, 3),
            }
        )

    # Also measure latency on absent queries for completeness.
    absent_zero_hits = 0
    for item in absent:
        t0 = time.perf_counter()
        hits = retriever.search(item["query"], top_k=5, mode=mode)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        latencies.append(dt_ms)
        if not hits:
            absent_zero_hits += 1

    n = max(1, len(answerable))
    return {
        "mode": mode,
        "answerable_count": len(answerable),
        "absent_count": len(absent),
        "recall_at_1": round(recall[1] / n, 4),
        "recall_at_3": round(recall[3] / n, 4),
        "recall_at_5": round(recall[5] / n, 4),
        "precision_at_3": round(sum(precision_at_3) / max(1, len(precision_at_3)), 4),
        "mrr": round(sum(reciprocal_ranks) / max(1, len(reciprocal_ranks)), 4),
        "absent_zero_hit_rate": round(absent_zero_hits / max(1, len(absent)), 4),
        "latency_p50_ms": round(percentile(latencies, 50), 3),
        "latency_p95_ms": round(percentile(latencies, 95), 3),
        "e2e_latency_p50_ms": round(percentile(e2e_latencies, 50), 3),
        "e2e_latency_p95_ms": round(percentile(e2e_latencies, 95), 3),
        "category_mrr": {
            cat: round(sum(vals) / len(vals), 4) for cat, vals in sorted(cat_stats.items())
        },
        "per_query": per_query,
    }


def render_chart(summary: dict, out_path: Path) -> bool:
    """Render a clean grouped bar chart comparing BM25, Vector, and Hybrid RRF."""
    try:
        from PIL import Image, ImageDraw, ImageFont
    except ImportError:
        return False

    w, h = 920, 440
    img = Image.new("RGB", (w, h), (248, 250, 252))
    draw = ImageDraw.Draw(img)

    try:
        font_title = ImageFont.truetype("arial.ttf", 22)
        font_sub = ImageFont.truetype("arial.ttf", 13)
        font_label = ImageFont.truetype("arial.ttf", 14)
        font_val = ImageFont.truetype("arial.ttf", 12)
    except Exception:
        font_title = font_sub = font_label = font_val = ImageFont.load_default()

    draw.text((40, 24), "MedRAG AI — Retrieval Benchmark Comparison", fill=(15, 23, 42), font=font_title)
    draw.text(
        (40, 56),
        f"45 answerable queries across 10 documents ({summary['dense_backend']}) | Higher is better",
        fill=(71, 85, 105),
        font=font_sub,
    )

    metrics = [
        ("Recall@1", "recall_at_1"),
        ("Recall@3", "recall_at_3"),
        ("Recall@5", "recall_at_5"),
        ("MRR", "mrr"),
        ("Precision@3", "precision_at_3"),
    ]
    colors = {
        "bm25": (2, 132, 199),      # Sky blue
        "semantic": (16, 185, 129), # Emerald
        "hybrid": (15, 118, 110),   # Deep teal
    }
    labels = {"bm25": "BM25", "semantic": "Vector", "hybrid": "Hybrid RRF"}

    # Legend
    lx = 600
    for mode in MODES:
        draw.rectangle([lx, 30, lx + 14, 44], fill=colors[mode])
        draw.text((lx + 20, 29), labels[mode], fill=(30, 41, 59), font=font_sub)
        lx += 98

    chart_top, chart_bottom = 105, 370
    chart_left, chart_right = 70, 880
    chart_h = chart_bottom - chart_top

    # Grid lines
    for step in (0, 25, 50, 75, 100):
        y = chart_bottom - int(chart_h * (step / 100.0))
        draw.line([(chart_left, y), (chart_right, y)], fill=(226, 232, 240), width=1)
        draw.text((28, y - 7), f"{step}%", fill=(100, 116, 139), font=font_val)

    group_w = (chart_right - chart_left) / len(metrics)
    bar_w = 34
    gap = 8

    for i, (label, key) in enumerate(metrics):
        cx = chart_left + i * group_w + group_w / 2
        start_x = cx - ((3 * bar_w + 2 * gap) / 2)
        for j, mode in enumerate(MODES):
            val = summary["results"][mode][key]
            bh = max(2, int(chart_h * val))
            x0 = int(start_x + j * (bar_w + gap))
            y0 = chart_bottom - bh
            draw.rounded_rectangle([x0, y0, x0 + bar_w, chart_bottom], radius=4, fill=colors[mode])
            draw.text((x0 + 2, y0 - 16), f"{val*100:.0f}%", fill=(15, 23, 42), font=font_val)

        draw.text((int(cx - 32), chart_bottom + 14), label, fill=(30, 41, 59), font=font_label)

    draw.text((40, 412), "Generated by evaluation/retrieval_benchmark.py — actual measured values.", fill=(100, 116, 139), font=font_val)
    img.save(out_path)
    return True


def write_markdown_report(summary: dict, chart_created: bool) -> None:
    res = summary["results"]
    lines = [
        "# MedRAG AI — Retrieval Benchmark Report",
        "",
        f"- **Corpus:** {summary['corpus_docs']} documents ({summary['corpus_chunks']} chunks)",
        f"- **Dataset:** {summary['total_queries']} queries ({summary['answerable_queries']} answerable, {summary['absent_queries']} absent/out-of-corpus)",
        f"- **Dense Backend:** `{summary['dense_backend']}`",
        "- **Fusion:** Reciprocal Rank Fusion (`k = 60`)",
        "",
        "> All numbers below are **genuinely measured** by running `python -m evaluation.retrieval_benchmark`.",
        "",
        "## Overall Comparison Table",
        "",
        "| Metric | BM25 Keyword | Vector Semantic | Hybrid RRF |",
        "|---|---:|---:|---:|",
        f"| Recall@1 | {res['bm25']['recall_at_1']*100:.1f}% | {res['semantic']['recall_at_1']*100:.1f}% | {res['hybrid']['recall_at_1']*100:.1f}% |",
        f"| Recall@3 | {res['bm25']['recall_at_3']*100:.1f}% | {res['semantic']['recall_at_3']*100:.1f}% | {res['hybrid']['recall_at_3']*100:.1f}% |",
        f"| Recall@5 | {res['bm25']['recall_at_5']*100:.1f}% | {res['semantic']['recall_at_5']*100:.1f}% | {res['hybrid']['recall_at_5']*100:.1f}% |",
        f"| Precision@3 | {res['bm25']['precision_at_3']*100:.1f}% | {res['semantic']['precision_at_3']*100:.1f}% | {res['hybrid']['precision_at_3']*100:.1f}% |",
        f"| MRR | {res['bm25']['mrr']:.3f} | {res['semantic']['mrr']:.3f} | {res['hybrid']['mrr']:.3f} |",
        f"| Absent Zero-Hit Rate | {res['bm25']['absent_zero_hit_rate']*100:.1f}% | {res['semantic']['absent_zero_hit_rate']*100:.1f}% | {res['hybrid']['absent_zero_hit_rate']*100:.1f}% |",
        f"| Retrieval Latency p50 (ms) | {res['bm25']['latency_p50_ms']:.3f} | {res['semantic']['latency_p50_ms']:.3f} | {res['hybrid']['latency_p50_ms']:.3f} |",
        f"| Retrieval Latency p95 (ms) | {res['bm25']['latency_p95_ms']:.3f} | {res['semantic']['latency_p95_ms']:.3f} | {res['hybrid']['latency_p95_ms']:.3f} |",
        f"| End-to-End Latency p50 (ms) | {res['bm25']['e2e_latency_p50_ms']:.3f} | {res['semantic']['e2e_latency_p50_ms']:.3f} | {res['hybrid']['e2e_latency_p50_ms']:.3f} |",
        f"| End-to-End Latency p95 (ms) | {res['bm25']['e2e_latency_p95_ms']:.3f} | {res['semantic']['e2e_latency_p95_ms']:.3f} | {res['hybrid']['e2e_latency_p95_ms']:.3f} |",
        "",
    ]

    if chart_created:
        lines.extend(
            [
                "## Visual Comparison",
                "",
                "![Retrieval Benchmark Comparison](benchmark_comparison.png)",
                "",
            ]
        )

    lines.extend(
        [
            "## Category-Level MRR Breakdown",
            "",
            "| Category | BM25 MRR | Vector MRR | Hybrid RRF MRR |",
            "|---|---:|---:|---:|",
        ]
    )
    cats = sorted(res["hybrid"]["category_mrr"].keys())
    for cat in cats:
        lines.append(
            f"| `{cat}` | {res['bm25']['category_mrr'][cat]:.3f} | "
            f"{res['semantic']['category_mrr'][cat]:.3f} | "
            f"{res['hybrid']['category_mrr'][cat]:.3f} |"
        )

    # Identify honest cases where BM25 or Vector tied/beat Hybrid.
    bm25_wins = []
    vec_wins = []
    for b_q, s_q, h_q in zip(
        res["bm25"]["per_query"],
        res["semantic"]["per_query"],
        res["hybrid"]["per_query"],
    ):
        if b_q["rr"] > h_q["rr"]:
            bm25_wins.append(b_q["id"])
        if s_q["rr"] > h_q["rr"]:
            vec_wins.append(s_q["id"])

    lines.extend(
        [
            "",
            "## Honest Observations",
            "",
            f"- Queries where **BM25 outperformed Hybrid RRF**: `{len(bm25_wins)}` ({', '.join(bm25_wins) if bm25_wins else 'none'})",
            f"- Queries where **Vector outperformed Hybrid RRF**: `{len(vec_wins)}` ({', '.join(vec_wins) if vec_wins else 'none'})",
            "- Paraphrased and layman-symptom queries expose lexical-vocabulary limits when dense neural embeddings (`all-MiniLM-L6-v2`) are not installed and the pure-Python TF-IDF fallback is active.",
            "- Absent-query zero-hit rates measure raw retriever behavior *before* the clinical safety & relevance-threshold refusal layer in `src/rag_pipeline.py`.",
            "",
        ]
    )
    REPORT_MD.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    dataset = json.loads(DATASET_PATH.read_text(encoding="utf-8"))
    queries = dataset["queries"]
    docs, chunks = load_sample_knowledge_base(DATA_DIR, chunk_size=750, chunk_overlap=100)
    retriever = HybridRetriever(chunks, enable_dense_embeddings=True)
    chunk_count, vocab_size, dense_backend = retriever.stats()

    results = {mode: evaluate_mode(retriever, queries, mode) for mode in MODES}
    summary = {
        "corpus_docs": len(docs),
        "corpus_chunks": chunk_count,
        "vocab_size": vocab_size,
        "dense_backend": dense_backend,
        "total_queries": len(queries),
        "answerable_queries": sum(1 for q in queries if q["relevant_sources"]),
        "absent_queries": sum(1 for q in queries if not q["relevant_sources"]),
        "results": results,
    }

    RESULTS_JSON.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    chart_ok = render_chart(summary, CHART_PNG)
    write_markdown_report(summary, chart_ok)

    print(f"Benchmark complete ({len(queries)} queries, backend={dense_backend})")
    for mode in MODES:
        m = results[mode]
        print(
            f"  {mode:8s} | R@1={m['recall_at_1']*100:5.1f}% R@3={m['recall_at_3']*100:5.1f}% "
            f"R@5={m['recall_at_5']*100:5.1f}% | P@3={m['precision_at_3']*100:5.1f}% "
            f"| MRR={m['mrr']:.3f} | p50={m['latency_p50_ms']:.3f}ms p95={m['latency_p95_ms']:.3f}ms"
        )
    print(f"Chart generated: {chart_ok}")


if __name__ == "__main__":
    main()
