"""Hybrid RAG Retrieval Engine: Okapi BM25 + Vector Similarity + RRF Fusion."""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

from src.document_loader import DocumentChunk

STOPWORDS = {
    "a", "an", "the", "and", "or", "but", "if", "then", "else", "for", "of",
    "to", "in", "on", "at", "by", "with", "about", "as", "into", "is", "are",
    "was", "were", "be", "been", "being", "have", "has", "had", "do", "does",
    "did", "can", "could", "should", "would", "may", "might", "will", "this",
    "that", "these", "those", "it", "its", "what", "which", "who", "whom",
    "how", "why", "when", "where", "from", "up", "down", "out", "over", "me",
    "my", "you", "your", "we", "our", "they", "their", "i", "not", "no",
}

TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> List[str]:
    """Lowercase alphanumeric tokenizer with light stopword filtering."""
    tokens = TOKEN_RE.findall(text.lower())
    filtered = [t for t in tokens if len(t) > 1 and t not in STOPWORDS]
    return filtered or tokens


@dataclass
class RetrievalResult:
    """Ranked chunk with per-signal retrieval scores for transparency."""

    chunk: DocumentChunk
    score: float
    bm25_score: float
    vector_score: float
    rank: int
    backend: str


class HybridRetriever:
    """Self-contained Hybrid Retriever combining BM25 + Semantic/TF-IDF vectors.

    Uses FAISS + SentenceTransformers automatically when installed, and falls
    back seamlessly to pure-Python TF-IDF cosine similarity so demos always work.
    """

    def __init__(
        self,
        chunks: Sequence[DocumentChunk],
        k1: float = 1.5,
        b: float = 0.75,
        rrf_k: int = 60,
        enable_dense_embeddings: bool = True,
    ) -> None:
        self.chunks: List[DocumentChunk] = list(chunks)
        self.k1 = k1
        self.b = b
        self.rrf_k = rrf_k
        self.dense_backend = "TF-IDF Cosine Vector"

        self._tokens: List[List[str]] = [tokenize(c.text) for c in self.chunks]
        self._doc_freqs: Counter[str] = Counter()
        self._doc_lens: List[int] = [len(t) for t in self._tokens]
        self._avg_dl: float = (
            sum(self._doc_lens) / len(self._doc_lens) if self._doc_lens else 1.0
        )
        self._term_counts: List[Counter[str]] = []

        for toks in self._tokens:
            counts = Counter(toks)
            self._term_counts.append(counts)
            for term in counts:
                self._doc_freqs[term] += 1

        # Precompute TF-IDF vectors for instant pure-Python cosine search.
        n_docs = max(1, len(self.chunks))
        self._idf: Dict[str, float] = {
            term: math.log((n_docs + 1) / (df + 1)) + 1.0
            for term, df in self._doc_freqs.items()
        }
        self._tfidf_vecs: List[Dict[str, float]] = []
        self._tfidf_norms: List[float] = []
        for counts in self._term_counts:
            vec = {t: (1.0 + math.log(cnt)) * self._idf[t] for t, cnt in counts.items()}
            norm = math.sqrt(sum(v * v for v in vec.values())) or 1.0
            self._tfidf_vecs.append(vec)
            self._tfidf_norms.append(norm)

        # Optional dense embeddings (FAISS + HuggingFace all-MiniLM-L6-v2).
        self._faiss_store = None
        if enable_dense_embeddings and self.chunks:
            self._try_init_faiss()

    def _try_init_faiss(self) -> None:
        try:
            from langchain_community.vectorstores import FAISS  # type: ignore
            from langchain_core.documents import Document  # type: ignore
            from langchain_huggingface import HuggingFaceEmbeddings  # type: ignore

            docs = [
                Document(
                    page_content=c.text,
                    metadata={"chunk_idx": i, "source": c.source, "page": c.page},
                )
                for i, c in enumerate(self.chunks)
            ]
            embeddings = HuggingFaceEmbeddings(
                model_name="sentence-transformers/all-MiniLM-L6-v2"
            )
            self._faiss_store = FAISS.from_documents(docs, embeddings)
            self.dense_backend = "FAISS + MiniLM-L6-v2"
        except Exception:
            self._faiss_store = None
            self.dense_backend = "TF-IDF Cosine Vector"

    def _bm25_scores(self, query_tokens: List[str]) -> List[float]:
        n_docs = len(self.chunks)
        if not n_docs or not query_tokens:
            return [0.0] * n_docs

        scores = [0.0] * n_docs
        for term in query_tokens:
            df = self._doc_freqs.get(term, 0)
            if df == 0:
                continue
            idf = math.log((n_docs - df + 0.5) / (df + 0.5) + 1.0)
            for idx, counts in enumerate(self._term_counts):
                tf = counts.get(term, 0)
                if tf == 0:
                    continue
                denom = tf + self.k1 * (
                    1.0 - self.b + self.b * (self._doc_lens[idx] / (self._avg_dl or 1.0))
                )
                scores[idx] += idf * ((tf * (self.k1 + 1.0)) / denom)
        return scores

    def _vector_scores(self, query: str, query_tokens: List[str]) -> List[float]:
        n_docs = len(self.chunks)
        if not n_docs or not query_tokens:
            return [0.0] * n_docs

        if self._faiss_store is not None:
            scores = [0.0] * n_docs
            hits = self._faiss_store.similarity_search_with_score(query, k=n_docs)
            for doc, dist in hits:
                idx = doc.metadata.get("chunk_idx")
                if idx is not None and 0 <= idx < n_docs:
                    # Convert L2 distance into bounded (0, 1] similarity.
                    scores[idx] = 1.0 / (1.0 + max(0.0, float(dist)))
            return scores

        q_counts = Counter(query_tokens)
        q_vec = {
            t: (1.0 + math.log(cnt)) * self._idf.get(t, 1.0)
            for t, cnt in q_counts.items()
            if t in self._idf
        }
        if not q_vec:
            return [0.0] * n_docs
        q_norm = math.sqrt(sum(v * v for v in q_vec.values())) or 1.0

        scores = []
        for vec, norm in zip(self._tfidf_vecs, self._tfidf_norms):
            dot = sum(q_val * vec.get(term, 0.0) for term, q_val in q_vec.items())
            scores.append(dot / (q_norm * norm))
        return scores

    def search(
        self,
        query: str,
        top_k: int = 4,
        mode: str = "hybrid",
    ) -> List[RetrievalResult]:
        """Search indexed chunks using 'hybrid' (RRF), 'semantic', or 'bm25'."""
        if not self.chunks or not query.strip():
            return []

        q_tokens = tokenize(query)
        bm25 = self._bm25_scores(q_tokens)
        vec = self._vector_scores(query, q_tokens)
        n_docs = len(self.chunks)

        # Normalize per-signal scores to [0, 1] for UI display clarity.
        max_bm25 = max(bm25) or 1.0
        max_vec = max(vec) or 1.0
        bm25_norm = [s / max_bm25 for s in bm25]
        vec_norm = [s / max_vec for s in vec]

        mode_key = mode.lower().strip()
        if mode_key == "bm25":
            combined = bm25_norm
            backend_label = "BM25 Keyword"
        elif mode_key == "semantic":
            combined = vec_norm
            backend_label = self.dense_backend
        else:
            bm25_order = sorted(range(n_docs), key=lambda i: bm25[i], reverse=True)
            vec_order = sorted(range(n_docs), key=lambda i: vec[i], reverse=True)
            bm25_rank = {idx: rank for rank, idx in enumerate(bm25_order, start=1)}
            vec_rank = {idx: rank for rank, idx in enumerate(vec_order, start=1)}

            raw_rrf = [
                (1.0 / (self.rrf_k + bm25_rank[i])) + (1.0 / (self.rrf_k + vec_rank[i]))
                for i in range(n_docs)
            ]
            # Keep zero-evidence docs at 0 so strict RAG properly reports no match.
            combined = [
                raw_rrf[i] if (bm25[i] > 0.0 or vec[i] > 0.0) else 0.0
                for i in range(n_docs)
            ]
            max_rrf = max(combined) or 1.0
            combined = [s / max_rrf for s in combined]
            backend_label = f"Hybrid RRF (BM25 + {self.dense_backend})"

        ranked_indices = sorted(range(n_docs), key=lambda i: combined[i], reverse=True)
        results: List[RetrievalResult] = []
        for rank, idx in enumerate(ranked_indices[: max(1, top_k)], start=1):
            if bm25[idx] <= 0.0 and vec[idx] <= 0.0:
                continue
            results.append(
                RetrievalResult(
                    chunk=self.chunks[idx],
                    score=round(combined[idx], 4),
                    bm25_score=round(bm25_norm[idx], 4),
                    vector_score=round(vec_norm[idx], 4),
                    rank=rank,
                    backend=backend_label,
                )
            )
        return results

    def stats(self) -> Tuple[int, int, str]:
        """Return (chunk_count, vocabulary_size, dense_backend_name)."""
        return len(self.chunks), len(self._doc_freqs), self.dense_backend
