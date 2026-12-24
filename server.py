"""Lightweight Starlette + Uvicorn backend serving the custom MedRAG AI web UI."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, List

from starlette.applications import Starlette
from starlette.middleware import Middleware
from starlette.middleware.cors import CORSMiddleware
from starlette.requests import Request
from starlette.responses import FileResponse, JSONResponse
from starlette.routing import Mount, Route
from starlette.staticfiles import StaticFiles

from src.document_loader import (
    DocumentChunk,
    SourceDocument,
    ingest_pdf_bytes,
    list_sample_topics,
    load_sample_knowledge_base,
)
from src.rag_pipeline import answer_question
from src.retriever import HybridRetriever

try:
    from dotenv import load_dotenv  # type: ignore

    load_dotenv()
except ImportError:
    pass

ROOT_DIR = Path(__file__).resolve().parent
DATA_DIR = ROOT_DIR / "data"
WEB_DIR = ROOT_DIR / "web"

# In-memory knowledge store for the active session.
class KnowledgeState:
    def __init__(self) -> None:
        self.chunk_size = 750
        self.chunk_overlap = 100
        self.use_samples = True
        self.uploaded_docs: Dict[str, tuple[SourceDocument, List[DocumentChunk]]] = {}
        self.documents: List[SourceDocument] = []
        self.chunks: List[DocumentChunk] = []
        self.retriever = HybridRetriever([], enable_dense_embeddings=False)
        self.rebuild()

    def rebuild(self) -> None:
        docs: List[SourceDocument] = []
        chunks: List[DocumentChunk] = []
        if self.use_samples:
            s_docs, s_chunks = load_sample_knowledge_base(
                DATA_DIR,
                chunk_size=self.chunk_size,
                chunk_overlap=self.chunk_overlap,
            )
            docs.extend(s_docs)
            chunks.extend(s_chunks)
        for doc_meta, doc_chunks in self.uploaded_docs.values():
            docs.append(doc_meta)
            chunks.extend(doc_chunks)

        self.documents = docs
        self.chunks = chunks
        # Enable dense embeddings when sentence-transformers + faiss are installed.
        self.retriever = HybridRetriever(chunks, enable_dense_embeddings=True)


STATE = KnowledgeState()


def _serialize_doc(doc: SourceDocument) -> dict:
    title = Path(doc.name).stem.replace("_", " ").title()
    return {
        "name": doc.name,
        "title": title,
        "doc_type": doc.doc_type,
        "pages": doc.pages,
        "chars": doc.chars,
        "chunks": doc.chunks,
    }


async def homepage(_request: Request) -> FileResponse:
    return FileResponse(WEB_DIR / "index.html")


async def api_status(_request: Request) -> JSONResponse:
    chunk_count, vocab_size, dense_backend = STATE.retriever.stats()
    return JSONResponse(
        {
            "doc_count": len(STATE.documents),
            "chunk_count": chunk_count,
            "vocab_size": vocab_size,
            "dense_backend": dense_backend,
            "has_env_groq_key": bool(os.getenv("GROQ_API_KEY", "").strip()),
            "documents": [_serialize_doc(d) for d in STATE.documents],
        }
    )


async def api_topics(_request: Request) -> JSONResponse:
    items = []
    for doc in STATE.documents:
        doc_chunks = [c for c in STATE.chunks if c.source == doc.name]
        preview = doc_chunks[0].text[:240].strip() if doc_chunks else ""
        items.append(
            {
                **_serialize_doc(doc),
                "preview": preview,
                "full_text": "\n\n".join(c.text for c in doc_chunks[:3]),
            }
        )
    return JSONResponse({"documents": items, "available_samples": list_sample_topics(DATA_DIR)})


async def api_chat(request: Request) -> JSONResponse:
    body = await request.json()
    question = str(body.get("question", "")).strip()
    if not question:
        return JSONResponse({"error": "Question cannot be empty."}, status_code=400)

    history = body.get("history") or []
    top_k = int(body.get("top_k", 4))
    retrieval_mode = str(body.get("retrieval_mode", "hybrid"))
    strict_mode = bool(body.get("strict_mode", True))
    groq_api_key = str(body.get("groq_api_key", "")).strip()
    model_name = str(body.get("model_name", "llama-3.1-8b-instant"))

    resp = answer_question(
        retriever=STATE.retriever,
        question=question,
        chat_history=history,
        top_k=max(1, min(8, top_k)),
        retrieval_mode=retrieval_mode,
        strict_mode=strict_mode,
        groq_api_key=groq_api_key or None,
        model_name=model_name,
    )
    return JSONResponse(
        {
            "answer": resp.answer,
            "latency_ms": resp.latency_ms,
            "retrieval_latency_ms": resp.retrieval_latency_ms,
            "generation_latency_ms": resp.generation_latency_ms,
            "mode": resp.mode,
            "model_name": resp.model_name,
            "retrieval_backend": resp.retrieval_backend,
            "confidence": resp.confidence,
            "score_note": "Heuristic retrieval relevance score (not a probability of medical correctness).",
            "grounded": resp.grounded,
            "citations": [
                {
                    "ref_id": c.ref_id,
                    "source": c.source,
                    "page": c.page,
                    "chunk_id": c.chunk_id,
                    "score": c.score,
                    "bm25_score": c.bm25_score,
                    "vector_score": c.vector_score,
                    "snippet": c.snippet,
                }
                for c in resp.citations
            ],
        }
    )


async def api_compare(request: Request) -> JSONResponse:
    body = await request.json()
    query = str(body.get("query", "")).strip()
    top_k = max(1, min(6, int(body.get("top_k", 4))))
    if not query:
        return JSONResponse({"bm25": [], "semantic": [], "hybrid": []})

    payload = {}
    for mode in ("bm25", "semantic", "hybrid"):
        hits = STATE.retriever.search(query, top_k=top_k, mode=mode)
        payload[mode] = [
            {
                "rank": h.rank,
                "source": h.chunk.source,
                "page": h.chunk.page,
                "score": h.score,
                "bm25_score": h.bm25_score,
                "vector_score": h.vector_score,
                "snippet": h.chunk.text[:220].strip() + ("…" if len(h.chunk.text) > 220 else ""),
            }
            for h in hits
        ]
    _, _, dense_backend = STATE.retriever.stats()
    payload["dense_backend"] = dense_backend
    return JSONResponse(payload)


async def api_upload(request: Request) -> JSONResponse:
    form = await request.form()
    files = form.getlist("files")
    if not files:
        return JSONResponse({"error": "No PDF files provided."}, status_code=400)

    added: List[dict] = []
    errors: List[str] = []
    for item in files:
        filename = getattr(item, "filename", "uploaded.pdf")
        try:
            data = await item.read()
            doc, chunks = ingest_pdf_bytes(
                filename,
                data,
                chunk_size=STATE.chunk_size,
                chunk_overlap=STATE.chunk_overlap,
            )
            STATE.uploaded_docs[filename] = (doc, chunks)
            added.append(_serialize_doc(doc))
        except Exception as exc:
            errors.append(f"{filename}: {exc}")

    if added:
        STATE.rebuild()

    return JSONResponse(
        {
            "added": added,
            "errors": errors,
            "doc_count": len(STATE.documents),
            "chunk_count": len(STATE.chunks),
        }
    )


async def api_delete_doc(request: Request) -> JSONResponse:
    name = request.path_params["name"]
    if name in STATE.uploaded_docs:
        del STATE.uploaded_docs[name]
        STATE.rebuild()
        return JSONResponse({"deleted": name, "doc_count": len(STATE.documents)})
    return JSONResponse({"error": "Document not removable."}, status_code=404)


routes = [
    Route("/", homepage),
    Route("/api/status", api_status, methods=["GET"]),
    Route("/api/topics", api_topics, methods=["GET"]),
    Route("/api/chat", api_chat, methods=["POST"]),
    Route("/api/compare", api_compare, methods=["POST"]),
    Route("/api/upload", api_upload, methods=["POST"]),
    Route("/api/doc/{name}", api_delete_doc, methods=["DELETE"]),
    Mount("/static", StaticFiles(directory=str(WEB_DIR)), name="static"),
]

app = Starlette(
    debug=False,
    routes=routes,
    middleware=[
        Middleware(
            CORSMiddleware,
            allow_origins=["*"],
            allow_methods=["*"],
            allow_headers=["*"],
        )
    ],
)
