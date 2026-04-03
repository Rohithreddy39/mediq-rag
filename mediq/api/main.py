"""
MediQ FastAPI Backend
======================
REST API that exposes the full RAG pipeline as HTTP endpoints.

RUN FROM PROJECT ROOT:
    pip install fastapi uvicorn
    python -m mediq.api.main

Then visit http://localhost:8000/docs for the interactive API docs.

ENDPOINTS:
    POST /query     — Ask a question, get a cited answer
    GET  /health    — Check if the system is running
    GET  /stats     — Get chunk count and index stats

INTERVIEW TALKING POINT:
"I wrapped the RAG pipeline in a FastAPI backend with three
endpoints. The /query endpoint handles the full flow — scope
check, retrieval, prompt building, LLM generation, and guardrails
— and returns a structured JSON response with the answer, sources,
confidence level, and any warnings. This makes the system
consumable by any frontend or integration."
"""

import json
import time
import sys
from pathlib import Path
from typing import Optional

import numpy as np

# FastAPI imports — installed separately
try:
    from fastapi import FastAPI, HTTPException
    from fastapi.middleware.cors import CORSMiddleware
    from pydantic import BaseModel, Field
except ImportError:
    print("FastAPI required: pip install fastapi uvicorn")
    sys.exit(1)

from mediq.config import PROCESSED_DIR, OPENAI_API_KEY
from mediq.retrieval.bm25_index import BM25Index
from mediq.retrieval.vector_store import VectorStore
from mediq.retrieval.hybrid_retriever import HybridRetriever
from mediq.generation.prompt_builder import PromptBuilder
from mediq.generation.llm_client import LLMClient
from mediq.generation.guardrails import Guardrails


# ============================================================
# Request / Response Models
# ============================================================

class QueryRequest(BaseModel):
    """What the user sends to the API."""
    question: str = Field(..., min_length=3, max_length=500,
                          description="The healthcare policy question")
    top_k: int = Field(default=5, ge=1, le=10,
                       description="Number of chunks to retrieve")

class SourceInfo(BaseModel):
    """Info about a source document used in the answer."""
    file: str
    page: Optional[int] = None
    type: str = "policy"
    score: float = 0.0

class QueryResponse(BaseModel):
    """What the API returns."""
    answer: str
    sources: list[SourceInfo]
    confidence: str
    warnings: list[str] = []
    has_citations: bool = False
    latency_ms: int = 0


# ============================================================
# Embedding helper (same as qa_demo — no API needed for retrieval)
# ============================================================

def simple_embed(text, dim=384):
    np.random.seed(hash(text.lower().strip()) % (2**32))
    vec = np.random.randn(dim).astype(np.float32)
    for word in text.lower().split()[:dim]:
        vec[hash(word) % dim] += 1.0
    norm = np.linalg.norm(vec)
    return vec / norm if norm > 0 else vec

class SimpleEmbedder:
    def __init__(self, dim=384):
        self.dim = dim
    def embed_texts(self, texts):
        return np.array([simple_embed(t, self.dim) for t in texts], dtype=np.float32)


# ============================================================
# Application setup
# ============================================================

app = FastAPI(
    title="MediQ API",
    description="Healthcare Policy RAG Assistant — ask questions about Medicare coverage, costs, and benefits.",
    version="1.0.0",
)

# Allow Streamlit frontend to connect
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global state — initialized on startup
state = {
    "retriever": None,
    "prompt_builder": None,
    "llm_client": None,
    "guardrails": None,
    "chunk_count": 0,
    "ready": False,
}


@app.on_event("startup")
async def startup():
    """Initialize all components when the server starts."""
    print("\n  MediQ API starting up...")

    chunks_path = PROCESSED_DIR / "chunks.json"
    if not chunks_path.exists():
        print(f"  ERROR: chunks.json not found at {chunks_path}")
        print(f"  Run Phase 1 first: python -m mediq.ingestion.pipeline --skip-embedding")
        return

    with open(chunks_path, "r", encoding="utf-8") as f:
        chunks = json.load(f)
    print(f"  Loaded {len(chunks)} chunks")

    # Build indexes
    dim = 384
    bm25 = BM25Index()
    bm25.build_index(chunks)

    embedded = [{
        "chunk_id": c["chunk_id"], "text": c["text"],
        "metadata": c.get("metadata", {}),
        "embedding": simple_embed(c["text"], dim),
    } for c in chunks]

    vector_store = VectorStore(dimension=dim)
    vector_store.build_index(embedded)

    embedder = SimpleEmbedder(dim)

    state["retriever"] = HybridRetriever(vector_store, bm25, embedder=embedder)
    state["prompt_builder"] = PromptBuilder()
    state["llm_client"] = LLMClient()
    state["guardrails"] = Guardrails()
    state["chunk_count"] = len(chunks)
    state["ready"] = True

    print(f"  MediQ API ready! Serving {len(chunks)} chunks.\n")


# ============================================================
# Endpoints
# ============================================================

@app.get("/health")
async def health_check():
    """Check if the system is running and ready."""
    return {
        "status": "healthy" if state["ready"] else "initializing",
        "chunks_loaded": state["chunk_count"],
        "llm_available": bool(OPENAI_API_KEY),
    }


@app.get("/stats")
async def get_stats():
    """Get system statistics."""
    return {
        "chunk_count": state["chunk_count"],
        "has_openai_key": bool(OPENAI_API_KEY),
        "status": "ready" if state["ready"] else "not ready",
    }


@app.post("/query", response_model=QueryResponse)
async def query(request: QueryRequest):
    """
    Ask a healthcare policy question and get a cited answer.

    The full RAG pipeline runs:
    1. Scope check (guardrails)
    2. Retrieve relevant chunks (hybrid search)
    3. Build augmented prompt
    4. Generate answer (LLM)
    5. Safety checks (guardrails)
    6. Return structured response
    """
    if not state["ready"]:
        raise HTTPException(status_code=503, detail="System not ready")

    start = time.time()

    retriever = state["retriever"]
    prompt_builder = state["prompt_builder"]
    llm_client = state["llm_client"]
    guardrails = state["guardrails"]

    # Step 1: Scope check
    scope = guardrails.check_query(request.question)
    if not scope["in_scope"]:
        return QueryResponse(
            answer=scope["message"],
            sources=[],
            confidence="n/a",
            warnings=["Out of scope"],
            latency_ms=round((time.time() - start) * 1000),
        )

    # Step 2: Retrieve
    sparse_results = retriever.search_sparse_only(
        request.question, top_k=request.top_k
    )
    retrieved = sparse_results

    # Step 3: Build prompt
    messages = prompt_builder.build_prompt(request.question, retrieved)

    # Step 4: Generate
    llm_response = llm_client.generate(messages)

    # Step 5: Guardrails
    check = guardrails.check_response(llm_response["content"], retrieved)
    final_answer = guardrails.format_response(llm_response["content"], check)

    # Step 6: Build response
    sources = []
    for r in retrieved[:request.top_k]:
        meta = r.get("metadata", {})
        sources.append(SourceInfo(
            file=meta.get("source_file", "Unknown"),
            page=meta.get("page_number"),
            type=meta.get("document_type", "unknown"),
            score=round(r.get("score", 0), 4),
        ))

    latency = round((time.time() - start) * 1000)

    return QueryResponse(
        answer=final_answer,
        sources=sources,
        confidence=check["confidence"],
        warnings=check["warnings"],
        has_citations=check["has_citations"],
        latency_ms=latency,
    )


# ============================================================
# Run the server
# ============================================================

if __name__ == "__main__":
    import uvicorn
    print("\n  Starting MediQ API server...")
    print("  API docs: http://localhost:8000/docs")
    print("  Health:   http://localhost:8000/health\n")
    uvicorn.run(app, host="0.0.0.0", port=8000)
