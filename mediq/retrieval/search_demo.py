"""
MediQ Search Demo
==================
Interactive demo that builds indexes from your chunks.json and lets
you test dense, sparse, and hybrid retrieval side by side.

RUN FROM PROJECT ROOT (mediq_project/):
    python -m mediq.retrieval.search_demo

This loads the chunks you created in Phase 1, builds both search
indexes, and drops you into an interactive loop where you can type
queries and see results from all three methods.

NOTE: If you don't have an OpenAI API key, this demo uses a simple
local embedding approach so you can still test the retrieval logic.
The quality won't match production embeddings, but the comparison
between dense/sparse/hybrid will still be instructive.
"""

import json
import sys
from pathlib import Path

import numpy as np
from mediq.config import PROCESSED_DIR, OPENAI_API_KEY
from mediq.retrieval.vector_store import VectorStore
from mediq.retrieval.bm25_index import BM25Index
from mediq.retrieval.hybrid_retriever import HybridRetriever


def load_chunks(chunks_path: Path) -> list[dict]:
    """Load chunks from the Phase 1 output."""
    with open(chunks_path, "r", encoding="utf-8") as f:
        return json.load(f)


def simple_embed(text: str, dim: int = 384) -> np.ndarray:
    """
    A dead-simple embedding function for testing WITHOUT an API key.

    HOW IT WORKS: Creates a vector based on character/word statistics
    of the text. This is NOT a real semantic embedding — it won't
    understand that "heart" and "cardiac" are related. But it's
    enough to test the retrieval pipeline end-to-end.

    For real semantic search, set your OPENAI_API_KEY in .env and
    run the pipeline without --skip-embedding.
    """
    np.random.seed(hash(text.lower().strip()) % (2**32))
    vec = np.random.randn(dim).astype(np.float32)
    # Add some signal based on word content
    words = text.lower().split()
    for i, word in enumerate(words[:dim]):
        idx = hash(word) % dim
        vec[idx] += 1.0
    # Normalize
    norm = np.linalg.norm(vec)
    if norm > 0:
        vec = vec / norm
    return vec


def batch_embed(texts: list[str], dim: int = 384) -> np.ndarray:
    """Embed multiple texts."""
    return np.array([simple_embed(t, dim) for t in texts], dtype=np.float32)


class SimpleEmbedder:
    """Wrapper to make simple_embed work with HybridRetriever."""
    def __init__(self, dim=384):
        self.dim = dim
    def embed_texts(self, texts):
        return batch_embed(texts, self.dim)


def build_indexes(chunks: list[dict], use_openai: bool = False):
    """Build both vector store and BM25 index from chunks."""
    dim = 384  # Local embedding dimension

    print("\n[1/3] Building BM25 (keyword) index...")
    bm25 = BM25Index()
    bm25.build_index(chunks)

    print("\n[2/3] Generating embeddings for vector store...")
    if use_openai:
        from mediq.ingestion.embedder import Embedder
        embedder = Embedder()
        embedded = embedder.embed_chunks(
            # Convert dicts back to minimal chunk-like objects
            [type('C', (), {"chunk_id": c["chunk_id"], "text": c["text"],
                            "metadata": c.get("metadata", {}), "content_hash": c.get("content_hash", c["chunk_id"]),
                            "token_count": c.get("token_count", 0)})() for c in chunks]
        )
        dim = len(embedded[0]["embedding"])
    else:
        print("  Using local embeddings (no API key). For better quality,")
        print("  set OPENAI_API_KEY in .env and rerun.")
        embedded = []
        for c in chunks:
            embedded.append({
                "chunk_id": c["chunk_id"],
                "text": c["text"],
                "metadata": c.get("metadata", {}),
                "embedding": simple_embed(c["text"], dim),
            })
        print(f"  Embedded {len(embedded)} chunks ({dim}D vectors)")

    print("\n[3/3] Building FAISS (vector) index...")
    vector_store = VectorStore(dimension=dim)
    vector_store.build_index(embedded)

    embedder = SimpleEmbedder(dim) if not use_openai else embedder
    hybrid = HybridRetriever(vector_store, bm25, embedder=embedder)

    return vector_store, bm25, hybrid


def display_results(results: list[dict], method_name: str, max_text: int = 150):
    """Pretty-print search results."""
    print(f"\n  {'─' * 60}")
    print(f"  {method_name} — top {len(results)} results")
    print(f"  {'─' * 60}")

    if not results:
        print("  No results found.")
        return

    for i, r in enumerate(results, 1):
        score = r['score']
        source = r['metadata'].get('source_file', '?')
        page = r['metadata'].get('page_number', '?')
        text_preview = r['text'][:max_text].replace('\n', ' ')

        print(f"\n  #{i}  score: {score:.4f}  |  {source} (p.{page})")

        # Show debug info if available (hybrid mode)
        if "dense_rank" in r:
            dr = r.get('dense_rank', '-')
            sr = r.get('sparse_rank', '-')
            print(f"      dense_rank: {dr}  |  sparse_rank: {sr}")

        print(f"      {text_preview}...")


def interactive_search(hybrid: HybridRetriever):
    """Interactive search loop."""
    print("\n" + "=" * 60)
    print("  MediQ Interactive Search")
    print("=" * 60)
    print("\n  Type a question to search your healthcare documents.")
    print("  Commands:")
    print("    /compare  — show all 3 methods side by side")
    print("    /sparse   — show only keyword (BM25) results")
    print("    /dense    — show only semantic (vector) results")
    print("    /quit     — exit")
    print()

    mode = "hybrid"  # Default search mode

    while True:
        try:
            query = input("  Query> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n  Goodbye!")
            break

        if not query:
            continue
        if query.lower() in ("/quit", "/exit", "/q"):
            print("  Goodbye!")
            break

        if query.lower() == "/compare":
            mode = "compare"
            print("  Mode: compare (showing all 3 methods)")
            continue
        elif query.lower() == "/sparse":
            mode = "sparse"
            print("  Mode: sparse (BM25 keyword search only)")
            continue
        elif query.lower() == "/dense":
            mode = "dense"
            print("  Mode: dense (vector semantic search only)")
            continue
        elif query.lower() == "/hybrid":
            mode = "hybrid"
            print("  Mode: hybrid (default)")
            continue

        if query.startswith("/"):
            print("  Unknown command. Try /compare, /sparse, /dense, /hybrid, /quit")
            continue

        # Run search
        if mode == "compare":
            comparison = hybrid.compare_methods(query, top_k=3)
            display_results(comparison["dense"], "DENSE (semantic)")
            display_results(comparison["sparse"], "SPARSE (keyword/BM25)")
            display_results(comparison["hybrid"], "HYBRID (fused)")
        elif mode == "sparse":
            results = hybrid.search_sparse_only(query, top_k=5)
            display_results(results, "SPARSE (keyword/BM25)")
        elif mode == "dense":
            results = hybrid.search_dense_only(query, top_k=5)
            display_results(results, "DENSE (semantic)")
        else:
            results = hybrid.search(query, top_k=5, return_debug=True)
            display_results(results, "HYBRID")


def main():
    chunks_path = PROCESSED_DIR / "chunks.json"
    if not chunks_path.exists():
        print(f"\nchunks.json not found at: {chunks_path}")
        print("Run Phase 1 first: python -m mediq.ingestion.pipeline --skip-embedding")
        sys.exit(1)

    print("\nLoading chunks...")
    chunks = load_chunks(chunks_path)
    print(f"  Loaded {len(chunks)} chunks")

    use_openai = bool(OPENAI_API_KEY)
    vector_store, bm25, hybrid = build_indexes(chunks, use_openai=use_openai)

    interactive_search(hybrid)


if __name__ == "__main__":
    main()
