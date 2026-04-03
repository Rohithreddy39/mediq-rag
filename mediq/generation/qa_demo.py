"""
MediQ Q&A Demo
===============
End-to-end demo: ask a question, get a cited answer from your documents.

This connects ALL three phases:
  Phase 1 (Ingestion) → chunks.json
  Phase 2 (Retrieval)  → finds relevant chunks
  Phase 3 (Generation) → builds prompt, calls LLM, applies guardrails

RUN FROM PROJECT ROOT:
    python -m mediq.generation.qa_demo

Without an OpenAI key, this uses:
  - Local mock embeddings for retrieval (BM25 keyword search still works great)
  - Mock LLM that formats retrieved chunks into a readable answer
  
With an OpenAI key, this uses:
  - Real embeddings for semantic search
  - GPT-4o-mini for answer generation with citations
"""

import json
import sys
from pathlib import Path

import numpy as np
from mediq.config import PROCESSED_DIR, OPENAI_API_KEY
from mediq.retrieval.bm25_index import BM25Index
from mediq.retrieval.vector_store import VectorStore
from mediq.retrieval.hybrid_retriever import HybridRetriever
from mediq.generation.prompt_builder import PromptBuilder
from mediq.generation.llm_client import LLMClient
from mediq.generation.guardrails import Guardrails


def simple_embed(text, dim=384):
    """Simple hash-based embedding for testing without API key."""
    np.random.seed(hash(text.lower().strip()) % (2**32))
    vec = np.random.randn(dim).astype(np.float32)
    words = text.lower().split()
    for word in words[:dim]:
        vec[hash(word) % dim] += 1.0
    norm = np.linalg.norm(vec)
    return vec / norm if norm > 0 else vec


class SimpleEmbedder:
    def __init__(self, dim=384):
        self.dim = dim
    def embed_texts(self, texts):
        return np.array([simple_embed(t, self.dim) for t in texts], dtype=np.float32)


class MediQAssistant:
    """
    The complete MediQ assistant — connects retrieval to generation.

    This is the class you'd use in a FastAPI endpoint or Streamlit app.
    It encapsulates the entire flow:
      query → scope check → retrieve → build prompt → generate → guardrails → answer
    """

    def __init__(self):
        print("\n" + "=" * 55)
        print("  MediQ Healthcare Policy Assistant")
        print("=" * 55)

        # Load chunks
        chunks_path = PROCESSED_DIR / "chunks.json"
        if not chunks_path.exists():
            print(f"\nchunks.json not found at: {chunks_path}")
            print("Run Phase 1 first: python -m mediq.ingestion.pipeline --skip-embedding")
            sys.exit(1)

        print("\n  Loading components...")
        with open(chunks_path, "r", encoding="utf-8") as f:
            self.chunks = json.load(f)
        print(f"  Loaded {len(self.chunks)} chunks")

        # Build retrieval indexes
        dim = 384
        print("\n  Building search indexes...")
        self.bm25 = BM25Index()
        self.bm25.build_index(self.chunks)

        embedded = [{
            "chunk_id": c["chunk_id"], "text": c["text"],
            "metadata": c.get("metadata", {}),
            "embedding": simple_embed(c["text"], dim),
        } for c in self.chunks]

        self.vector_store = VectorStore(dimension=dim)
        self.vector_store.build_index(embedded)

        self.embedder = SimpleEmbedder(dim)
        self.retriever = HybridRetriever(
            self.vector_store, self.bm25, embedder=self.embedder
        )

        # Initialize generation components
        print("\n  Setting up generation...")
        self.prompt_builder = PromptBuilder()
        self.llm_client = LLMClient()
        self.guardrails = Guardrails()

        print("\n  Ready!\n")

    def ask(self, question: str, top_k: int = 5, show_debug: bool = False) -> dict:
        """
        Ask a question and get a cited answer.

        THE COMPLETE FLOW:
        1. Scope check — is this a healthcare question?
        2. Retrieve — find the most relevant chunks
        3. Build prompt — inject chunks into LLM prompt
        4. Generate — call LLM for an answer
        5. Guardrails — check response safety
        6. Format — add warnings and disclaimer

        Returns dict with: answer, sources, confidence, warnings
        """
        # Step 1: Scope check
        scope = self.guardrails.check_query(question)
        if not scope["in_scope"]:
            return {
                "answer": scope["message"],
                "sources": [],
                "confidence": "n/a",
                "warnings": ["Out of scope"],
            }

        # Step 2: Retrieve relevant chunks
        # Use sparse (BM25) as primary since mock embeddings are weak
        sparse_results = self.retriever.search_sparse_only(question, top_k=top_k)
        hybrid_results = self.retriever.search(question, top_k=top_k)

        # Use whichever got better results
        # (with mock embeddings, sparse usually wins)
        if sparse_results and hybrid_results:
            best_sparse = sparse_results[0]["score"] if sparse_results else 0
            best_hybrid = hybrid_results[0]["score"] if hybrid_results else 0
            # BM25 scores are much higher than RRF scores, so use sparse
            # results if they look good
            retrieved = sparse_results if best_sparse > 5 else hybrid_results
        else:
            retrieved = sparse_results or hybrid_results

        if show_debug:
            print(f"\n  Retrieved {len(retrieved)} chunks:")
            for i, r in enumerate(retrieved[:3], 1):
                src = r['metadata'].get('source_file', '?')
                pg = r['metadata'].get('page_number', '?')
                print(f"    #{i} [{src}, p.{pg}] score={r['score']:.4f}")
                print(f"        {r['text'][:100]}...")

        # Step 3: Build the augmented prompt
        messages = self.prompt_builder.build_prompt(question, retrieved)

        if show_debug:
            prompt_text = self.prompt_builder.build_prompt_text(question, retrieved)
            total_chars = len(prompt_text)
            print(f"\n  Prompt: {total_chars} chars, {len(retrieved)} context chunks")

        # Step 4: Generate answer
        llm_response = self.llm_client.generate(messages)

        if show_debug:
            print(f"  LLM: {llm_response['model']}, "
                  f"{llm_response['latency_ms']}ms, "
                  f"mock={llm_response['mock']}")

        # Step 5: Run guardrails
        check = self.guardrails.check_response(
            llm_response["content"], retrieved
        )

        # Step 6: Format final response
        final_answer = self.guardrails.format_response(
            llm_response["content"], check
        )

        # Build sources list
        sources = []
        for r in retrieved[:top_k]:
            meta = r.get("metadata", {})
            sources.append({
                "file": meta.get("source_file", "Unknown"),
                "page": meta.get("page_number", "?"),
                "type": meta.get("document_type", "unknown"),
                "score": r.get("score", 0),
            })

        return {
            "answer": final_answer,
            "sources": sources,
            "confidence": check["confidence"],
            "warnings": check["warnings"],
            "has_citations": check["has_citations"],
            "mock": llm_response["mock"],
        }


def interactive_qa(assistant: MediQAssistant):
    """Interactive Q&A loop."""
    print("  Ask any question about Medicare coverage, costs, or benefits.")
    print("  Type /debug to toggle debug mode (shows retrieval details).")
    print("  Type /quit to exit.\n")

    debug = False

    while True:
        try:
            question = input("  You> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n  Goodbye!")
            break

        if not question:
            continue
        if question.lower() in ("/quit", "/exit", "/q"):
            print("  Goodbye!")
            break
        if question.lower() == "/debug":
            debug = not debug
            print(f"  Debug mode: {'ON' if debug else 'OFF'}")
            continue

        # Ask the question
        result = assistant.ask(question, show_debug=debug)

        # Display the answer
        print(f"\n  {'─' * 55}")
        print(f"  Confidence: {result['confidence']}")
        if result.get('mock',False):
            print(f"  (Mock mode — set OPENAI_API_KEY for real LLM answers)")
        print(f"  {'─' * 55}\n")
        print(f"  {result['answer']}\n")

        # Show sources
        if result["sources"]:
            print(f"  Sources used:")
            for s in result["sources"][:3]:
                print(f"    - {s['file']}, page {s['page']} ({s['type']})")
        print()


def main():
    assistant = MediQAssistant()
    interactive_qa(assistant)


if __name__ == "__main__":
    main()
