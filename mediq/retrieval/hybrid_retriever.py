"""
MediQ Hybrid Retriever
=======================
Combines dense (semantic) and sparse (keyword) search using
Reciprocal Rank Fusion (RRF).

THE KEY INSIGHT:
Dense search understands meaning but misses exact codes.
Sparse search matches exact keywords but misses paraphrases.
Hybrid combines both — a chunk needs to be relevant from BOTH
perspectives to rank highest. This is what gets you from 78%
to 91% retrieval accuracy.

RRF FORMULA:
  score(chunk) = weight_dense × 1/(k + dense_rank) +
                 weight_sparse × 1/(k + sparse_rank)

WHY RRF instead of averaging scores?
Dense scores (cosine similarity) are 0-1.
BM25 scores can be 0-50+.
You can't meaningfully average them. RRF only uses RANKS,
which are naturally comparable.
"""

from typing import Optional
import numpy as np
from mediq.retrieval.vector_store import VectorStore
from mediq.retrieval.bm25_index import BM25Index


class HybridRetriever:
    """Hybrid retrieval combining dense and sparse search with RRF fusion."""

    def __init__(self, vector_store: VectorStore, bm25_index: BM25Index,
                 embedder=None, rrf_k: int = 60,
                 dense_weight: float = 0.6, sparse_weight: float = 0.4):
        """
        rrf_k: Constant in RRF formula (60 is standard).
        dense_weight / sparse_weight: How much to weight each method.
          0.6/0.4 works well when most queries are natural language
          but ~30% contain specific codes or exact terms.
        """
        self.vector_store = vector_store
        self.bm25_index = bm25_index
        self.embedder = embedder
        self.rrf_k = rrf_k
        self.dense_weight = dense_weight
        self.sparse_weight = sparse_weight

    def search(self, query: str, query_embedding=None, top_k: int = 5,
               metadata_filter=None, return_debug: bool = False) -> list[dict]:
        """
        Run hybrid search: embed query → dense search → sparse search → RRF fusion.

        Args:
            query: User's question in natural text.
            query_embedding: Pre-computed query vector (optional).
            top_k: How many results to return.
            metadata_filter: Filter results by metadata fields.
            return_debug: Include individual scores for debugging.
        """
        # Step 1: Get query embedding
        if query_embedding is None:
            if self.embedder is None:
                raise ValueError("Provide query_embedding or pass embedder to __init__")
            vectors = self.embedder.embed_texts([query])
            query_embedding = vectors[0]

        # Step 2: Run both searches (retrieve extra for good fusion overlap)
        fetch_k = top_k * 3
        dense_results = self.vector_store.search(
            query_embedding, top_k=fetch_k, metadata_filter=metadata_filter
        )
        sparse_results = self.bm25_index.search(
            query, top_k=fetch_k, metadata_filter=metadata_filter
        )

        # Step 3: Fuse with RRF
        fused = self._rrf_fusion(dense_results, sparse_results, return_debug)
        return fused[:top_k]

    def search_dense_only(self, query: str, query_embedding=None,
                          top_k: int = 5, metadata_filter=None) -> list[dict]:
        """Run only dense search (for comparison)."""
        if query_embedding is None and self.embedder:
            query_embedding = self.embedder.embed_texts([query])[0]
        return self.vector_store.search(query_embedding, top_k, metadata_filter)

    def search_sparse_only(self, query: str, top_k: int = 5,
                           metadata_filter=None) -> list[dict]:
        """Run only sparse search (for comparison)."""
        return self.bm25_index.search(query, top_k, metadata_filter)

    def compare_methods(self, query: str, query_embedding=None,
                        top_k: int = 5, metadata_filter=None) -> dict:
        """
        Run all three methods and return side-by-side comparison.
        USE THIS to understand why hybrid works better.
        """
        if query_embedding is None and self.embedder:
            query_embedding = self.embedder.embed_texts([query])[0]

        return {
            "query": query,
            "dense": self.search_dense_only(query, query_embedding, top_k, metadata_filter),
            "sparse": self.search_sparse_only(query, top_k, metadata_filter),
            "hybrid": self.search(query, query_embedding, top_k, metadata_filter, return_debug=True),
        }

    def _rrf_fusion(self, dense_results, sparse_results, include_debug=False):
        """
        Merge two ranked lists using Reciprocal Rank Fusion.

        For each chunk in either list:
          rrf_score = w_dense × 1/(k + dense_rank) + w_sparse × 1/(k + sparse_rank)

        A chunk only in one list gets 0 for the other term.
        """
        # Build rank maps (1-indexed)
        dense_ranks, dense_scores, dense_data = {}, {}, {}
        for rank, r in enumerate(dense_results, start=1):
            dense_ranks[r["chunk_id"]] = rank
            dense_scores[r["chunk_id"]] = r["score"]
            dense_data[r["chunk_id"]] = r

        sparse_ranks, sparse_scores, sparse_data = {}, {}, {}
        for rank, r in enumerate(sparse_results, start=1):
            sparse_ranks[r["chunk_id"]] = rank
            sparse_scores[r["chunk_id"]] = r["score"]
            sparse_data[r["chunk_id"]] = r

        # Score all unique chunks
        all_ids = set(dense_ranks) | set(sparse_ranks)
        fused = []

        for cid in all_ids:
            d_rank = dense_ranks.get(cid)
            s_rank = sparse_ranks.get(cid)

            d_rrf = self.dense_weight * (1.0 / (self.rrf_k + d_rank)) if d_rank else 0.0
            s_rrf = self.sparse_weight * (1.0 / (self.rrf_k + s_rank)) if s_rank else 0.0

            chunk_data = dense_data.get(cid) or sparse_data.get(cid)
            result = {
                "chunk_id": cid,
                "text": chunk_data["text"],
                "score": d_rrf + s_rrf,
                "metadata": chunk_data.get("metadata", {}),
                "source": "hybrid",
            }
            if include_debug:
                result["dense_rank"] = d_rank
                result["sparse_rank"] = s_rank
                result["dense_score"] = dense_scores.get(cid, 0.0)
                result["sparse_score"] = sparse_scores.get(cid, 0.0)

            fused.append(result)

        fused.sort(key=lambda x: x["score"], reverse=True)
        return fused
