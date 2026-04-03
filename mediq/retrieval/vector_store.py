"""
MediQ Vector Store (Dense Retrieval)
====================================
Stores chunk embeddings in a FAISS index for fast similarity search.

HOW IT WORKS:
Each chunk is represented as a vector of 1536 numbers (its embedding).
When a user asks a question, we embed the question into the same
1536-number space, then find which chunk vectors are closest to the
query vector. "Closest" means highest cosine similarity — the vectors
point in the most similar direction.

FAISS (Facebook AI Similarity Search) makes this fast. Without it,
you'd compare the query against all chunks one by one. FAISS builds
a spatial index that finds nearest neighbors in milliseconds, even
with millions of vectors.
"""

import json
from pathlib import Path
from typing import Optional
import numpy as np
from mediq.config import PROCESSED_DIR, EMBEDDING_DIMENSION


class VectorStore:
    """FAISS-based vector store for dense (semantic) retrieval."""

    def __init__(self, dimension: int = EMBEDDING_DIMENSION):
        try:
            import faiss
            self.faiss = faiss
        except ImportError:
            raise ImportError("FAISS required: pip install faiss-cpu")

        self.dimension = dimension
        self.index = None
        self.chunk_ids = []
        self.chunk_texts = {}
        self.chunk_metadata = {}

    def build_index(self, embedded_chunks: list[dict]):
        """
        Build the FAISS index from pre-computed embeddings.

        We normalize all vectors so that dot product = cosine similarity.
        This is a standard trick: on unit-length vectors, the inner
        product equals cosine similarity, and FAISS's IndexFlatIP
        (Inner Product) gives us exact cosine search.
        """
        if not embedded_chunks:
            raise ValueError("No chunks to index")

        vectors = np.array(
            [c["embedding"] for c in embedded_chunks], dtype=np.float32
        )

        # Normalize so dot product = cosine similarity
        self.faiss.normalize_L2(vectors)

        # IndexFlatIP = exact search using inner product
        # "Flat" = no approximation (fine for <100K chunks)
        self.index = self.faiss.IndexFlatIP(self.dimension)
        self.index.add(vectors)

        self.chunk_ids = []
        for c in embedded_chunks:
            cid = c["chunk_id"]
            self.chunk_ids.append(cid)
            self.chunk_texts[cid] = c["text"]
            self.chunk_metadata[cid] = c.get("metadata", {})

        print(f"  Built FAISS index: {self.index.ntotal} vectors ({self.dimension}D)")

    def search(self, query_embedding: np.ndarray, top_k: int = 5,
               metadata_filter: Optional[dict] = None) -> list[dict]:
        """
        Find the most similar chunks to a query vector.

        Returns list of dicts with: chunk_id, text, score, metadata, source
        """
        if self.index is None:
            raise RuntimeError("Index not built. Call build_index() first.")

        query = query_embedding.reshape(1, -1).astype(np.float32)
        self.faiss.normalize_L2(query)

        # Retrieve extra if filtering (some will be filtered out)
        search_k = top_k * 3 if metadata_filter else top_k
        scores, indices = self.index.search(query, search_k)

        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx == -1:
                continue
            cid = self.chunk_ids[idx]
            meta = self.chunk_metadata.get(cid, {})
            if metadata_filter and not self._matches(meta, metadata_filter):
                continue
            results.append({
                "chunk_id": cid, "text": self.chunk_texts.get(cid, ""),
                "score": float(score), "metadata": meta, "source": "dense",
            })
            if len(results) >= top_k:
                break
        return results

    def _matches(self, metadata, filters):
        for k, v in filters.items():
            if k not in metadata:
                return False
            if isinstance(v, list):
                if metadata[k] not in v:
                    return False
            elif metadata[k] != v:
                return False
        return True

    def save(self, directory=PROCESSED_DIR):
        directory = Path(directory)
        self.faiss.write_index(self.index, str(directory / "faiss_index.bin"))
        with open(directory / "vector_store_mappings.json", "w") as f:
            json.dump({"chunk_ids": self.chunk_ids, "chunk_texts": self.chunk_texts,
                        "chunk_metadata": self.chunk_metadata}, f, indent=2)
        print(f"  Vector store saved to {directory}")

    def load(self, directory=PROCESSED_DIR):
        directory = Path(directory)
        self.index = self.faiss.read_index(str(directory / "faiss_index.bin"))
        with open(directory / "vector_store_mappings.json") as f:
            m = json.load(f)
        self.chunk_ids = m["chunk_ids"]
        self.chunk_texts = m["chunk_texts"]
        self.chunk_metadata = m["chunk_metadata"]
        print(f"  Loaded vector store: {self.index.ntotal} vectors")
