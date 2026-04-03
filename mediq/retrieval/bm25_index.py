"""
MediQ BM25 Index (Sparse Retrieval)
====================================
Keyword-based search using the BM25 scoring algorithm.

HOW BM25 WORKS:
For each query word, BM25 asks two questions:
  1. Does this chunk contain the word? (term frequency)
  2. How rare is this word across ALL chunks? (inverse document frequency)

If "33533" appears in only 2 out of 211 chunks, finding it is a very
strong signal. If "the" appears in every chunk, it's worthless.

WHY WE NEED THIS ALONGSIDE VECTOR SEARCH:
Vector search understands that "heart" and "cardiac" mean the same
thing — great for semantic queries. But it can't distinguish CPT code
33533 from 33534 because they're semantically identical. BM25 matches
the exact string "33533" — no confusion possible.
"""

import re
import math
from typing import Optional


class BM25Index:
    """BM25 keyword search index — implemented from scratch for learning."""

    def __init__(self, k1: float = 1.5, b: float = 0.75):
        """
        k1: How much repeated words matter (1.2-2.0 typical)
        b:  Length normalization (0.75 is the standard default)
        """
        self.k1 = k1
        self.b = b
        self.chunk_ids = []
        self.chunk_texts = {}
        self.chunk_metadata = {}
        self.tokenized_chunks = []
        self.doc_freqs = {}      # word -> how many chunks contain it
        self.avg_doc_len = 0
        self.total_docs = 0

    def build_index(self, chunks: list[dict]):
        """Build the BM25 index from chunk data."""
        self.chunk_ids = []
        self.tokenized_chunks = []
        self.doc_freqs = {}

        for chunk in chunks:
            cid = chunk["chunk_id"]
            text = chunk["text"]
            self.chunk_ids.append(cid)
            self.chunk_texts[cid] = text
            self.chunk_metadata[cid] = chunk.get("metadata", {})

            tokens = self._tokenize(text)
            self.tokenized_chunks.append(tokens)

            # Count document frequency (each word counted once per chunk)
            for token in set(tokens):
                self.doc_freqs[token] = self.doc_freqs.get(token, 0) + 1

        self.total_docs = len(chunks)
        self.avg_doc_len = (
            sum(len(t) for t in self.tokenized_chunks) / self.total_docs
            if self.total_docs > 0 else 0
        )
        print(f"  Built BM25 index: {self.total_docs} chunks, "
              f"{len(self.doc_freqs)} unique terms")

    def search(self, query: str, top_k: int = 5,
               metadata_filter: Optional[dict] = None) -> list[dict]:
        """Search for chunks matching the query keywords."""
        if not self.tokenized_chunks:
            raise RuntimeError("Index not built. Call build_index() first.")

        query_tokens = self._tokenize(query)
        if not query_tokens:
            return []

        scores = []
        for i, doc_tokens in enumerate(self.tokenized_chunks):
            cid = self.chunk_ids[i]
            meta = self.chunk_metadata.get(cid, {})
            if metadata_filter and not self._matches(meta, metadata_filter):
                continue
            score = self._score(query_tokens, doc_tokens)
            if score > 0:
                scores.append((i, score))

        scores.sort(key=lambda x: x[1], reverse=True)

        results = []
        for idx, score in scores[:top_k]:
            cid = self.chunk_ids[idx]
            results.append({
                "chunk_id": cid, "text": self.chunk_texts.get(cid, ""),
                "score": score, "metadata": self.chunk_metadata.get(cid, {}),
                "source": "sparse",
            })
        return results

    def _score(self, query_tokens, doc_tokens):
        """
        BM25 score for one chunk against the query.

        For each query word found in the chunk:
          IDF × (term_freq × (k1+1)) / (term_freq + k1 × (1 - b + b × doc_len/avg_len))

        IDF = how rare the word is (rare = high score)
        The denominator provides "saturation" — the 3rd occurrence
        matters less than the 1st.
        """
        score = 0.0
        doc_len = len(doc_tokens)
        term_freqs = {}
        for t in doc_tokens:
            term_freqs[t] = term_freqs.get(t, 0) + 1

        for term in query_tokens:
            if term not in term_freqs:
                continue
            tf = term_freqs[term]
            df = self.doc_freqs.get(term, 0)
            idf = math.log((self.total_docs - df + 0.5) / (df + 0.5) + 1)
            numerator = tf * (self.k1 + 1)
            denominator = tf + self.k1 * (1 - self.b + self.b * doc_len / self.avg_doc_len)
            score += idf * (numerator / denominator)
        return score

    def _tokenize(self, text):
        """Convert text to searchable tokens. Preserves codes like I25.10."""
        text = text.lower()
        tokens = re.findall(r'[a-z0-9]+(?:\.[a-z0-9]+)*', text)
        return [t for t in tokens if len(t) >= 2 or '.' in t]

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
