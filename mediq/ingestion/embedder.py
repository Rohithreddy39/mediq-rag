"""
MediQ Embedder
==============
Converts text chunks into numerical vectors for similarity search.
"""

import time
import hashlib
from pathlib import Path
from typing import Optional
import numpy as np
from tqdm import tqdm
from mediq.config import (
    OPENAI_API_KEY, EMBEDDING_MODEL,
    EMBEDDING_BATCH_SIZE, EMBEDDING_DIMENSION, PROCESSED_DIR,
)
from mediq.ingestion.chunker import Chunk


class Embedder:
    def __init__(self, model=EMBEDDING_MODEL, batch_size=EMBEDDING_BATCH_SIZE,
                 cache_dir=None, use_local=False):
        self.model = model
        self.batch_size = batch_size
        self.cache_dir = cache_dir or PROCESSED_DIR / "embedding_cache"
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        if use_local or not OPENAI_API_KEY:
            self.backend = "local"
            self._init_local()
        else:
            self.backend = "openai"
            self._init_openai()

    def _init_openai(self):
        from openai import OpenAI
        self.client = OpenAI(api_key=OPENAI_API_KEY)

    def _init_local(self):
        try:
            from sentence_transformers import SentenceTransformer
            self.model = "all-MiniLM-L6-v2"
            self.local_model = SentenceTransformer(self.model)
        except ImportError:
            raise RuntimeError("No OpenAI key and sentence-transformers not installed.")

    def embed_texts(self, texts):
        if self.backend == "openai":
            return self._embed_openai(texts)
        return self._embed_local(texts)

    def embed_chunks(self, chunks, use_cache=True):
        results, to_embed_texts, to_embed_indices = [], [], []
        for i, chunk in enumerate(chunks):
            if use_cache:
                cached = self._load_cache(chunk.content_hash)
                if cached is not None:
                    results.append({"chunk_id": chunk.chunk_id, "text": chunk.text,
                                    "metadata": chunk.metadata, "embedding": cached})
                    continue
            to_embed_texts.append(chunk.text)
            to_embed_indices.append(i)
        if to_embed_texts:
            vectors = self.embed_texts(to_embed_texts)
            for j, idx in enumerate(to_embed_indices):
                chunk = chunks[idx]
                if use_cache:
                    self._save_cache(chunk.content_hash, vectors[j])
                results.append({"chunk_id": chunk.chunk_id, "text": chunk.text,
                                "metadata": chunk.metadata, "embedding": vectors[j]})
        id_order = {c.chunk_id: i for i, c in enumerate(chunks)}
        results.sort(key=lambda r: id_order.get(r["chunk_id"], 0))
        return results

    def _embed_openai(self, texts):
        all_emb = []
        for i in tqdm(range(0, len(texts), self.batch_size), desc="Embedding"):
            batch = texts[i:i + self.batch_size]
            for attempt in range(3):
                try:
                    resp = self.client.embeddings.create(model=self.model, input=batch)
                    all_emb.extend([item.embedding for item in resp.data])
                    break
                except Exception:
                    if attempt < 2: time.sleep(2 ** attempt)
                    else: raise
        return np.array(all_emb, dtype=np.float32)

    def _embed_local(self, texts):
        return np.array(self.local_model.encode(texts, show_progress_bar=True,
                        normalize_embeddings=True), dtype=np.float32)

    def _cache_path(self, h):
        return self.cache_dir / f"{h}.npy"

    def _save_cache(self, h, emb):
        np.save(self._cache_path(h), emb)

    def _load_cache(self, h):
        p = self._cache_path(h)
        return np.load(p) if p.exists() else None
