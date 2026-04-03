"""
MediQ Ingestion Pipeline
=========================
Orchestrates: PDF -> Parse -> Chunk -> Tag Metadata -> Embed -> Save

RUN FROM PROJECT ROOT (mediq_project/):
    python -m mediq.ingestion.pipeline --skip-embedding
"""

import json
import argparse
from pathlib import Path
import numpy as np
from mediq.config import RAW_PDF_DIR, PROCESSED_DIR
from mediq.ingestion.pdf_parser import PDFParser
from mediq.ingestion.chunker import TextChunker, Chunk
from mediq.ingestion.metadata_tagger import MetadataTagger


class IngestionPipeline:
    def __init__(self, chunk_size=400, chunk_overlap=50, skip_embedding=False):
        self.parser = PDFParser()
        self.chunker = TextChunker(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        self.tagger = MetadataTagger()
        self.skip_embedding = skip_embedding
        self.embedder = None
        if not skip_embedding:
            try:
                from mediq.ingestion.embedder import Embedder
                self.embedder = Embedder()
            except Exception as e:
                print(f"Embedding disabled: {e}")
                self.skip_embedding = True

    def run(self, pdf_dir=RAW_PDF_DIR, output_dir=PROCESSED_DIR):
        pdf_dir = Path(pdf_dir)
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        print("\n" + "=" * 55)
        print("  MediQ Ingestion Pipeline")
        print("=" * 55)

        # Stage 1: Parse
        print(f"\n[1/4] Parsing PDFs from: {pdf_dir}")
        documents = self.parser.parse_directory(pdf_dir)
        if not documents:
            print(f"\nNo PDF files found in: {pdf_dir}")
            print(f"Make sure your PDFs are in this exact folder.")
            return []
        print(f"  Total: {len(documents)} documents parsed")

        # Stage 2: Chunk + classify
        print(f"\n[2/4] Chunking documents...")
        all_chunks = []
        for doc in documents:
            doc.document_type = self.tagger.classify_document(doc.full_text, doc.source_file)
            chunks = self.chunker.chunk_document(doc)
            print(f"  {doc.source_file}: {len(chunks)} chunks (type: {doc.document_type})")
            all_chunks.extend(chunks)

        # Stage 3: Enrich metadata
        print(f"\n[3/4] Enriching metadata for {len(all_chunks)} chunks...")
        for doc in documents:
            doc_chunks = [c for c in all_chunks if c.metadata.get("source_file") == doc.source_file]
            self.tagger.enrich_chunks(doc_chunks, doc.document_type)
        criteria = sum(1 for c in all_chunks if c.metadata.get("has_criteria"))
        numbers = sum(1 for c in all_chunks if c.metadata.get("has_numbers"))
        codes = sum(1 for c in all_chunks if c.metadata.get("has_codes"))
        print(f"  With criteria: {criteria}, numbers: {numbers}, codes: {codes}")

        # Stage 4: Embed
        embedded_data = None
        if not self.skip_embedding and self.embedder:
            print(f"\n[4/4] Generating embeddings...")
            embedded_data = self.embedder.embed_chunks(all_chunks)
        else:
            print(f"\n[4/4] Embedding: skipped (use without --skip-embedding when ready)")

        # Save
        self._save_chunks(all_chunks, output_dir)
        if embedded_data:
            self._save_embeddings(embedded_data, output_dir)

        # Summary
        self._print_summary(documents, all_chunks)
        return all_chunks

    def _save_chunks(self, chunks, output_dir):
        path = Path(output_dir) / "chunks.json"
        data = [{"chunk_id": c.chunk_id, "text": c.text, "token_count": c.token_count,
                 "content_hash": c.content_hash, "metadata": c.metadata} for c in chunks]
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        print(f"\n  Chunks saved to: {path}")

    def _save_embeddings(self, embedded_data, output_dir):
        output_dir = Path(output_dir)
        vectors = np.array([d["embedding"] for d in embedded_data], dtype=np.float32)
        np.save(output_dir / "embeddings.npy", vectors)
        id_map = {d["chunk_id"]: i for i, d in enumerate(embedded_data)}
        with open(output_dir / "embedding_id_map.json", "w") as f:
            json.dump(id_map, f, indent=2)
        print(f"  Embeddings saved: {vectors.shape}")

    def _print_summary(self, documents, chunks):
        print("\n" + "=" * 55)
        print("  Pipeline Summary")
        print("=" * 55)
        print(f"  Documents:       {len(documents)}")
        print(f"  Total chunks:    {len(chunks)}")
        if chunks:
            tokens = [c.token_count for c in chunks]
            print(f"  Avg tokens:      {sum(tokens) / len(tokens):.0f}")
            print(f"  Min/Max tokens:  {min(tokens)} / {max(tokens)}")
            types = {}
            for c in chunks:
                t = c.metadata.get("document_type", "unknown")
                types[t] = types.get(t, 0) + 1
            for t, count in sorted(types.items()):
                print(f"  Type '{t}':     {count} chunks")
        print(f"\n  Output folder: {PROCESSED_DIR}")
        print()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="MediQ Ingestion Pipeline")
    parser.add_argument("--pdf-dir", default=str(RAW_PDF_DIR))
    parser.add_argument("--output", default=str(PROCESSED_DIR))
    parser.add_argument("--chunk-size", type=int, default=400)
    parser.add_argument("--chunk-overlap", type=int, default=50)
    parser.add_argument("--skip-embedding", action="store_true")
    args = parser.parse_args()

    pipeline = IngestionPipeline(
        chunk_size=args.chunk_size, chunk_overlap=args.chunk_overlap,
        skip_embedding=args.skip_embedding,
    )
    pipeline.run(pdf_dir=args.pdf_dir, output_dir=args.output)
