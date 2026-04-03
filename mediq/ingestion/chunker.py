"""
MediQ Text Chunker
==================
Splits parsed documents into retrieval-optimized chunks.
"""

import hashlib
from dataclasses import dataclass, field
import tiktoken
from mediq.config import CHUNK_SIZE, CHUNK_OVERLAP, SEPARATORS
from mediq.ingestion.pdf_parser import ParsedDocument


@dataclass
class Chunk:
    chunk_id: str
    text: str
    token_count: int
    metadata: dict = field(default_factory=dict)

    @property
    def content_hash(self) -> str:
        return hashlib.sha256(self.text.encode()).hexdigest()[:16]


class TextChunker:
    def __init__(self, chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP,
                 separators=None, encoding_name="cl100k_base"):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.separators = separators or SEPARATORS
        self.tokenizer = tiktoken.get_encoding(encoding_name)

    def count_tokens(self, text: str) -> int:
        return len(self.tokenizer.encode(text))

    def chunk_document(self, document: ParsedDocument) -> list[Chunk]:
        page_boundaries = {}
        current_pos = 0
        page_texts = []
        for page in document.pages:
            page_boundaries[current_pos] = page.page_number
            page_texts.append(page.text)
            current_pos += len(page.text) + 2

        full_text = "\n\n".join(page_texts)
        raw_splits = self._recursive_split(full_text, self.separators)
        merged = self._merge_splits(raw_splits)
        overlapped = self._add_overlap(merged)

        chunks = []
        for i, text in enumerate(overlapped):
            page_num = self._find_page(text, full_text, page_boundaries)
            chunks.append(Chunk(
                chunk_id=f"{document.source_file}__chunk_{i:04d}",
                text=text,
                token_count=self.count_tokens(text),
                metadata={
                    "source_file": document.source_file,
                    "page_number": page_num,
                    "chunk_index": i,
                    "total_chunks": -1,
                    "section_heading": self._detect_heading(text),
                    "document_type": document.document_type,
                    "token_count": self.count_tokens(text),
                },
            ))
        for chunk in chunks:
            chunk.metadata["total_chunks"] = len(chunks)
        return chunks

    def _recursive_split(self, text, separators):
        if not text.strip():
            return []
        if self.count_tokens(text) <= self.chunk_size:
            return [text.strip()] if text.strip() else []
        if not separators:
            return self._force_split(text)
        current_sep = separators[0]
        remaining = separators[1:]
        results = []
        for piece in text.split(current_sep):
            piece = piece.strip()
            if not piece:
                continue
            if self.count_tokens(piece) <= self.chunk_size:
                results.append(piece)
            else:
                results.extend(self._recursive_split(piece, remaining))
        return results

    def _force_split(self, text):
        tokens = self.tokenizer.encode(text)
        pieces = []
        for i in range(0, len(tokens), self.chunk_size):
            piece = self.tokenizer.decode(tokens[i:i + self.chunk_size]).strip()
            if piece:
                pieces.append(piece)
        return pieces

    def _merge_splits(self, splits):
        if not splits:
            return []
        merged = []
        current = splits[0]
        current_tokens = self.count_tokens(current)
        for split in splits[1:]:
            split_tokens = self.count_tokens(split)
            if current_tokens + split_tokens + 1 <= self.chunk_size:
                current += "\n\n" + split
                current_tokens += split_tokens + 1
            else:
                merged.append(current.strip())
                current = split
                current_tokens = split_tokens
        if current.strip():
            merged.append(current.strip())
        return merged

    def _add_overlap(self, chunks):
        if self.chunk_overlap == 0 or len(chunks) <= 1:
            return chunks
        result = [chunks[0]]
        for i in range(1, len(chunks)):
            prev_tokens = self.tokenizer.encode(chunks[i - 1])
            overlap_tokens = prev_tokens[-self.chunk_overlap:]
            overlap_text = self.tokenizer.decode(overlap_tokens).strip()
            result.append(overlap_text + " " + chunks[i])
        return result

    def _find_page(self, chunk_text, full_text, page_boundaries):
        pos = full_text.find(chunk_text[:100])
        if pos == -1:
            return 1
        page_num = 1
        for boundary, page in sorted(page_boundaries.items()):
            if boundary <= pos:
                page_num = page
            else:
                break
        return page_num

    def _detect_heading(self, text):
        for line in text.strip().split("\n")[:3]:
            line = line.strip()
            if not line:
                continue
            if len(line) < 80 and (line.isupper() or (line.istitle() and not line.endswith("."))):
                return line
        return "Unknown Section"
