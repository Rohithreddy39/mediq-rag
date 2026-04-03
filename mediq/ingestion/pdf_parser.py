"""
MediQ PDF Parser
================
Extracts clean text from healthcare policy PDFs, page by page.
"""

import re
from pathlib import Path
from dataclasses import dataclass, field


@dataclass
class ParsedPage:
    page_number: int
    text: str
    char_count: int = 0
    def __post_init__(self):
        self.char_count = len(self.text)


@dataclass
class ParsedDocument:
    source_file: str
    total_pages: int
    pages: list[ParsedPage] = field(default_factory=list)
    full_text: str = ""
    document_type: str = "policy"
    def __post_init__(self):
        self.full_text = "\n\n".join(p.text for p in self.pages if p.text.strip())


class PDFParser:
    def __init__(self, min_page_chars: int = 50):
        self.min_page_chars = min_page_chars

    def parse(self, pdf_path: str | Path) -> ParsedDocument:
        pdf_path = Path(pdf_path)
        if not pdf_path.exists():
            raise FileNotFoundError(f"PDF not found: {pdf_path}")
        if pdf_path.suffix.lower() != ".pdf":
            raise ValueError(f"Not a PDF file: {pdf_path}")

        from PyPDF2 import PdfReader
        reader = PdfReader(str(pdf_path))
        pages = []
        for page_num, page in enumerate(reader.pages, start=1):
            raw_text = page.extract_text() or ""
            cleaned = self._clean_text(raw_text)
            if len(cleaned) >= self.min_page_chars:
                pages.append(ParsedPage(page_number=page_num, text=cleaned))

        if not pages:
            raise ValueError(f"No extractable text in {pdf_path.name}.")

        return ParsedDocument(
            source_file=pdf_path.name, total_pages=len(reader.pages), pages=pages,
        )

    def parse_directory(self, dir_path: str | Path) -> list[ParsedDocument]:
        dir_path = Path(dir_path)
        pdf_files = sorted(dir_path.glob("*.pdf"))
        if not pdf_files:
            return []
        documents = []
        for pdf_path in pdf_files:
            try:
                doc = self.parse(pdf_path)
                print(f"  Parsed: {doc.source_file} ({len(doc.pages)} pages)")
                documents.append(doc)
            except (ValueError, Exception) as e:
                print(f"  Skipping {pdf_path.name}: {e}")
        return documents

    def _clean_text(self, text: str) -> str:
        if not text:
            return ""
        text = re.sub(r"(\w)-\n(\w)", r"\1-\2", text)
        text = re.sub(r"(?<!\n)\n(?!\n)", " ", text)
        text = re.sub(r" {2,}", " ", text)
        text = re.sub(r"Page\s+\d+\s+of\s+\d+", "", text, flags=re.IGNORECASE)
        text = re.sub(r"-\s*\d+\s*-", "", text)
        text = re.sub(r"\n{3,}", "\n\n", text)
        lines = [line.strip() for line in text.split("\n")]
        return "\n".join(lines).strip()
