"""
MediQ Phase 1 Tests — Run: pytest tests/test_ingestion.py -v
"""

import pytest
from mediq.ingestion.pdf_parser import PDFParser, ParsedDocument, ParsedPage
from mediq.ingestion.chunker import TextChunker, Chunk
from mediq.ingestion.metadata_tagger import MetadataTagger

SAMPLE_POLICY = """
MEDICARE COVERAGE DETERMINATION

Section 1: Pre-Authorization Requirements

All elective cardiac procedures require pre-authorization from the
patient's Medicare Advantage plan. The request must be submitted at
least 14 business days before the scheduled procedure date. Emergency
cardiac procedures are exempt from pre-authorization requirements.

Section 2: Coverage Criteria

Medicare covers cardiac surgery when the following criteria are met:
the procedure is medically necessary as documented by the treating
physician, the patient has failed conservative treatment options
including medication management for at least 90 days, and the
facility is Medicare-certified for cardiac procedures.

Section 3: Cost Sharing

For in-network cardiac procedures, the patient is responsible for
a $250 copay plus 20% coinsurance after the annual deductible of
$1,500 has been met. Out-of-pocket maximum is $7,500 per year.

Section 4: Appeals Process

If a pre-authorization request is denied, the patient or provider
may file an appeal within 60 days of the denial notice.
"""

@pytest.fixture
def sample_document():
    return ParsedDocument(source_file="test_cardiac_policy.pdf", total_pages=1,
                          pages=[ParsedPage(page_number=1, text=SAMPLE_POLICY)])

@pytest.fixture
def tagger():
    return MetadataTagger()


class TestPDFParser:
    def test_initialization(self):
        assert PDFParser().min_page_chars == 50
    def test_rejects_missing_file(self):
        with pytest.raises(FileNotFoundError):
            PDFParser().parse("nonexistent.pdf")
    def test_rejects_non_pdf(self, tmp_path):
        txt = tmp_path / "test.txt"
        txt.write_text("Not a PDF")
        with pytest.raises(ValueError, match="Not a PDF"):
            PDFParser().parse(txt)
    def test_clean_fixes_hyphenation(self):
        assert "pre-authorization" in PDFParser()._clean_text("pre-\nauthorization")
    def test_clean_removes_page_numbers(self):
        result = PDFParser()._clean_text("Content Page 14 of 32 more")
        assert "Page 14 of 32" not in result
    def test_clean_normalizes_whitespace(self):
        assert "  " not in PDFParser()._clean_text("too    many     spaces")
    def test_clean_handles_empty(self):
        assert PDFParser()._clean_text("") == ""


class TestChunker:
    @pytest.fixture
    def chunker(self):
        return TextChunker(chunk_size=100, chunk_overlap=20)

    def test_produces_chunks(self, chunker, sample_document):
        assert len(chunker.chunk_document(sample_document)) > 0
    def test_chunk_size_bounded(self, chunker, sample_document):
        for c in chunker.chunk_document(sample_document):
            assert c.token_count <= chunker.chunk_size * 1.2
    def test_chunks_have_text(self, chunker, sample_document):
        for c in chunker.chunk_document(sample_document):
            assert c.text.strip()
    def test_unique_ids(self, chunker, sample_document):
        ids = [c.chunk_id for c in chunker.chunk_document(sample_document)]
        assert len(ids) == len(set(ids))
    def test_ids_contain_filename(self, chunker, sample_document):
        for c in chunker.chunk_document(sample_document):
            assert "test_cardiac_policy.pdf" in c.chunk_id
    def test_metadata_fields(self, chunker, sample_document):
        required = ["source_file", "page_number", "chunk_index", "total_chunks",
                     "section_heading", "document_type", "token_count"]
        for c in chunker.chunk_document(sample_document):
            for f in required:
                assert f in c.metadata, f"Missing: {f}"
    def test_total_chunks_consistent(self, chunker, sample_document):
        chunks = chunker.chunk_document(sample_document)
        for c in chunks:
            assert c.metadata["total_chunks"] == len(chunks)
    def test_sequential_indices(self, chunker, sample_document):
        chunks = chunker.chunk_document(sample_document)
        assert [c.metadata["chunk_index"] for c in chunks] == list(range(len(chunks)))
    def test_token_count_accurate(self, chunker, sample_document):
        for c in chunker.chunk_document(sample_document):
            assert c.token_count == chunker.count_tokens(c.text)
    def test_heading_detection(self, chunker, sample_document):
        chunks = chunker.chunk_document(sample_document)
        assert any(c.metadata["section_heading"] != "Unknown Section" for c in chunks)
    def test_hash_deterministic(self, chunker, sample_document):
        c1 = chunker.chunk_document(sample_document)
        c2 = chunker.chunk_document(sample_document)
        for a, b in zip(c1, c2):
            assert a.content_hash == b.content_hash
    def test_empty_document(self, chunker):
        doc = ParsedDocument(source_file="empty.pdf", total_pages=0, pages=[])
        assert chunker.chunk_document(doc) == []
    def test_no_overlap_when_disabled(self, sample_document):
        chunker = TextChunker(chunk_size=100, chunk_overlap=0)
        assert len(chunker.chunk_document(sample_document)) > 1
    def test_count_tokens_works(self, chunker):
        count = chunker.count_tokens("Hello world this is a test")
        assert 0 < count < 20


class TestMetadataTagger:
    def test_classify_policy(self, tagger):
        assert tagger.classify_document("coverage policy requires prior authorization", "coverage.pdf") == "policy"
    def test_classify_formulary(self, tagger):
        assert tagger.classify_document("formulary lists tier 1 generic medications", "drugs.pdf") == "formulary"
    def test_classify_faq(self, tagger):
        assert tagger.classify_document("Frequently Asked Questions Q: How?", "faq.pdf") == "faq"
    def test_classify_guideline(self, tagger):
        assert tagger.classify_document("Clinical guideline evidence-based recommendation", "g.pdf") == "guideline"
    def test_classify_unknown_defaults_policy(self, tagger):
        assert tagger.classify_document("random text", "file.pdf") == "policy"
    def test_detects_criteria(self, tagger):
        c = Chunk(chunk_id="t_0", text="Patient must meet criteria to qualify.", token_count=10)
        assert tagger.enrich_chunks([c], "policy")[0].metadata["has_criteria"]
    def test_detects_numbers(self, tagger):
        c = Chunk(chunk_id="t_1", text="Copay is $250 and appeals within 60 days.", token_count=10)
        assert tagger.enrich_chunks([c], "policy")[0].metadata["has_numbers"]
    def test_detects_codes(self, tagger):
        c = Chunk(chunk_id="t_2", text="Diagnosis code I25.10 for heart disease.", token_count=10)
        assert tagger.enrich_chunks([c], "policy")[0].metadata["has_codes"]
