"""
MediQ Metadata Tagger
=====================
Classifies documents and enriches chunk metadata for filtered retrieval.
"""

import re
from mediq.ingestion.chunker import Chunk

DOCUMENT_TYPE_RULES = {
    "formulary": [
        "formulary", "drug list", "medication", "prescription",
        "tier 1", "tier 2", "pharmacy benefit", "generic", "brand name",
    ],
    "faq": [
        "frequently asked", "faq", "q:", "a:", "question:", "common questions",
    ],
    "guideline": [
        "clinical guideline", "practice guideline", "clinical pathway",
        "treatment protocol", "evidence-based", "recommendation grade",
    ],
    "policy": [
        "coverage determination", "coverage policy", "authorization",
        "eligibility", "enrollment", "medicare advantage", "copay",
        "coinsurance", "deductible", "appeals", "grievance",
    ],
}


class MetadataTagger:
    def classify_document(self, full_text: str, filename: str) -> str:
        search_text = (filename.lower() + " " + full_text[:2000]).lower()
        scores = {}
        for doc_type, keywords in DOCUMENT_TYPE_RULES.items():
            scores[doc_type] = sum(1 for kw in keywords if kw in search_text)
        if max(scores.values()) == 0:
            return "policy"
        return max(scores, key=scores.get)

    def enrich_chunks(self, chunks: list[Chunk], document_type: str) -> list[Chunk]:
        for chunk in chunks:
            if document_type:
                chunk.metadata["document_type"] = document_type
            chunk.metadata["has_criteria"] = self._has_criteria(chunk.text)
            chunk.metadata["has_numbers"] = self._has_numbers(chunk.text)
            chunk.metadata["has_codes"] = self._has_codes(chunk.text)
        return chunks

    def _has_criteria(self, text):
        indicators = ["must meet", "criteria", "eligible", "qualify", "required",
                       "medically necessary", "prior authorization"]
        return any(ind in text.lower() for ind in indicators)

    def _has_numbers(self, text):
        patterns = [r"\$[\d,]+", r"\d+\s*days?", r"\d+%", r"\d+\s*business\s*days?"]
        return any(re.search(p, text) for p in patterns)

    def _has_codes(self, text):
        patterns = [r"[A-Z]\d{2}\.\d{1,4}", r"\b\d{5}\b", r"[A-V]\d{4}"]
        return any(re.search(p, text) for p in patterns)
