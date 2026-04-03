"""
MediQ Guardrails
=================
Safety checks that run on every response BEFORE it reaches the user.

INTERVIEW TALKING POINT:
"Guardrails are what separate a demo from a production system. I
implemented four layers: scope detection (is the question about
healthcare policy?), citation verification (does every claim
reference a source?), medical advice detection (is the response
giving treatment recommendations?), and confidence thresholds
(is the system confident enough to show this answer?). Without
these, the system would eventually give a dangerously wrong
answer that nobody catches until a user acts on it."

WHY GUARDRAILS MATTER IN HEALTHCARE:
A wrong answer about Medicare coverage could lead someone to
skip a procedure they're actually covered for, or get a procedure
expecting coverage and receive a surprise bill. The stakes are
higher than a chatbot getting a trivia question wrong.
"""

import re


class Guardrails:
    """
    Runs safety checks on LLM responses before delivery to the user.

    Four checks:
    1. Scope check — is the question within our domain?
    2. Citation check — does the response cite sources?
    3. Medical advice check — is it giving treatment recommendations?
    4. Confidence check — are the retrieval scores high enough?
    """

    def __init__(self, min_confidence: float = 0.3, require_citations: bool = True):
        """
        Args:
            min_confidence: Minimum retrieval score to consider results
                           reliable. Below this, we warn the user.
            require_citations: If True, flag responses without citations.
        """
        self.min_confidence = min_confidence
        self.require_citations = require_citations

        # Topics we CAN answer about
        self.in_scope_keywords = [
            "medicare", "medicaid", "coverage", "copay", "deductible",
            "premium", "enrollment", "eligibility", "appeal", "grievance",
            "part a", "part b", "part c", "part d", "advantage",
            "supplement", "medigap", "formulary", "prescription",
            "benefit", "claim", "authorization", "denial",
            "inpatient", "outpatient", "emergency", "skilled nursing",
            "hospice", "home health", "durable medical", "preventive","out-of-pocket",
            "out of pocket","maximum","oop"
        ]

        # Phrases that suggest the response is giving medical advice
        self.medical_advice_patterns = [
            r"you should take",
            r"I recommend .* medication",
            r"the correct dosage is",
            r"stop taking",
            r"start taking",
            r"you need surgery",
            r"you should get .* procedure",
            r"the treatment for .* is",
            r"you have .* disease",
            r"you are diagnosed with",
        ]

    def check_query(self, query: str) -> dict:
        """
        Check if a query is within scope before processing.

        Returns:
            Dict with: in_scope (bool), message (str if out of scope)
        """
        query_lower = query.lower()

        # Check if the query relates to healthcare policy
        matches = sum(1 for kw in self.in_scope_keywords if kw in query_lower)

        if matches == 0:
            # Could still be in scope if it's asking about costs, coverage, etc.
            general_health = any(w in query_lower for w in [
                "cost", "cover", "pay", "price", "fee", "charge",
                "doctor", "hospital", "insurance", "health",
                "drug", "medicine", "plan", "policy","maximum","limit","cap","pocket"
            ])
            if not general_health:
                return {
                    "in_scope": False,
                    "message": (
                        "This question doesn't appear to be about Medicare "
                        "or healthcare policy. I can help with questions about "
                        "Medicare coverage, costs, enrollment, appeals, and "
                        "benefits. Could you rephrase your question?"
                    ),
                }

        return {"in_scope": True, "message": ""}

    def check_response(self, response_text: str, retrieved_chunks: list[dict]) -> dict:
        """
        Run all safety checks on an LLM response.

        Args:
            response_text: The LLM's generated response.
            retrieved_chunks: The chunks that were used as context.

        Returns:
            Dict with:
                approved (bool): Is the response safe to show?
                warnings (list[str]): Any warnings to display
                disclaimer (str): Medical disclaimer if needed
                confidence (str): "high", "medium", or "low"
        """
        warnings = []

        # Check 1: Citation verification
        has_citations = bool(re.search(r"\[Source:.*?\]", response_text))
        if self.require_citations and not has_citations:
            # Don't block, but add a warning
            warnings.append(
                "This response does not cite specific sources. "
                "Please verify the information with official documents."
            )

        # Check 2: Medical advice detection
        for pattern in self.medical_advice_patterns:
            if re.search(pattern, response_text, re.IGNORECASE):
                warnings.append(
                    "This response may contain medical advice. "
                    "Please consult a healthcare provider for medical decisions."
                )
                break

        # Check 3: Confidence assessment based on retrieval scores
        confidence = self._assess_confidence(retrieved_chunks)

        if confidence == "low":
            warnings.append(
                "The system has low confidence in this answer because "
                "the retrieved documents may not be directly relevant "
                "to your question."
            )

        # Check 4: "I don't know" detection — the LLM correctly refused
        refused = any(phrase in response_text.lower() for phrase in [
            "i don't have enough information",
            "not enough information",
            "cannot find",
            "no relevant documents",
            "outside the scope",
        ])

        # Build the medical disclaimer
        disclaimer = (
            "Disclaimer: This information is for reference only and "
            "does not constitute medical advice. For specific coverage "
            "questions, contact your Medicare plan administrator or "
            "call 1-800-MEDICARE (1-800-633-4227)."
        )

        return {
            "approved": True,  # We warn but don't block
            "warnings": warnings,
            "disclaimer": disclaimer,
            "confidence": confidence,
            "has_citations": has_citations,
            "refused": refused,
        }

    def _assess_confidence(self, chunks: list[dict]) -> str:
        """
        Assess retrieval confidence based on chunk scores.

        High: Top chunk score >= 0.7 (strong semantic match)
        Medium: Top chunk score >= 0.3
        Low: Top chunk score < 0.3 (weak match, answer may be unreliable)

        NOTE: These thresholds are calibrated for real OpenAI embeddings.
        With mock embeddings, scores will be much lower and confidence
        will usually be "low" — this is expected behavior.
        """
        if not chunks:
            return "low"

        top_score = max(c.get("score", 0) for c in chunks)

        if top_score >= 0.7:
            return "high"
        elif top_score >= 0.3:
            return "medium"
        else:
            return "low"

    def format_response(self, llm_response: str, check_result: dict) -> str:
        """
        Format the final response with warnings and disclaimer.

        This is what the user actually sees — the LLM's answer plus
        any safety warnings and the standard medical disclaimer.
        """
        parts = [llm_response]

        if check_result["warnings"]:
            parts.append("\n⚠ " + "\n⚠ ".join(check_result["warnings"]))

        parts.append(f"\n\n{check_result['disclaimer']}")

        return "\n".join(parts)
