"""
MediQ LLM Client
=================
Wrapper for calling the LLM to generate answers from retrieved context.

Supports two modes:
1. OpenAI API (GPT-4o-mini or GPT-4o) — real production answers
2. Mock mode — returns a formatted summary without an API call,
   useful for testing the pipeline without spending money

INTERVIEW TALKING POINT:
"I designed the LLM client with retry logic, token tracking, and
a mock mode for development. In production, I'd add streaming
for better UX, model fallback (try GPT-4o, fall back to GPT-4o-mini),
and response caching for repeated queries."
"""

import time
from typing import Optional
from mediq.config import OPENAI_API_KEY


class LLMClient:
    """
    Wrapper for LLM calls with retry logic and mock mode.

    Usage:
        client = LLMClient()  # Auto-selects based on API key
        response = client.generate(messages)
        print(response["content"])
    """

    def __init__(self, model: str = "gpt-4o-mini", mock: bool = False):
        """
        Args:
            model: OpenAI model to use. gpt-4o-mini is cheap and good.
            mock: Force mock mode (no API calls).
        """
        self.model = model
        self.mock = mock or not OPENAI_API_KEY

        if not self.mock:
            from openai import OpenAI
            self.client = OpenAI(api_key=OPENAI_API_KEY)
            print(f"  LLM client: OpenAI ({model})")
        else:
            self.client = None
            print(f"  LLM client: Mock mode (no API key)")

    def generate(self, messages: list[dict], temperature: float = 0.1,
                 max_tokens: int = 1000) -> dict:
        """
        Generate a response from the LLM.

        WHY temperature=0.1 (not 0)?
        For RAG, we want the LLM to be mostly deterministic — it should
        stick to the provided context, not get creative. 0.1 gives just
        enough flexibility for natural language variation while keeping
        the response grounded. 0.0 would be fully deterministic but can
        sometimes produce repetitive text.

        Args:
            messages: List of message dicts [{"role": ..., "content": ...}]
            temperature: Controls randomness (0.0 = deterministic, 1.0 = creative)
            max_tokens: Maximum response length.

        Returns:
            Dict with: content, model, usage (token counts), latency_ms
        """
        if self.mock:
            return self._mock_generate(messages)

        start = time.time()

        for attempt in range(3):
            try:
                response = self.client.chat.completions.create(
                    model=self.model,
                    messages=messages,
                    temperature=temperature,
                    max_tokens=max_tokens,
                )

                latency = (time.time() - start) * 1000

                return {
                    "content": response.choices[0].message.content,
                    "model": response.model,
                    "usage": {
                        "prompt_tokens": response.usage.prompt_tokens,
                        "completion_tokens": response.usage.completion_tokens,
                        "total_tokens": response.usage.total_tokens,
                    },
                    "latency_ms": round(latency),
                    "mock": False,
                }

            except Exception as e:
                if attempt < 2:
                    wait = 2 ** attempt
                    print(f"  LLM error, retrying in {wait}s: {e}")
                    time.sleep(wait)
                else:
                    return {
                        "content": f"Error generating response: {e}",
                        "model": self.model,
                        "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
                        "latency_ms": round((time.time() - start) * 1000),
                        "mock": False,
                        "error": str(e),
                    }

    def _mock_generate(self, messages: list[dict]) -> dict:
        """
        Generate a mock response by extracting key info from the context.

        This isn't a real LLM call — it simply formats the retrieved
        context into a readable answer. Useful for testing the full
        pipeline without an API key.
        """
        # Extract the user message (last one)
        user_msg = messages[-1]["content"] if messages else ""

        # Try to find the context documents in the user message
        context_section = ""
        question = ""
        if "CONTEXT DOCUMENTS:" in user_msg:
            parts = user_msg.split("QUESTION:")
            context_section = parts[0].replace("CONTEXT DOCUMENTS:", "").strip()
            if len(parts) > 1:
                question = parts[1].strip().split("\n")[0].strip()

        # Extract source references from context
        sources = []
        for line in context_section.split("\n"):
            if line.strip().startswith("[Document"):
                sources.append(line.strip())

        # Build a mock answer
        if context_section and context_section != "[No relevant documents found]":
            # Extract first 200 chars of each document's text
            doc_texts = context_section.split("---")
            summaries = []
            for doc in doc_texts[:3]:
                lines = [l for l in doc.strip().split("\n") if l.strip() and not l.strip().startswith("[Document")]
                if lines:
                    text = " ".join(lines)[:200].strip()
                    summaries.append(text)

            source_refs = []
            for s in sources[:3]:
                # Parse out "Source: file.pdf, page X"
                if "Source:" in s:
                    ref = s.split("Source:")[1].split(",")[0].strip()
                    page = ""
                    if "page" in s:
                        page = ", p." + s.split("page")[1].split(",")[0].strip()
                    source_refs.append(f"[Source: {ref}{page}]")

            answer = f"Based on the available documents, here is what I found:\n\n"
            for i, summary in enumerate(summaries):
                ref = source_refs[i] if i < len(source_refs) else ""
                answer += f"{summary}... {ref}\n\n"

            if not summaries:
                answer = "I found relevant documents but could not extract a clear answer. Please review the source documents directly."
        else:
            answer = "I don't have enough information in the available documents to answer this question."

        return {
            "content": answer.strip(),
            "model": "mock",
            "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
            "latency_ms": 0,
            "mock": True,
        }
