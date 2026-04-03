"""
MediQ Prompt Builder
====================
Constructs the augmented prompt by combining:
  1. System instructions (how the LLM should behave)
  2. Retrieved chunks as context (the evidence to answer from)
  3. The user's question

INTERVIEW TALKING POINT:
"The prompt is where most of the 'magic' happens. I'm not just
dumping chunks into the LLM — I'm labeling each source, giving
explicit instructions to cite sources and refuse when uncertain,
and structuring the context so the LLM can easily find and
reference specific pieces. I version-control my prompts and
measure performance changes with each iteration."
"""

from pathlib import Path
from mediq.config import PROJECT_ROOT


class PromptBuilder:
    """
    Builds the augmented prompt for the LLM.

    The prompt has three parts:
    1. System message: tells the LLM who it is and how to behave
    2. Context block: the retrieved chunks, each labeled with source
    3. User question: what the user actually asked
    """

    def __init__(self, system_prompt_path: str | Path | None = None):
        """Load the system prompt from file."""
        if system_prompt_path is None:
            system_prompt_path = PROJECT_ROOT / "mediq" / "prompts" / "system_prompt.txt"

        path = Path(system_prompt_path)
        if path.exists():
            self.system_prompt = path.read_text(encoding="utf-8").strip()
        else:
            # Fallback if file not found
            self.system_prompt = (
                "You are a healthcare policy assistant. Answer questions "
                "based ONLY on the provided context. Cite your sources."
            )

    def build_prompt(self, query: str, retrieved_chunks: list[dict],
                     max_context_chunks: int = 5) -> list[dict]:
        """
        Build the complete prompt as a list of messages (OpenAI format).

        HOW THE CONTEXT IS STRUCTURED:
        Each chunk gets a clear label showing where it came from:
          [Source: cardiac_policy.pdf, page 3, type: policy]
          "All elective cardiac procedures require pre-authorization..."

        This labeling is critical — it gives the LLM the information
        it needs to create citations in its response.

        Args:
            query: The user's question.
            retrieved_chunks: List of dicts from the retriever, each with
                             text, metadata (source_file, page_number, etc.)
            max_context_chunks: Maximum chunks to include in context.

        Returns:
            List of message dicts in OpenAI chat format:
            [{"role": "system", ...}, {"role": "user", ...}]
        """
        # Build the context block from retrieved chunks
        context_block = self._format_context(
            retrieved_chunks[:max_context_chunks]
        )

        # Build the user message with context + question
        user_message = (
            f"CONTEXT DOCUMENTS:\n"
            f"{context_block}\n\n"
            f"---\n\n"
            f"QUESTION: {query}\n\n"
            f"Please answer based on the context above. "
            f"Cite sources in [Source: filename, p.X] format."
        )

        return [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": user_message},
        ]

    def build_prompt_text(self, query: str, retrieved_chunks: list[dict],
                          max_context_chunks: int = 5) -> str:
        """
        Build the prompt as a single text string.
        Useful for non-chat models or for debugging/display.
        """
        messages = self.build_prompt(query, retrieved_chunks, max_context_chunks)
        parts = []
        for msg in messages:
            role = msg["role"].upper()
            parts.append(f"[{role}]\n{msg['content']}")
        return "\n\n".join(parts)

    def _format_context(self, chunks: list[dict]) -> str:
        """
        Format retrieved chunks into a labeled context block.

        Each chunk gets a header showing:
        - Source filename
        - Page number
        - Document type
        - Retrieval score (so the LLM knows confidence)

        WHY THIS FORMAT:
        Labeling each chunk separately (instead of merging them into
        one blob) lets the LLM attribute specific claims to specific
        sources. This is what enables citation in the response.
        """
        if not chunks:
            return "[No relevant documents found]"

        formatted = []
        for i, chunk in enumerate(chunks, start=1):
            meta = chunk.get("metadata", {})
            source = meta.get("source_file", "Unknown")
            page = meta.get("page_number", "?")
            doc_type = meta.get("document_type", "unknown")
            score = chunk.get("score", 0)

            header = (
                f"[Document {i}] "
                f"Source: {source}, page {page}, "
                f"type: {doc_type}, "
                f"relevance: {score:.3f}"
            )

            formatted.append(f"{header}\n{chunk['text']}")

        return "\n\n---\n\n".join(formatted)
