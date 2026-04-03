"""
MediQ Evaluation Scorers
=========================
Automated scoring functions that measure RAG quality across four dimensions:

1. RETRIEVAL RECALL: Did we find the right chunks?
   "Of the 20 test questions, how many times did the correct source
   document appear in the top-5 retrieved chunks?"

2. ANSWER FAITHFULNESS: Is the answer grounded in the retrieved context?
   "Does the answer only make claims that are supported by the chunks?"
   Uses the LLM itself as a judge (LLM-as-judge pattern).

3. ANSWER RELEVANCE: Does the answer actually address the question?
   "If someone asked about copays, did we answer about copays or
   something else entirely?"

4. ANSWER CORRECTNESS: Does the answer match the expected answer?
   "Did we say $50 copay when the correct answer is $50 copay?"

INTERVIEW TALKING POINT:
"Most RAG tutorials skip evaluation entirely. I built a four-metric
evaluation framework with a 20-question golden test set. This lets
me measure the impact of any change — when I switched from 200 to
400 token chunks, I could show Recall@5 improved from 72% to 91%.
Without evaluation, that would have been a guess, not a measurement."
"""

import re
from mediq.config import OPENAI_API_KEY


class RetrievalScorer:
    """
    Measures retrieval quality: did we find the right documents?

    RECALL@K: What fraction of test questions had the correct source
    document in the top-K retrieved results?

    Example: If 18 out of 20 questions had the correct source in
    the top 5 results, Recall@5 = 18/20 = 90%.
    """

    def score_single(self, retrieved_chunks: list[dict],
                     expected_source: str, expected_page: int = None,
                     top_k: int = 5) -> dict:
        """
        Score retrieval for a single question.

        Returns dict with:
            source_found: Did the expected source appear in results?
            page_found: Did the expected page appear? (stricter)
            source_rank: Position of the expected source (1-indexed, None if not found)
        """
        if not expected_source:
            return {"source_found": True, "page_found": True,
                    "source_rank": None, "skipped": True}

        source_found = False
        page_found = False
        source_rank = None

        for i, chunk in enumerate(retrieved_chunks[:top_k], start=1):
            meta = chunk.get("metadata", {})
            chunk_source = meta.get("source_file", "")

            if expected_source.lower() in chunk_source.lower() or \
               chunk_source.lower() in expected_source.lower():
                if not source_found:
                    source_found = True
                    source_rank = i
                if expected_page and meta.get("page_number") == expected_page:
                    page_found = True

        # If no specific page expected, page_found follows source_found
        if expected_page is None:
            page_found = source_found

        return {
            "source_found": source_found,
            "page_found": page_found,
            "source_rank": source_rank,
            "skipped": False,
        }

    def score_batch(self, results: list[dict], top_k: int = 5) -> dict:
        """
        Score retrieval across all test questions.

        Args:
            results: List of dicts, each with:
                retrieved_chunks, expected_source, expected_page

        Returns:
            Dict with: recall_at_k, page_recall, mrr, per_question scores
        """
        scores = []
        source_hits = 0
        page_hits = 0
        reciprocal_ranks = []
        total = 0

        for r in results:
            if r.get("category") == "out_of_scope":
                continue

            score = self.score_single(
                r["retrieved_chunks"],
                r.get("expected_source", ""),
                r.get("expected_page"),
                top_k,
            )
            scores.append(score)

            if score.get("skipped"):
                continue

            total += 1
            if score["source_found"]:
                source_hits += 1
                reciprocal_ranks.append(1.0 / score["source_rank"])
            else:
                reciprocal_ranks.append(0.0)

            if score["page_found"]:
                page_hits += 1

        recall = source_hits / total if total > 0 else 0
        page_recall = page_hits / total if total > 0 else 0
        mrr = sum(reciprocal_ranks) / len(reciprocal_ranks) if reciprocal_ranks else 0

        return {
            "recall_at_k": round(recall, 4),
            "page_recall": round(page_recall, 4),
            "mrr": round(mrr, 4),
            "source_hits": source_hits,
            "total": total,
            "per_question": scores,
        }


class AnswerScorer:
    """
    Measures answer quality using multiple approaches.

    Without an API key: uses keyword overlap (simple but limited).
    With an API key: uses LLM-as-judge (GPT-4o-mini evaluates the answer).
    """

    def __init__(self):
        self.use_llm = bool(OPENAI_API_KEY)
        if self.use_llm:
            from openai import OpenAI
            self.client = OpenAI(api_key=OPENAI_API_KEY)

    def score_correctness(self, generated_answer: str,
                          expected_answer: str) -> dict:
        """
        Score whether the generated answer matches the expected answer.

        With LLM: asks GPT-4o-mini to judge on a 1-5 scale.
        Without LLM: uses keyword overlap as a rough proxy.
        """
        if not expected_answer:
            return {"score": None, "method": "skipped", "reason": "No expected answer"}

        if self.use_llm:
            return self._llm_correctness(generated_answer, expected_answer)
        return self._keyword_correctness(generated_answer, expected_answer)

    def score_faithfulness(self, generated_answer: str,
                           context_chunks: list[dict]) -> dict:
        """
        Score whether the answer is grounded in the retrieved context.

        FAITHFULNESS means: does every claim in the answer come from
        the provided context? An unfaithful answer makes claims that
        aren't supported by any retrieved chunk — that's hallucination.
        """
        if self.use_llm:
            return self._llm_faithfulness(generated_answer, context_chunks)
        return self._keyword_faithfulness(generated_answer, context_chunks)

    def score_relevance(self, generated_answer: str, question: str) -> dict:
        """
        Score whether the answer actually addresses the question.

        RELEVANCE means: did we answer what was asked? A response
        about Part A coverage is irrelevant to a question about copays,
        even if it's factually correct.
        """
        if self.use_llm:
            return self._llm_relevance(generated_answer, question)
        return self._keyword_relevance(generated_answer, question)

    # ---- LLM-based scoring (with API key) ----

    def _llm_correctness(self, generated, expected):
        prompt = f"""Score how well the Generated Answer matches the Expected Answer.
Score 1-5:
  5 = Perfect match, all key facts present
  4 = Mostly correct, minor details missing
  3 = Partially correct, some key facts missing or wrong
  2 = Mostly incorrect but shows some understanding
  1 = Completely wrong or irrelevant

Expected Answer: {expected}
Generated Answer: {generated}

Reply with ONLY a JSON object: {{"score": <1-5>, "reason": "<brief explanation>"}}"""

        return self._call_judge(prompt, "correctness")

    def _llm_faithfulness(self, generated, chunks):
        context = "\n---\n".join(c["text"][:500] for c in chunks[:5])
        prompt = f"""Score the faithfulness of the Answer to the Context.
Faithfulness means every claim in the answer is supported by the context.
Score 1-5:
  5 = Fully faithful, every claim is in the context
  4 = Mostly faithful, minor unsupported details
  3 = Partially faithful, some claims not in context
  2 = Mostly unfaithful, significant hallucination
  1 = Completely unfaithful, answer contradicts or ignores context

Context:
{context}

Answer: {generated}

Reply with ONLY a JSON object: {{"score": <1-5>, "reason": "<brief explanation>"}}"""

        return self._call_judge(prompt, "faithfulness")

    def _llm_relevance(self, generated, question):
        prompt = f"""Score how relevant the Answer is to the Question.
Score 1-5:
  5 = Directly and completely answers the question
  4 = Mostly answers the question with minor gaps
  3 = Partially answers the question
  2 = Barely related to the question
  1 = Completely irrelevant

Question: {question}
Answer: {generated}

Reply with ONLY a JSON object: {{"score": <1-5>, "reason": "<brief explanation>"}}"""

        return self._call_judge(prompt, "relevance")

    def _call_judge(self, prompt, metric_name):
        try:
            resp = self.client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[{"role": "user", "content": prompt}],
                temperature=0.0,
                max_tokens=200,
            )
            text = resp.choices[0].message.content.strip()
            # Parse JSON from response
            text = re.sub(r"```json\s*|```", "", text).strip()
            import json
            result = json.loads(text)
            result["method"] = "llm_judge"
            return result
        except Exception as e:
            return {"score": None, "method": "llm_judge_error",
                    "reason": str(e)}

    # ---- Keyword-based scoring (without API key) ----

    def _keyword_correctness(self, generated, expected):
        gen_words = set(generated.lower().split())
        exp_words = set(expected.lower().split())
        if not exp_words:
            return {"score": None, "method": "keyword", "reason": "Empty expected"}
        overlap = len(gen_words & exp_words) / len(exp_words)
        score = min(5, max(1, round(overlap * 5)))
        return {"score": score, "method": "keyword",
                "reason": f"Word overlap: {overlap:.0%}"}

    def _keyword_faithfulness(self, generated, chunks):
        context_text = " ".join(c["text"] for c in chunks[:5]).lower()
        gen_words = [w for w in generated.lower().split()
                     if len(w) > 3 and w.isalpha()]
        if not gen_words:
            return {"score": 3, "method": "keyword", "reason": "No content words"}
        found = sum(1 for w in gen_words if w in context_text)
        ratio = found / len(gen_words)
        score = min(5, max(1, round(ratio * 5)))
        return {"score": score, "method": "keyword",
                "reason": f"Context coverage: {ratio:.0%}"}

    def _keyword_relevance(self, generated, question):
        q_words = set(w.lower() for w in question.split() if len(w) > 3)
        gen_words = set(generated.lower().split())
        if not q_words:
            return {"score": 3, "method": "keyword", "reason": "Short question"}
        overlap = len(q_words & gen_words) / len(q_words)
        score = min(5, max(1, round(overlap * 5)))
        return {"score": score, "method": "keyword",
                "reason": f"Question word coverage: {overlap:.0%}"}
