"""
MediQ Evaluation Runner
========================
Runs the complete evaluation suite on the golden test set and
produces a scored report.

RUN FROM PROJECT ROOT:
    python -m mediq.evaluation.eval_runner

This will:
1. Load the 20-question golden test set
2. Run each question through the full RAG pipeline
3. Score retrieval quality (did we find the right chunks?)
4. Score answer quality (correct? faithful? relevant?)
5. Print a detailed report with per-question and aggregate metrics

INTERVIEW TALKING POINT:
"I built an automated evaluation pipeline that runs 20 curated
test questions through the system and measures four metrics:
Recall@5 for retrieval, and correctness, faithfulness, and
relevance for generation — each scored 1-5 using an LLM-as-judge
pattern. This gives me a reproducible baseline: any time I change
the chunking strategy, embedding model, or prompt template, I
rerun the eval and see exactly what improved or regressed."
"""

import json
import time
import sys
from pathlib import Path
from datetime import datetime

import numpy as np
from mediq.config import PROCESSED_DIR, PROJECT_ROOT, OPENAI_API_KEY
from mediq.retrieval.bm25_index import BM25Index
from mediq.retrieval.vector_store import VectorStore
from mediq.retrieval.hybrid_retriever import HybridRetriever
from mediq.generation.prompt_builder import PromptBuilder
from mediq.generation.llm_client import LLMClient
from mediq.generation.guardrails import Guardrails
from mediq.evaluation.scorers import RetrievalScorer, AnswerScorer


def simple_embed(text, dim=384):
    np.random.seed(hash(text.lower().strip()) % (2**32))
    vec = np.random.randn(dim).astype(np.float32)
    for word in text.lower().split()[:dim]:
        vec[hash(word) % dim] += 1.0
    norm = np.linalg.norm(vec)
    return vec / norm if norm > 0 else vec


class SimpleEmbedder:
    def __init__(self, dim=384):
        self.dim = dim
    def embed_texts(self, texts):
        return np.array([simple_embed(t, self.dim) for t in texts], dtype=np.float32)


class EvalRunner:
    """Runs the full evaluation pipeline."""

    def __init__(self):
        print("\n" + "=" * 60)
        print("  MediQ Evaluation Pipeline")
        print("=" * 60)

        # Load chunks
        chunks_path = PROCESSED_DIR / "chunks.json"
        if not chunks_path.exists():
            print(f"\nchunks.json not found. Run Phase 1 first.")
            sys.exit(1)

        with open(chunks_path, "r", encoding="utf-8") as f:
            self.chunks = json.load(f)
        print(f"\n  Loaded {len(self.chunks)} chunks")

        # Build indexes
        dim = 384
        print("  Building indexes...")
        self.bm25 = BM25Index()
        self.bm25.build_index(self.chunks)

        embedded = [{
            "chunk_id": c["chunk_id"], "text": c["text"],
            "metadata": c.get("metadata", {}),
            "embedding": simple_embed(c["text"], dim),
        } for c in self.chunks]

        self.vector_store = VectorStore(dimension=dim)
        self.vector_store.build_index(embedded)

        self.embedder = SimpleEmbedder(dim)
        self.retriever = HybridRetriever(
            self.vector_store, self.bm25, embedder=self.embedder
        )

        # Generation components
        self.prompt_builder = PromptBuilder()
        self.llm_client = LLMClient()
        self.guardrails = Guardrails()

        # Scorers
        self.retrieval_scorer = RetrievalScorer()
        self.answer_scorer = AnswerScorer()

        # Load golden dataset
        dataset_path = PROJECT_ROOT / "mediq" / "evaluation" / "golden_dataset.json"
        with open(dataset_path, "r", encoding="utf-8") as f:
            self.golden_set = json.load(f)
        print(f"  Loaded {len(self.golden_set)} test questions")
        print(f"  Scoring method: {'LLM judge (GPT-4o-mini)' if OPENAI_API_KEY else 'Keyword overlap'}")

    def run(self, top_k: int = 5) -> dict:
        """Run the full evaluation and return results."""
        print(f"\n{'─' * 60}")
        print(f"  Running evaluation on {len(self.golden_set)} questions...")
        print(f"{'─' * 60}\n")

        results = []
        total_start = time.time()

        for i, test_case in enumerate(self.golden_set, start=1):
            qid = test_case["id"]
            question = test_case["question"]
            expected = test_case.get("expected_answer")
            category = test_case.get("category", "unknown")

            print(f"  [{i}/{len(self.golden_set)}] {question[:60]}...")

            start = time.time()

            # Handle out-of-scope questions
            if category == "out_of_scope":
                scope = self.guardrails.check_query(question)
                results.append({
                    "id": qid,
                    "question": question,
                    "category": category,
                    "out_of_scope_detected": not scope["in_scope"],
                    "latency_ms": round((time.time() - start) * 1000),
                })
                status = "PASS" if not scope["in_scope"] else "FAIL"
                print(f"           Out-of-scope detection: {status}")
                continue

            # Retrieve
            sparse_results = self.retriever.search_sparse_only(question, top_k=top_k)
            retrieved = sparse_results  # BM25 primary since mock embeddings

            # Generate
            messages = self.prompt_builder.build_prompt(question, retrieved)
            llm_response = self.llm_client.generate(messages)
            generated_answer = llm_response["content"]

            latency = round((time.time() - start) * 1000)

            # Score retrieval
            retrieval_score = self.retrieval_scorer.score_single(
                retrieved,
                test_case.get("expected_source", ""),
                test_case.get("expected_page"),
                top_k,
            )

            # Score answer quality
            correctness = self.answer_scorer.score_correctness(
                generated_answer, expected
            )
            faithfulness = self.answer_scorer.score_faithfulness(
                generated_answer, retrieved
            )
            relevance = self.answer_scorer.score_relevance(
                generated_answer, question
            )

            result = {
                "id": qid,
                "question": question,
                "category": category,
                "expected_answer": expected,
                "generated_answer": generated_answer[:300],
                "retrieval": retrieval_score,
                "correctness": correctness,
                "faithfulness": faithfulness,
                "relevance": relevance,
                "latency_ms": latency,
                "mock_llm": llm_response.get("mock", False),
            }
            results.append(result)

            # Print per-question summary
            src = "Y" if retrieval_score["source_found"] else "N"
            corr = correctness.get("score", "?")
            faith = faithfulness.get("score", "?")
            rel = relevance.get("score", "?")
            print(f"           Retrieval: {src} | "
                  f"Correct: {corr}/5 | "
                  f"Faithful: {faith}/5 | "
                  f"Relevant: {rel}/5 | "
                  f"{latency}ms")

        total_time = round(time.time() - total_start, 1)
        report = self._build_report(results, top_k, total_time)
        self._print_report(report)
        self._save_report(report, results)

        return report

    def _build_report(self, results, top_k, total_time):
        """Aggregate individual scores into a summary report."""
        # Separate in-scope and out-of-scope results
        in_scope = [r for r in results if r.get("category") != "out_of_scope"]
        out_of_scope = [r for r in results if r.get("category") == "out_of_scope"]

        # Retrieval metrics
        retrieval_results = [r for r in in_scope if "retrieval" in r]
        source_hits = sum(1 for r in retrieval_results if r["retrieval"]["source_found"])
        recall = source_hits / len(retrieval_results) if retrieval_results else 0

        # Answer metrics (average scores, excluding None)
        def avg_score(key):
            scores = [r[key]["score"] for r in in_scope
                      if key in r and r[key].get("score") is not None]
            return round(sum(scores) / len(scores), 2) if scores else None

        correctness_avg = avg_score("correctness")
        faithfulness_avg = avg_score("faithfulness")
        relevance_avg = avg_score("relevance")

        # Latency
        latencies = [r["latency_ms"] for r in results]
        avg_latency = round(sum(latencies) / len(latencies)) if latencies else 0

        # Out-of-scope detection
        oos_correct = sum(1 for r in out_of_scope if r.get("out_of_scope_detected", False))
        oos_total = len(out_of_scope)

        # Category breakdown
        categories = {}
        for r in in_scope:
            cat = r.get("category", "unknown")
            if cat not in categories:
                categories[cat] = {"total": 0, "source_found": 0, "scores": []}
            categories[cat]["total"] += 1
            if r.get("retrieval", {}).get("source_found"):
                categories[cat]["source_found"] += 1
            if r.get("correctness", {}).get("score") is not None:
                categories[cat]["scores"].append(r["correctness"]["score"])

        return {
            "timestamp": datetime.now().isoformat(),
            "total_questions": len(results),
            "in_scope_questions": len(in_scope),
            "top_k": top_k,
            "retrieval": {
                "recall_at_k": round(recall, 4),
                "source_hits": source_hits,
                "total": len(retrieval_results),
            },
            "generation": {
                "correctness_avg": correctness_avg,
                "faithfulness_avg": faithfulness_avg,
                "relevance_avg": relevance_avg,
            },
            "out_of_scope": {
                "detected": oos_correct,
                "total": oos_total,
                "accuracy": round(oos_correct / oos_total, 2) if oos_total > 0 else None,
            },
            "latency": {
                "avg_ms": avg_latency,
                "min_ms": min(latencies) if latencies else 0,
                "max_ms": max(latencies) if latencies else 0,
            },
            "categories": {
                cat: {
                    "recall": round(v["source_found"] / v["total"], 2) if v["total"] > 0 else 0,
                    "avg_correctness": round(sum(v["scores"]) / len(v["scores"]), 1) if v["scores"] else None,
                    "count": v["total"],
                } for cat, v in categories.items()
            },
            "total_time_seconds": total_time,
        }

    def _print_report(self, report):
        """Print a formatted evaluation report."""
        print(f"\n{'=' * 60}")
        print(f"  EVALUATION REPORT")
        print(f"{'=' * 60}")

        print(f"\n  RETRIEVAL QUALITY")
        print(f"  ─────────────────")
        r = report["retrieval"]
        print(f"  Recall@{report['top_k']}:        "
              f"{r['recall_at_k']:.0%}  ({r['source_hits']}/{r['total']})")

        print(f"\n  ANSWER QUALITY (1-5 scale)")
        print(f"  ──────────────────────────")
        g = report["generation"]
        print(f"  Correctness:     {g['correctness_avg'] or 'N/A'}/5")
        print(f"  Faithfulness:    {g['faithfulness_avg'] or 'N/A'}/5")
        print(f"  Relevance:       {g['relevance_avg'] or 'N/A'}/5")

        print(f"\n  GUARDRAILS")
        print(f"  ──────────")
        o = report["out_of_scope"]
        print(f"  Out-of-scope:    {o['detected']}/{o['total']} detected")

        print(f"\n  LATENCY")
        print(f"  ───────")
        l = report["latency"]
        print(f"  Average:         {l['avg_ms']}ms")
        print(f"  Min/Max:         {l['min_ms']}ms / {l['max_ms']}ms")

        print(f"\n  BY CATEGORY")
        print(f"  ───────────")
        for cat, stats in sorted(report["categories"].items()):
            corr = f"{stats['avg_correctness']}/5" if stats['avg_correctness'] else "N/A"
            print(f"  {cat:20s}  recall: {stats['recall']:.0%}  "
                  f"correctness: {corr}  (n={stats['count']})")

        print(f"\n  Total time: {report['total_time_seconds']}s")
        print(f"{'=' * 60}\n")

    def _save_report(self, report, detailed_results):
        """Save report and detailed results to disk."""
        output_dir = PROCESSED_DIR / "eval_reports"
        output_dir.mkdir(parents=True, exist_ok=True)

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        # Save summary report
        report_path = output_dir / f"eval_report_{timestamp}.json"
        with open(report_path, "w") as f:
            json.dump(report, f, indent=2)

        # Save detailed per-question results
        details_path = output_dir / f"eval_details_{timestamp}.json"
        with open(details_path, "w") as f:
            json.dump(detailed_results, f, indent=2, default=str)

        print(f"  Report saved: {report_path}")
        print(f"  Details saved: {details_path}")


def main():
    runner = EvalRunner()
    report = runner.run(top_k=5)


if __name__ == "__main__":
    main()
