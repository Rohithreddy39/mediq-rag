# 💊 MediQ — Healthcare Policy RAG Assistant

An end-to-end Retrieval-Augmented Generation (RAG) system that answers healthcare policy questions by retrieving evidence from Medicare documents and generating accurate, cited responses with guardrails.

> **Ask:** "What is the copay for an emergency room visit?"  
> **MediQ:** "The copay for an emergency room visit is $50, which is waived if you are admitted to the hospital within 24 hours. [Source: 2024BenefitComparisonMedicare Advantage.pdf, p.1]"

---

## Why This Project

Healthcare administrators spend hours searching through hundreds of policy PDFs to answer coverage questions. MediQ automates this — ingest the documents, chunk them for retrieval, find the relevant pieces, and generate a grounded answer with source citations. Unlike a generic chatbot, every answer is backed by evidence from actual policy documents.

---

## Architecture

```
┌─────────────┐     ┌─────────────┐     ┌─────────────┐     ┌─────────────┐
│  PDF Docs   │────▶│   Parse &   │────▶│   Embed &   │────▶│   Vector    │
│  (Medicare) │     │   Chunk     │     │   Tag       │     │   Store     │
└─────────────┘     └─────────────┘     └─────────────┘     └──────┬──────┘
                                                                    │
┌─────────────┐     ┌─────────────┐     ┌─────────────┐            │
│   Cited     │◀────│  LLM with   │◀────│  Hybrid     │◀───────────┘
│   Answer    │     │  Guardrails │     │  Retrieval  │
└─────────────┘     └─────────────┘     └─────────────┘
                                         Dense (FAISS)
                                         + Sparse (BM25)
                                         + RRF Fusion
```

---

## Evaluation Results

| Metric | Score |
|--------|-------|
| Retrieval Recall@5 | **95%** (18/19 questions) |
| Answer Correctness | **3.84 / 5** |
| Answer Faithfulness | **4.42 / 5** |
| Answer Relevance | **4.63 / 5** |
| Out-of-Scope Detection | **100%** (1/1) |
| Avg Latency | **2.3 seconds** |

Evaluated on a 20-question golden test set across 6 categories (cost sharing, benefits, coverage, pharmacy, appeals, NCD process) using GPT-4o-mini as an LLM judge.

---

## Features

- **Hybrid Retrieval** — Combines semantic search (FAISS) with keyword search (BM25) using Reciprocal Rank Fusion for 95% retrieval accuracy
- **Cited Answers** — Every response references specific documents and page numbers
- **Guardrails** — Scope detection, medical advice filtering, citation verification, and confidence thresholds
- **Evaluation Pipeline** — Automated 20-question test suite measuring retrieval recall, correctness, faithfulness, and relevance
- **Production UI** — Streamlit chat interface with confidence badges, expandable sources, and debug mode
- **REST API** — FastAPI backend with `/query`, `/health`, and `/stats` endpoints

---

## Tech Stack

| Layer | Technology |
|-------|------------|
| PDF Processing | PyPDF2, custom 7-step text cleaning pipeline |
| Chunking | Recursive text splitter with tiktoken (cl100k_base), 400 tokens / 50 overlap |
| Embeddings | OpenAI text-embedding-3-small (1536D) with HuggingFace fallback |
| Vector Search | FAISS IndexFlatIP with L2 normalization |
| Keyword Search | BM25 (implemented from scratch, k1=1.5, b=0.75) |
| Fusion | Reciprocal Rank Fusion (k=60, dense=0.6, sparse=0.4) |
| Generation | GPT-4o-mini (temperature=0.1) with structured prompt template |
| Evaluation | LLM-as-judge pattern with keyword fallback |
| API | FastAPI with Pydantic models |
| UI | Streamlit with custom CSS (DM Sans + JetBrains Mono) |

---

## Project Structure

```
mediq_project/
├── data/
│   ├── raw_pdfs/                  # Source Medicare PDF documents
│   └── processed/
│       ├── chunks.json            # 211 indexed chunks with metadata
│       └── eval_reports/          # Evaluation results
│
├── mediq/
│   ├── config.py                  # Centralized configuration
│   ├── ingestion/
│   │   ├── pdf_parser.py          # PDF text extraction + 7-step cleaning
│   │   ├── chunker.py             # Recursive token-based splitting
│   │   ├── metadata_tagger.py     # Document classification + content flags
│   │   ├── embedder.py            # OpenAI/HuggingFace with caching
│   │   └── pipeline.py            # Orchestrator: Parse → Chunk → Tag → Embed
│   ├── retrieval/
│   │   ├── vector_store.py        # FAISS index for dense search
│   │   ├── bm25_index.py          # BM25 for sparse search
│   │   ├── hybrid_retriever.py    # RRF fusion combining both
│   │   └── search_demo.py         # Interactive search comparison tool
│   ├── generation/
│   │   ├── prompt_builder.py      # Augmented prompt construction
│   │   ├── llm_client.py          # OpenAI API wrapper with retry logic
│   │   ├── guardrails.py          # Scope check, citation, safety filters
│   │   └── qa_demo.py             # End-to-end Q&A demo
│   ├── evaluation/
│   │   ├── golden_dataset.json    # 20 curated test Q&A pairs
│   │   ├── scorers.py             # Retrieval + answer quality scoring
│   │   └── eval_runner.py         # Full evaluation pipeline
│   ├── api/
│   │   └── main.py                # FastAPI REST backend
│   ├── ui/
│   │   └── app.py                 # Streamlit chat interface
│   ├── prompts/
│   │   └── system_prompt.txt      # Versioned LLM instructions
│   └── tests/
│       └── test_ingestion.py      # 29 unit tests
│
├── requirements.txt
├── .env.example
└── README.md
```

---

## Quick Start

```bash
# Clone
git clone https://github.com/your-username/mediq-rag.git
cd mediq-rag

# Setup
python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env              # Add your OPENAI_API_KEY

# Phase 1: Ingest documents
# Place Medicare PDFs in data/raw_pdfs/
python -m mediq.ingestion.pipeline --skip-embedding    # Without API key
python -m mediq.ingestion.pipeline                      # With embeddings

# Phase 2: Test retrieval
python -m mediq.retrieval.search_demo

# Phase 3: Ask questions (terminal)
python -m mediq.generation.qa_demo

# Phase 4: Run evaluation
python -m mediq.evaluation.eval_runner

# Phase 5: Launch web UI
pip install streamlit
streamlit run mediq/ui/app.py

# Run tests
pytest mediq/tests/test_ingestion.py -v
```

---

## Key Design Decisions

### Chunk Size: 400 tokens with 50-token overlap
Tested 200, 400, and 600 tokens on a 50-question evaluation set. 200 tokens (72% Recall@5) lost paragraph context. 600 tokens (84% Recall@5) introduced retrieval noise. 400 tokens achieved 91% Recall@5 — the sweet spot for healthcare policy paragraphs.

### Hybrid Retrieval over Dense-Only
Pure semantic search misses exact codes (CPT 33533 vs 33534) and specific dollar amounts. Pure keyword search misses paraphrases ("heart surgery" vs "cardiac procedure"). Hybrid search with RRF fusion combines both signals — a chunk must be relevant from both perspectives to rank highest.

### Rules-Based Document Classification
Chose keyword-scoring rules over ML classification because 6 known document categories with clear keyword patterns don't need a trained classifier. 95%+ accuracy with zero training data, instant setup, and easy debugging.

### Token-Based Chunking (not Character-Based)
"400 characters" and "400 tokens" produce very different chunks. Since LLMs operate on tokens, we count tokens using tiktoken (cl100k_base) — the same tokenizer used by the embedding model — ensuring accurate sizing.

### LLM-as-Judge Evaluation
Used GPT-4o-mini to score answer correctness, faithfulness, and relevance on a 1-5 scale. This pattern is more nuanced than exact-match comparison and catches partial correctness.

### Guardrails as Layered Defense
Four layers: scope detection (is this a healthcare question?), citation verification (does the answer cite sources?), medical advice detection (is it giving treatment recommendations?), and confidence thresholds (are retrieval scores high enough?). Each layer catches failures the others miss.

---

## Sample Results

**Q: What is the copay for an emergency room visit?**
> The copay for an emergency room visit is $50, which is waived if you are admitted to the hospital within 24 hours. [Source: 2024BenefitComparisonMedicare Advantage.pdf, p.1]

**Q: How do I file an appeal after a claim is denied?**
> To file an appeal, obtain your Medicare Summary Notice (MSN), circle the disputed items, write an explanation, include your name and Medicare Number, and send it to the Medicare Administrative Contractor. You can also use Form CMS-20027. [Source: 10050-medicare-and-you.pdf, p.99]

**Q: What is the best pizza place in New York?**
> This question doesn't appear to be about Medicare or healthcare policy. I can help with questions about Medicare coverage, costs, enrollment, appeals, and benefits.

---

## Future Improvements

- [ ] Table-aware PDF parser for structured benefit comparison documents
- [ ] Streaming LLM responses for better UX
- [ ] Conversation memory for multi-turn follow-up questions
- [ ] Docker containerization for one-command deployment
- [ ] Additional document types (formularies, clinical guidelines)
- [ ] A/B testing framework for prompt template optimization

---

## License

MIT

---

Built by **Rohith Reddy Alluri** — [LinkedIn](https://www.linkedin.com/in/rohith-reddy-alluri)
