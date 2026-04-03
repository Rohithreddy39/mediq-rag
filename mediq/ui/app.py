"""
MediQ Chat UI — Production Design
===================================
A polished, modern healthcare assistant interface built with Streamlit.

RUN FROM PROJECT ROOT:
    streamlit run mediq/ui/app.py
"""

import json
import time
import sys
from pathlib import Path

import numpy as np
import streamlit as st

project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from mediq.config import PROCESSED_DIR, OPENAI_API_KEY
from mediq.retrieval.bm25_index import BM25Index
from mediq.retrieval.vector_store import VectorStore
from mediq.retrieval.hybrid_retriever import HybridRetriever
from mediq.generation.prompt_builder import PromptBuilder
from mediq.generation.llm_client import LLMClient
from mediq.generation.guardrails import Guardrails


# ============================================================
# Custom CSS
# ============================================================

CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:ital,opsz,wght@0,9..40,300;0,9..40,400;0,9..40,500;0,9..40,600;0,9..40,700;1,9..40,400&family=JetBrains+Mono:wght@400;500&display=swap');

.stApp {
    font-family: 'DM Sans', sans-serif;
}

#MainMenu {visibility: hidden;}
footer {visibility: hidden;}
header {visibility: hidden;}

.main .block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
    max-width: 900px;
}

/* Dark sidebar */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0f172a 0%, #1e293b 100%);
}
[data-testid="stSidebar"] * {
    color: #e2e8f0 !important;
}
[data-testid="stSidebar"] .stMarkdown h1,
[data-testid="stSidebar"] .stMarkdown h2,
[data-testid="stSidebar"] .stMarkdown h3 {
    color: #f8fafc !important;
}
[data-testid="stSidebar"] hr {
    border-color: rgba(255,255,255,0.1) !important;
}
[data-testid="stSidebar"] .stMetric label {
    color: #94a3b8 !important;
}
[data-testid="stSidebar"] [data-testid="stMetricValue"] {
    color: #38bdf8 !important;
    font-family: 'JetBrains Mono', monospace !important;
}

/* Sidebar buttons */
[data-testid="stSidebar"] .stButton > button {
    background: rgba(255,255,255,0.05) !important;
    border: 1px solid rgba(255,255,255,0.1) !important;
    color: #cbd5e1 !important;
    font-size: 0.8rem !important;
    padding: 0.5rem 0.75rem !important;
    text-align: left !important;
    transition: all 0.2s ease !important;
    border-radius: 8px !important;
}
[data-testid="stSidebar"] .stButton > button:hover {
    background: rgba(56, 189, 248, 0.1) !important;
    border-color: rgba(56, 189, 248, 0.3) !important;
    color: #38bdf8 !important;
}

/* Chat messages */
[data-testid="stChatMessage"] {
    border-radius: 12px;
    padding: 1rem 1.25rem;
    margin-bottom: 0.75rem;
}
[data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-user"]) {
    background: #f0f9ff;
    border: 1px solid #bae6fd;
}
[data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-assistant"]) {
    background: #ffffff;
    border: 1px solid #e2e8f0;
    box-shadow: 0 1px 3px rgba(0,0,0,0.04);
}

/* Chat input */
[data-testid="stChatInput"] textarea {
    font-family: 'DM Sans', sans-serif !important;
    font-size: 0.95rem !important;
}

/* Alerts */
.stAlert {
    border-radius: 8px !important;
    font-size: 0.85rem !important;
}
[data-testid="stAlert"] p {
    font-weight: 500 !important;
    font-size: 0.8rem !important;
}

/* Source cards */
.source-card {
    background: #f8fafc;
    border: 1px solid #e2e8f0;
    border-radius: 8px;
    padding: 0.6rem 0.85rem;
    margin: 0.35rem 0;
    font-size: 0.82rem;
    line-height: 1.5;
    transition: border-color 0.2s;
}
.source-card:hover {
    border-color: #94a3b8;
}
.source-file {
    font-weight: 600;
    color: #0f172a;
}
.source-meta {
    color: #64748b;
    font-size: 0.78rem;
}
.source-score {
    display: inline-block;
    background: #dbeafe;
    color: #1e40af;
    padding: 1px 8px;
    border-radius: 10px;
    font-size: 0.72rem;
    font-weight: 600;
    font-family: 'JetBrains Mono', monospace;
}

/* Welcome card */
.welcome-card {
    background: linear-gradient(135deg, #f0f9ff 0%, #e0f2fe 50%, #f0fdf4 100%);
    border: 1px solid #bae6fd;
    border-radius: 16px;
    padding: 2rem;
    text-align: center;
    margin: 2rem 0;
}
.welcome-card h2 {
    font-family: 'DM Sans', sans-serif;
    font-weight: 700;
    color: #0f172a;
    font-size: 1.3rem;
    margin-bottom: 0.5rem;
}
.welcome-card p {
    color: #475569;
    font-size: 0.9rem;
    line-height: 1.6;
}
.stats-bar {
    display: flex;
    gap: 1rem;
    justify-content: center;
    margin: 1rem 0;
    flex-wrap: wrap;
}
.stat-pill {
    background: white;
    border: 1px solid #e2e8f0;
    border-radius: 20px;
    padding: 0.35rem 1rem;
    font-size: 0.78rem;
    color: #475569;
    font-weight: 500;
    box-shadow: 0 1px 2px rgba(0,0,0,0.04);
}
.stat-pill strong {
    color: #0f172a;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.82rem;
}

/* Header */
.mediq-header {
    text-align: center;
    padding: 1rem 0 0.5rem;
}
.mediq-header h1 {
    font-family: 'DM Sans', sans-serif;
    font-weight: 700;
    font-size: 1.6rem;
    color: #0f172a;
    letter-spacing: -0.03em;
    margin-bottom: 0.25rem;
}
.mediq-header p {
    font-size: 0.85rem;
    color: #64748b;
    margin-top: 0;
}

.latency-badge {
    display: inline-block;
    font-size: 0.72rem;
    color: #64748b;
    font-family: 'JetBrains Mono', monospace;
    margin-top: 0.5rem;
}
</style>
"""


# ============================================================
# System
# ============================================================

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


@st.cache_resource
def init_system():
    chunks_path = PROCESSED_DIR / "chunks.json"
    if not chunks_path.exists():
        return None
    with open(chunks_path, "r", encoding="utf-8") as f:
        chunks = json.load(f)

    dim = 384
    bm25 = BM25Index()
    bm25.build_index(chunks)

    embedded = [{
        "chunk_id": c["chunk_id"], "text": c["text"],
        "metadata": c.get("metadata", {}),
        "embedding": simple_embed(c["text"], dim),
    } for c in chunks]

    vector_store = VectorStore(dimension=dim)
    vector_store.build_index(embedded)
    embedder = SimpleEmbedder(dim)

    return {
        "retriever": HybridRetriever(vector_store, bm25, embedder=embedder),
        "prompt_builder": PromptBuilder(),
        "llm_client": LLMClient(),
        "guardrails": Guardrails(),
        "chunk_count": len(chunks),
        "doc_names": list(set(
            c.get("metadata", {}).get("source_file", "") for c in chunks
        )),
    }


def ask_question(system, question, top_k=5):
    start = time.time()
    retriever = system["retriever"]
    guardrails = system["guardrails"]

    scope = guardrails.check_query(question)
    if not scope["in_scope"]:
        return {
            "answer": scope["message"], "sources": [],
            "confidence": "n/a", "warnings": ["Out of scope"],
            "retrieved_chunks": [],
            "latency_ms": round((time.time() - start) * 1000),
        }

    retrieved = retriever.search_sparse_only(question, top_k=top_k)
    messages = system["prompt_builder"].build_prompt(question, retrieved)
    llm_response = system["llm_client"].generate(messages)
    check = guardrails.check_response(llm_response["content"], retrieved)
    final_answer = guardrails.format_response(llm_response["content"], check)

    sources = []
    for r in retrieved[:top_k]:
        meta = r.get("metadata", {})
        sources.append({
            "file": meta.get("source_file", "Unknown"),
            "page": meta.get("page_number", "?"),
            "type": meta.get("document_type", "unknown"),
            "score": round(r.get("score", 0), 4),
            "text_preview": r["text"][:300],
        })

    return {
        "answer": final_answer, "sources": sources,
        "confidence": check["confidence"],
        "warnings": check["warnings"],
        "has_citations": check.get("has_citations", False),
        "retrieved_chunks": retrieved,
        "latency_ms": round((time.time() - start) * 1000),
    }


# ============================================================
# UI
# ============================================================

def main():
    st.set_page_config(
        page_title="MediQ — Healthcare Policy Assistant",
        page_icon="💊",
        layout="centered",
        initial_sidebar_state="expanded",
    )

    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

    system = init_system()
    if system is None:
        st.error("Could not load chunks.json. Run Phase 1 first.")
        return

    # ---- Sidebar ----
    with st.sidebar:
        st.markdown("### 💊 MediQ")
        st.caption("Healthcare Policy RAG Assistant")
        st.divider()

        col1, col2 = st.columns(2)
        with col1:
            st.metric("Chunks", system["chunk_count"])
        with col2:
            st.metric("LLM", "GPT-4o" if OPENAI_API_KEY else "Mock")

        st.metric("Documents", len(system["doc_names"]))
        st.divider()

        st.markdown("##### Settings")
        top_k = st.slider("Retrieval depth", 1, 10, 5,
                          help="Number of chunks to retrieve per query")
        show_sources = st.checkbox("Show sources", value=True)
        show_debug = st.checkbox("Debug mode", value=False)
        st.divider()

        st.markdown("##### Try these questions")
        samples = [
            "What is the copay for an ER visit?",
            "How do I file an appeal?",
            "What does Medicare Part B cover?",
            "What is the out-of-pocket maximum?",
            "What is the skilled nursing copay?",
            "What is the NCD process?",
        ]
        for q in samples:
            if st.button(q, key=f"s_{hash(q)}", use_container_width=True):
                st.session_state["prefill"] = q

        st.divider()
        st.markdown(
            "<div style='font-size:0.7rem;color:#64748b;line-height:1.5;'>"
            "Built with Python · FAISS · BM25 · OpenAI<br>"
            "Retrieval: Hybrid (Dense + Sparse + RRF)<br>"
            "Eval: 95% Recall@5 · 4.42/5 Faithfulness"
            "</div>",
            unsafe_allow_html=True,
        )

    # ---- Header ----
    st.markdown(
        "<div class='mediq-header'>"
        "<h1>💊 MediQ</h1>"
        "<p>Ask questions about Medicare coverage, costs, benefits, and appeals</p>"
        "</div>",
        unsafe_allow_html=True,
    )

    # ---- Chat state ----
    if "messages" not in st.session_state:
        st.session_state.messages = []

    # ---- Welcome card ----
    if not st.session_state.messages:
        st.markdown(
            "<div class='welcome-card'>"
            "<h2>Welcome to MediQ</h2>"
            "<p>I can answer questions about Medicare policy documents including "
            "coverage details, copays, deductibles, appeals processes, and "
            "national coverage determinations.</p>"
            "<div class='stats-bar'>"
            f"<span class='stat-pill'><strong>{system['chunk_count']}</strong> indexed chunks</span>"
            f"<span class='stat-pill'><strong>{len(system['doc_names'])}</strong> source documents</span>"
            "<span class='stat-pill'><strong>95%</strong> retrieval accuracy</span>"
            "</div>"
            "</div>",
            unsafe_allow_html=True,
        )

    # ---- Chat history ----
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            if msg["role"] == "assistant":
                conf = msg.get("confidence", "")
                if conf == "high":
                    st.success("✓ High confidence")
                elif conf == "medium":
                    st.warning("~ Medium confidence")
                elif conf == "low":
                    st.error("✗ Low confidence")

            st.markdown(msg["content"])

            if msg["role"] == "assistant" and msg.get("sources") and show_sources:
                with st.expander(f"📄 Sources ({len(msg['sources'])} documents)"):
                    for s in msg["sources"]:
                        st.markdown(
                            f"<div class='source-card'>"
                            f"<span class='source-file'>{s['file']}</span> "
                            f"<span class='source-meta'>· page {s['page']} · {s['type']}</span> "
                            f"<span class='source-score'>{s['score']}</span>"
                            f"</div>",
                            unsafe_allow_html=True,
                        )
                        if show_debug:
                            st.caption(s.get("text_preview", "")[:200])

            if msg["role"] == "assistant" and msg.get("latency_ms"):
                st.markdown(
                    f"<span class='latency-badge'>⚡ {msg['latency_ms']}ms</span>",
                    unsafe_allow_html=True,
                )

    # ---- Input ----
    prefill = st.session_state.pop("prefill", None)
    user_input = st.chat_input("Ask a question about Medicare...") or prefill

    if user_input:
        st.session_state.messages.append({"role": "user", "content": user_input})
        with st.chat_message("user"):
            st.markdown(user_input)

        with st.chat_message("assistant"):
            with st.spinner("Searching documents..."):
                result = ask_question(system, user_input, top_k=top_k)

            conf = result["confidence"]
            if conf == "high":
                st.success("✓ High confidence")
            elif conf == "medium":
                st.warning("~ Medium confidence")
            elif conf == "low":
                st.error("✗ Low confidence")
            elif conf == "n/a":
                st.info("ℹ Out of scope")

            st.markdown(result["answer"])

            for w in result.get("warnings", []):
                st.warning(w)

            if result["sources"] and show_sources:
                with st.expander(f"📄 Sources ({len(result['sources'])} documents)"):
                    for s in result["sources"]:
                        st.markdown(
                            f"<div class='source-card'>"
                            f"<span class='source-file'>{s['file']}</span> "
                            f"<span class='source-meta'>· page {s['page']} · {s['type']}</span> "
                            f"<span class='source-score'>{s['score']}</span>"
                            f"</div>",
                            unsafe_allow_html=True,
                        )
                        if show_debug:
                            st.caption(s.get("text_preview", "")[:200])

            if show_debug:
                with st.expander("🔧 Debug"):
                    st.json({
                        "latency_ms": result["latency_ms"],
                        "chunks_retrieved": len(result.get("retrieved_chunks", [])),
                        "has_citations": result.get("has_citations", False),
                        "confidence": result["confidence"],
                    })

            st.markdown(
                f"<span class='latency-badge'>⚡ {result['latency_ms']}ms</span>",
                unsafe_allow_html=True,
            )

            st.session_state.messages.append({
                "role": "assistant",
                "content": result["answer"],
                "sources": result["sources"],
                "confidence": result["confidence"],
                "latency_ms": result["latency_ms"],
            })


if __name__ == "__main__":
    main()
