"""Streamlit interface for CampusReady."""
import json
import os
import time
from pathlib import Path
import pandas as pd
import streamlit as st
from dotenv import load_dotenv
from src.chatbot import CampusReadyBot
from src.llm import LLMError

load_dotenv()
for _key in (
    "LLM_PROVIDER",
    "GROQ_API_KEY",
    "GROQ_MODEL",
    "HF_TOKEN",
    "HF_MODEL",
    "GEMINI_API_KEY",
    "GEMINI_MODEL",
    "OPENAI_API_KEY",
    "OPENAI_MODEL",
):
    if not os.getenv(_key):
        try:
            if _key in st.secrets:
                os.environ[_key] = str(st.secrets[_key])
        except Exception:
            pass

st.set_page_config(
    page_title="CampusReady — RAG Study Assistant",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
.hero-card {
    padding: 1.25rem 1.5rem;
    border-radius: 14px;
    border: 1px solid rgba(128, 128, 128, 0.22);
    background: linear-gradient(135deg, rgba(59, 130, 246, 0.10), rgba(16, 185, 129, 0.08));
    margin-bottom: 1rem;
}
.hero-title {
    font-size: 1.85rem;
    font-weight: 700;
    margin: 0 0 0.25rem 0;
}
.hero-sub {
    opacity: 0.85;
    margin: 0 0 0.75rem 0;
    font-size: 0.98rem;
}
.pill-row {
    display: flex;
    flex-wrap: wrap;
    gap: 0.45rem;
}
.pill {
    display: inline-block;
    padding: 0.22rem 0.65rem;
    border-radius: 999px;
    font-size: 0.78rem;
    font-weight: 600;
    border: 1px solid rgba(128, 128, 128, 0.28);
    background: rgba(128, 128, 128, 0.10);
}
.mode-badge-rag {
    display: inline-block;
    padding: 0.15rem 0.55rem;
    border-radius: 999px;
    font-size: 0.75rem;
    font-weight: 600;
    background: rgba(16, 185, 129, 0.16);
    border: 1px solid rgba(16, 185, 129, 0.4);
    margin-bottom: 0.4rem;
}
.mode-badge-base {
    display: inline-block;
    padding: 0.15rem 0.55rem;
    border-radius: 999px;
    font-size: 0.75rem;
    font-weight: 600;
    background: rgba(245, 158, 11, 0.15);
    border: 1px solid rgba(245, 158, 11, 0.4);
    margin-bottom: 0.4rem;
}
.panel-box {
    padding: 0.9rem 1rem;
    border-radius: 12px;
    border: 1px solid rgba(128, 128, 128, 0.22);
    background: rgba(128, 128, 128, 0.04);
}
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

STARTER_PROMPTS = [
    ("📅 Weekly Timetable", "How should I create a realistic weekly study timetable?"),
    ("🧠 Active Recall", "What is active recall, and how can I use it?"),
    ("📝 Two-Week Exam Plan", "How should I prepare for an exam over two weeks?"),
    ("👥 Group Study", "How can group study sessions be made productive?"),
    ("🔥 Avoiding Burnout", "How can I avoid burnout during a demanding semester?"),
    ("🚫 Out-of-Scope Test", "What is the exact midterm exam date for AIE417?"),
]


@st.cache_resource(show_spinner="Loading documents and embedding model...")
def get_bot():
    return CampusReadyBot()


try:
    bot = get_bot()
except Exception as exc:
    st.error(f"Could not initialize CampusReady: {exc}")
    st.info("Check the setup instructions in README.md and your .env file, then restart Streamlit.")
    st.stop()

if "messages" not in st.session_state:
    st.session_state.messages = []
if "pending_prompt" not in st.session_state:
    st.session_state.pending_prompt = None

with st.sidebar:
    st.markdown("### ⚙️ Controls")
    mode = st.radio(
        "Response mode",
        [
            "RAG Enabled (Grounded)",
            "Compare RAG vs. No RAG",
            "Without RAG (Baseline LLM)",
        ],
        index=0,
    )
    top_k = st.slider(
        "Retrieved chunks (Top-K)",
        min_value=1,
        max_value=8,
        value=4,
        disabled=(mode == "Without RAG (Baseline LLM)"),
        help="Number of most similar chunks retrieved via NumPy cosine similarity.",
    )
    if st.button("🗑️ Clear conversation", width="stretch"):
        st.session_state.messages = []
        st.session_state.pending_prompt = None
        st.rerun()

    st.divider()
    st.markdown("### 📦 RAG Pipeline")
    col_a, col_b = st.columns(2)
    col_a.metric("Documents", len(bot.documents))
    col_b.metric("Chunks", len(bot.chunks))
    st.caption(f"**Embeddings:** `all-MiniLM-L6-v2`")
    st.caption(f"**Similarity:** NumPy Cosine")
    st.caption(f"**LLM:** `{bot.llm.model}` ({bot.llm.provider.upper()})")

st.markdown(
    f"""
    <div class="hero-card">
        <div class="hero-title">🎓 CampusReady — RAG Study Assistant</div>
        <div class="hero-sub">
            Evidence-based academic planning, active recall, exam strategy, and burnout prevention grounded in a local curated knowledge base.
        </div>
        <div class="pill-row">
            <span class="pill">📄 {len(bot.documents)} Knowledge Docs</span>
            <span class="pill">🧩 {len(bot.chunks)} Overlapping Chunks</span>
            <span class="pill">📐 NumPy Cosine Top-{top_k}</span>
            <span class="pill">🤖 {bot.llm.model}</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

view = st.radio(
    "Workspace view",
    ["💬 Chatbot", "📚 Knowledge Base", "📊 Evaluation Results"],
    horizontal=True,
    label_visibility="collapsed",
)


def _render_sources(sources, expanded=False):
    if not sources:
        return
    with st.expander(f"🔎 Retrieved sources & cosine similarity ({len(sources)} chunks)", expanded=expanded):
        for rank, source in enumerate(sources, start=1):
            score = float(source["score"])
            c1, c2 = st.columns([3, 1])
            c1.markdown(f"**#{rank} · {source['source']}** (`{source['chunk_id']}`)")
            c2.markdown(f"**Cosine:** `{score:.3f}`")
            st.progress(max(0.0, min(1.0, score)))
            st.caption(source["text"])


def _render_assistant_message(message, expand_sources=False):
    if message.get("compare"):
        col1, col2 = st.columns(2)
        with col1:
            st.markdown(
                f'<span class="mode-badge-rag">✅ With RAG · Top-{message.get("top_k", 4)} · {message.get("rag_time", 0):.1f}s</span>',
                unsafe_allow_html=True,
            )
            with st.container(border=True):
                st.markdown(message["rag_answer"])
        with col2:
            st.markdown(
                f'<span class="mode-badge-base">⚡ Without RAG · Baseline · {message.get("base_time", 0):.1f}s</span>',
                unsafe_allow_html=True,
            )
            with st.container(border=True):
                st.markdown(message["non_rag_answer"])
        _render_sources(message.get("sources"), expanded=expand_sources)
    else:
        if message.get("rag_enabled", True):
            st.markdown(
                f'<span class="mode-badge-rag">✅ RAG Enabled · Top-{message.get("top_k", 4)} · {message.get("elapsed", 0):.1f}s</span>',
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                f'<span class="mode-badge-base">⚡ Without RAG · Baseline LLM · {message.get("elapsed", 0):.1f}s</span>',
                unsafe_allow_html=True,
            )
        st.markdown(message["content"])
        _render_sources(message.get("sources"), expanded=expand_sources)


if view == "💬 Chatbot":
    if not st.session_state.messages and not st.session_state.pending_prompt:
        st.markdown("#### Quick-try prompts")
        cols = st.columns(3)
        for idx, (label, q_text) in enumerate(STARTER_PROMPTS):
            if cols[idx % 3].button(label, key=f"starter_{idx}", width="stretch", help=q_text):
                st.session_state.pending_prompt = q_text
                st.rerun()

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            if message["role"] == "assistant":
                _render_assistant_message(message, expand_sources=False)
            else:
                st.markdown(message["content"])

    typed_prompt = st.chat_input("Ask about study timetables, active recall, exams, group work, or burnout...")
    prompt = typed_prompt or st.session_state.pending_prompt
    if st.session_state.pending_prompt:
        st.session_state.pending_prompt = None

    if prompt:
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            try:
                if mode == "Compare RAG vs. No RAG":
                    with st.spinner("Running RAG retrieval + generating both answers side-by-side..."):
                        t0 = time.perf_counter()
                        rag_res = bot.answer(prompt, use_rag=True, top_k=top_k)
                        rag_time = time.perf_counter() - t0
                        t1 = time.perf_counter()
                        base_res = bot.answer(prompt, use_rag=False)
                        base_time = time.perf_counter() - t1

                    msg_record = {
                        "role": "assistant",
                        "compare": True,
                        "top_k": top_k,
                        "rag_answer": rag_res["answer"],
                        "non_rag_answer": base_res["answer"],
                        "rag_time": rag_time,
                        "base_time": base_time,
                        "sources": rag_res["sources"],
                    }
                    _render_assistant_message(msg_record, expand_sources=True)
                    st.session_state.messages.append(msg_record)
                else:
                    use_rag = mode == "RAG Enabled (Grounded)"
                    with st.spinner("Searching knowledge base and generating answer..." if use_rag else "Generating baseline LLM answer..."):
                        t0 = time.perf_counter()
                        result = bot.answer(prompt, use_rag=use_rag, top_k=top_k)
                        elapsed = time.perf_counter() - t0

                    msg_record = {
                        "role": "assistant",
                        "compare": False,
                        "rag_enabled": use_rag,
                        "top_k": top_k,
                        "elapsed": elapsed,
                        "content": result["answer"],
                        "sources": result["sources"],
                    }
                    _render_assistant_message(msg_record, expand_sources=True)
                    st.session_state.messages.append(msg_record)
            except (LLMError, ValueError) as exc:
                st.error(str(exc))
            except Exception as exc:
                st.error(f"Unexpected error: {exc}")

elif view == "📚 Knowledge Base":
    st.subheader(f"Curated Knowledge Base ({len(bot.documents)} Documents · {len(bot.chunks)} Chunks)")
    chunk_counts = {}
    for chunk in bot.chunks:
        chunk_counts[chunk["source"]] = chunk_counts.get(chunk["source"], 0) + 1

    doc_names = [doc["source"] for doc in bot.documents]
    selected_name = st.selectbox("Select a document to inspect", doc_names)
    selected_doc = next(d for d in bot.documents if d["source"] == selected_name)
    doc_chunks = [c for c in bot.chunks if c["source"] == selected_name]

    m1, m2, m3 = st.columns(3)
    m1.metric("Word Count", len(selected_doc["text"].split()))
    m2.metric("Indexed Chunks", len(doc_chunks))
    m3.metric("File", selected_name)

    with st.container(border=True):
        st.markdown(selected_doc["text"])

    with st.expander(f"View {len(doc_chunks)} chunk(s) produced by paragraph-aware chunker"):
        for chunk in doc_chunks:
            st.markdown(f"**`{chunk['chunk_id']}`** ({len(chunk['text'].split())} words)")
            st.caption(chunk["text"])

    summary_df = pd.DataFrame([
        {
            "Document": d["source"],
            "Words": len(d["text"].split()),
            "Chunks": chunk_counts.get(d["source"], 0),
        }
        for d in bot.documents
    ])
    st.dataframe(summary_df, width="stretch", hide_index=True)

else:
    st.subheader("Paired RAG vs. Non-RAG Evaluation")
    eval_json = Path("evaluation/results/evaluation_results.json")
    if not eval_json.exists():
        st.info("No saved evaluation results found yet. Run `python evaluation/evaluate.py` to generate them.")
    else:
        rows = json.loads(eval_json.read_text(encoding="utf-8"))
        hits = sum(1 for r in rows if r.get("retrieval_hit_at_k"))
        top1_hits = sum(1 for r in rows if r.get("expected_source") == r.get("top_source"))
        mean_score = sum(r.get("top_score", 0.0) for r in rows) / len(rows) if rows else 0.0

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Questions Tested", len(rows))
        c2.metric("Retrieval Hit@4", f"{hits}/{len(rows)}")
        c3.metric("Top-1 Source Match", f"{top1_hits}/{len(rows)}")
        c4.metric("Mean Top-1 Cosine", f"{mean_score:.3f}")

        chart_df = pd.DataFrame([
            {"Question": f"Q{r['id']}", "Top-1 Similarity": r["top_score"]}
            for r in rows
        ]).set_index("Question")
        st.bar_chart(chart_df)

        table_df = pd.DataFrame([
            {
                "ID": r["id"],
                "Question": r["question"],
                "Top Source": r["top_source"],
                "Top Score": r["top_score"],
                "Hit@4": "Yes" if r.get("retrieval_hit_at_k") else "No",
                "RAG Improved": r.get("rag_improved", ""),
            }
            for r in rows
        ])
        st.dataframe(table_df, width="stretch", hide_index=True)

        selected_qid = st.selectbox(
            "Inspect paired RAG vs. Non-RAG answers",
            [r["id"] for r in rows],
            format_func=lambda qid: f"Q{qid}: {next(r['question'] for r in rows if r['id'] == qid)}",
        )
        row = next(r for r in rows if r["id"] == selected_qid)
        col1, col2 = st.columns(2)
        with col1:
            st.markdown("**✅ With RAG**")
            with st.container(border=True):
                st.markdown(row["rag_answer"])
        with col2:
            st.markdown("**⚡ Without RAG (Baseline LLM)**")
            with st.container(border=True):
                st.markdown(row["non_rag_answer"])
        st.caption(f"**Relevance:** {row['relevance_assessment']}")
        st.caption(f"**Correctness:** {row['correctness_assessment']}")
        st.caption(f"**RAG Improvement:** {row['rag_improved']}")
