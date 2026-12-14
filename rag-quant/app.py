"""Browser interface for ragqa.   Run:  streamlit run app.py"""
from __future__ import annotations

import os
import tempfile
from pathlib import Path

import streamlit as st

from ragqa.chunk import chunk_corpus
from ragqa.generate import ClaudeGenerator, ExtractiveGenerator
from ragqa.ingest import load_documents
from ragqa.pipeline import RAGPipeline

ROOT = Path(__file__).resolve().parent
SAMPLE_DIR = ROOT / "data" / "papers"
EXAMPLES = [
    "What is expected shortfall and why is it coherent?",
    "How does the GARCH(1,1) model forecast variance?",
    "Why do quotes get wider around earnings releases?",
    "What data mistakes make a backtest look better than real trading?",
    "How do credit default swaps work?",   # not in the collection: should be refused
]

st.set_page_config(page_title="Quant Papers Q&A", page_icon=None, layout="centered")


@st.cache_resource(show_spinner="Reading documents and building the search index...")
def build_pipeline(folder: str, mode: str, chunking: str, embedder: str, use_claude: bool):
    docs = load_documents(folder)
    chunks = chunk_corpus(docs, chunking)
    gen = ClaudeGenerator() if use_claude else ExtractiveGenerator()
    return RAGPipeline(chunks, mode, embedder, gen), docs, chunks


def save_uploads(files) -> str:
    """Write uploaded files into a stable temp folder (one per set of uploads)."""
    key = "_".join(sorted(f"{f.name}{f.size}" for f in files))
    folder = Path(tempfile.gettempdir()) / f"ragqa_uploads_{abs(hash(key))}"
    folder.mkdir(exist_ok=True)
    for f in files:
        (folder / f.name).write_bytes(f.getvalue())
    return str(folder)


# ---------------- sidebar: documents and options ----------------
with st.sidebar:
    st.header("Documents")
    uploads = st.file_uploader("Upload your own papers (PDF, .md, .txt)", type=["pdf", "md", "txt"],
                               accept_multiple_files=True)
    folder = save_uploads(uploads) if uploads else str(SAMPLE_DIR)
    st.caption("Using your uploads." if uploads else "Using the 8 built-in sample notes.")

    has_key = bool(os.environ.get("ANTHROPIC_API_KEY"))
    use_claude = st.toggle("Write answers with Claude", value=has_key, disabled=not has_key,
                           help="Needs ANTHROPIC_API_KEY set before launching. Otherwise the app "
                                "quotes the best-matching sentences directly.")
    if not has_key:
        st.caption("No API key found, so answers are quoted directly from the documents.")

    with st.expander("Advanced settings"):
        mode = st.selectbox("Retriever", ["hybrid", "bm25", "dense"])
        chunking = st.selectbox("Chunking", ["section", "fixed"])
        embedder = st.selectbox("Embeddings", ["lsa", "bge"],
                                help="'bge' needs: pip install sentence-transformers")

try:
    pipe, docs, chunks = build_pipeline(folder, mode, chunking, embedder, use_claude)
except Exception as exc:  # unreadable files, missing optional packages, etc.
    st.error(f"Could not load the documents: {exc}")
    st.stop()

with st.sidebar:
    st.metric("Documents loaded", len(docs))
    with st.expander("Show document list"):
        for d in docs:
            st.write(f"- {d.title} ({len(d.sections)} sections)")

# ---------------- main page ----------------
st.title("Ask questions about quant finance papers")
st.write("Every answer comes with the exact passage it came from, so you can check it. "
         "If the documents don't cover a question, the app says so instead of guessing.")

if "question" not in st.session_state:
    st.session_state.question = ""


def choose_example(text: str) -> None:
    """Clicking an example fills the box and runs it straight away."""
    st.session_state.question = text
    st.session_state.run_now = True


st.write("Try an example:")
cols = st.columns(2)
for i, ex in enumerate(EXAMPLES):
    cols[i % 2].button(ex, key=f"ex{i}", use_container_width=True, on_click=choose_example, args=(ex,))

with st.form("ask", clear_on_submit=False):
    q = st.text_input("Your question", key="question", placeholder="Type a question and press Enter")
    submitted = st.form_submit_button("Ask", type="primary")

run_now = st.session_state.pop("run_now", False)
if q.strip() and (submitted or run_now or q == st.session_state.get("last_q")):
    st.session_state.last_q = q
    with st.spinner("Searching..."):
        ans = pipe.answer(q.strip())
    if ans.status == "answered":
        st.subheader("Answer")
        st.write(ans.answer)
        st.subheader(f"Sources ({len(ans.citations)})")
        for c in ans.citations:
            page = f", page {c['page']}" if c["page"] else ""
            with st.expander(f"[{c['marker']}] {c['document']} > {c['section']}{page}", expanded=True):
                st.write(c["passage"])
    else:
        st.warning("I couldn't find this in the documents. Try rephrasing, or upload papers that cover it.")
    for f in ans.flags:
        if f.startswith("llm_failed"):
            st.info("Claude was unavailable, so this answer was quoted directly from the documents.")
    with st.expander("Details"):
        st.write(f"Answer written by: {ans.generator} · {ans.latency_s * 1000:.0f} ms")
        st.write("Passages retrieved:", ", ".join(ans.retrieved) or "none")
        if ans.flags:
            st.write("Notes:", "; ".join(ans.flags))
