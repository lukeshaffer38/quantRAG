# ragqa: citation-grounded Q&A over quantitative finance documents

Retrieval-augmented generation pipeline (BM25 + embeddings, merged with reciprocal rank fusion) that answers
questions with citations to the exact source passage and rejects any citation that was not retrieved.
See **DESIGN.md** for the architecture, M2-vs-built comparison, results, and limitations.

**Easiest: the browser interface**
```bash
pip install -r requirements.txt
streamlit run app.py
```
It opens in your browser: type a question or click an example, upload your own PDFs in the sidebar, and open each cited passage to check it.

**Deploy it free on Streamlit Community Cloud**

At share.streamlit.io choose **Create app**, then:
- Repository: `lukeshaffer38/quantRAG`, Branch: `main`
- Main file path: `streamlit_app.py` (or `rag-quant/app.py`; both work)
- Advanced settings: Python 3.12 is a safe choice
- Optional: under Settings > Secrets add `ANTHROPIC_API_KEY = "your_key"` to use Claude. Without it the app quotes the documents directly.

**Command line**
```bash
python -m pytest -q
python -m ragqa ask "What is expected shortfall and why is it coherent?"
python -m ragqa eval
```

- Put your own documents (`.pdf`, `.md`, `.txt`) in `data/papers/` (`python scripts/fetch_papers.py <arxiv_id> ...` downloads arXiv PDFs).
  The 8 documents included are short synthetic study notes for demonstration, not published papers.
- `export ANTHROPIC_API_KEY=...` uses Claude for answers; without it the system uses an extractive fallback.
- `--embedder bge` uses `bge-small-en-v1.5` (needs `pip install sentence-transformers`); the default `lsa` works offline.
- Python API: `RAGPipeline(chunk_corpus(load_documents("data/papers"))).answer("...")`.
