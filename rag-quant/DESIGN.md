# Design Document: Citation-Grounded RAG Q&A over Quantitative Finance Documents (M3 prototype)

## 1. What was built
A working retrieval-augmented generation (RAG) pipeline that answers questions about a fixed document collection and cites the exact source passage for every claim. It runs as a command-line tool (`python -m ragqa ask "..."`) and as a Python function (`RAGPipeline(chunks).answer(question)`), which returns the answer, its citations, the retrieved chunk IDs, and any flags.

```
OFFLINE   papers (.pdf/.md/.txt) -> ingest (sections) -> chunk -> BM25 index + embedding index
ONLINE    question -> BM25 top-20 + dense top-20 -> RRF fusion -> top-5 chunks
                   -> support check (refuse if retrieval found nothing relevant)
                   -> generator (Claude, or extractive fallback) -> citation validator -> answer + citations
```

| Module | Role |
|---|---|
| `ragqa/ingest.py` | Loads `.md`, `.txt`, `.pdf` (PyMuPDF, headings detected from font size/weight, page numbers kept). Warns on pages with no extractable text. |
| `ragqa/chunk.py` | Section-aware chunker (never crosses a heading; about 220 words with 30-word overlap for long sections) and a fixed-size baseline. Chunks keep character offsets so the evaluation is chunking-independent. |
| `ragqa/retrieve.py` | BM25 (`rank_bm25`), dense retrieval with a pluggable embedder, and reciprocal rank fusion (RRF). |
| `ragqa/generate.py` | Prompt builder, `ClaudeGenerator` (Anthropic API, disk cache, retries), `ExtractiveGenerator` (no-LLM fallback). |
| `ragqa/validate.py` | Rule-based citation validator: removes invalid `[C#]` markers and drops sentences left without a valid citation. |
| `ragqa/pipeline.py` | Orchestration, refusal rule, fallback on LLM failure. |
| `ragqa/evaluate.py` | Retrieval metrics against known source sections, end-to-end metrics, refusal-threshold sweep. |
| `tests/` | 25 tests (chunking, fusion, validator, pipeline, PDF ingestion, Claude path with a fake client). |

## 2. How to run and inspect
```bash
pip install -r requirements.txt
python -m pytest -q                              # 25 tests
python -m ragqa ask "Why do quotes get wider around earnings releases?"
python -m ragqa demo                             # five sample questions (trace saved in results/demo_trace.txt)
python -m ragqa eval                             # regenerates results/eval_results.md and .json
export ANTHROPIC_API_KEY=...                     # switches the generator to Claude automatically
python -m ragqa ask "..." --generator claude --retriever hybrid --chunking section
```
Inspectable artifacts already in the repository: `results/demo_trace.txt` (executed traces), `results/eval_results.md` and `.json` (evaluation output), `data/eval/questions.json` (test set with gold sections).

## 3. How the system handles failures and bad data
- **Bad PDF extraction:** pages with no text are reported at ingestion; the PDF test checks headings, page numbers, and end-to-end citation on a generated PDF.
- **Retrieval finds nothing relevant:** if fewer than 60% of the question's content terms appear in the retrieved text, the system refuses ("could not find this") without calling the LLM. This saves cost and prevents answers built on irrelevant context.
- **LLM invents or misnumbers citations:** the validator removes markers that point to non-retrieved blocks and drops sentences with no valid citation. If nothing supported remains, the answer becomes "not found". This is tested with a fake client that returns a fabricated `[C42]`.
- **LLM/API failure:** the SDK retries up to 3 times; after that the pipeline falls back to the extractive generator and adds a flag. Tested with a client that raises an exception.
- **Repeat runs:** Claude responses are cached on disk by model and prompt, so evaluations are repeatable and cost nothing the second time.

## 4. Alignment with the M2 plan

| M2 plan | In this prototype | Status |
|---|---|---|
| Parser: PyMuPDF | PyMuPDF with heading detection | As planned |
| Section-aware chunks, about 300 tokens, overlap | 220 words (about 300 tokens), 30-word overlap | As planned |
| BM25 with `rank_bm25` | Same | As planned |
| Dense retrieval with `bge-small-en-v1.5` | `SentenceTransformerEmbedder` is implemented but **not run here** (no model download in the build environment). Results use an **LSA stand-in** (TF-IDF + truncated SVD). | **Deviation** |
| NumPy brute-force vector search | Same | As planned |
| RRF fusion, top-20 each, keep 5 | Same | As planned |
| Plain Python orchestration | Same | As planned |
| Claude generation | Implemented and unit-tested with a fake client; **not run against the live API** (no API key in the build environment). Results use the extractive fallback. | **Deviation** |
| Rule-based citation validator | Same | As planned |
| Evaluation harness (recall@k, MRR, citation validity) | Same, plus refusal metrics and a threshold sweep | As planned |
| 20 to 40 open-access papers | **8 synthetic study-note documents** (32 sections, about 2,500 words) written for this prototype. The loader handles real PDFs, but no papers have been ingested yet. | **Deviation** |
| 25+ test questions | 31 answerable (15 exact-term, 16 paraphrased) plus 6 out-of-collection | As planned |
| Refuse when context does not support an answer | Added an explicit retrieval-support check | Extension |

## 5. Results (`results/eval_results.md`)
Retrieval on the 31 answerable questions (hit = a chunk in the gold document covering at least half of the gold section):

| chunking / retriever | recall@1 | recall@5 | MRR |
|---|---|---|---|
| section / BM25 | 0.87 | 0.97 | 0.91 |
| section / dense (LSA) | 0.90 | 0.97 | 0.93 |
| section / hybrid | 0.90 | 0.97 | 0.93 |
| fixed / hybrid | 0.87 | 1.00 | 0.93 |

End-to-end (hybrid, section chunks, extractive generator): 90% of answerable questions answered (3 false refusals), a cited passage is the gold section for 87%, 5 of 6 out-of-collection questions refused, 0 invalid citations.

**M2 success criteria, honestly assessed**

| Criterion | Result |
|---|---|
| Hybrid recall@5 at least 0.85 | 0.97, but on a 32-chunk corpus where the top 5 is about 16% of everything, so this is close to a ceiling effect. |
| Hybrid beats the best single retriever | **Not demonstrated.** Hybrid ties dense on recall@5 and MRR here. The corpus is too small and too easy to separate the methods. |
| 100% of citations are retrieved chunks | Met (0 invalid), enforced by the validator. |
| At least 90% of claims supported (manual check) | **Not done.** |
| At least 4 of 5 out-of-collection questions refused | 5 of 6, but the refusal threshold was chosen after looking at these same questions. |
| Median latency under 5 s | About 2 ms for retrieval plus extractive answers. **LLM latency not measured.** |

## 6. Known limitations and failure cases
- **Test questions were written alongside the corpus**, so they favor it. Credible conclusions need questions written independently on real papers.
- **Refusal rule errors:** it wrongly refused 3 answerable paraphrased questions (q21, q23, q29: low word overlap with the passage) and wrongly answered "How does the Federal Reserve decide the discount rate?" because "rate" and "decide" appear in unrelated chunks. A term-coverage rule cannot tell topical from incidental overlap. With the real LLM, the `NOT_FOUND` instruction is a second line of defense, but that path is untested.
- **Retrieval miss:** q23 ("a gap between their buying and selling prices") misses the "bid-ask spread" section for every section-chunked retriever because the question shares almost no vocabulary with it. This is the kind of case a neural embedder should fix and the LSA stand-in cannot.
- The extractive fallback selects sentences by term overlap, so its answers can be incomplete or slightly off-point. It exists for offline use and failure recovery, not for quality.
- Not handled: equations, tables, figures, multi-turn conversation, live data.

## 7. Planned next steps
1. Ingest 20 to 40 real open-access papers (`scripts/fetch_papers.py`), spot-check extraction, and write at least 25 new questions with gold sections.
2. Run `--embedder bge` and the Claude generator with an API key; rerun `python -m ragqa eval --generator claude`.
3. Do the manual faithfulness check on 25 answers and measure real end-to-end latency.
4. Re-tune the refusal threshold on a held-out set of questions, and test a reranker if recall@5 falls below target on real papers.
