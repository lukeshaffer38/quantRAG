"""Evaluation harness. Retrieval is scored against known source sections: a retrieved chunk is
a hit when it is in the gold document and covers at least half of the gold section's text,
so results are comparable across chunking strategies."""
from __future__ import annotations
import json
import statistics
from itertools import product
from pathlib import Path

from .chunk import chunk_corpus
from .ingest import load_documents
from .pipeline import RAGPipeline
from .retrieve import Retriever

KS = (1, 3, 5)


def is_hit(chunk, gold_section, gold_doc: str) -> bool:
    if chunk.doc_id != gold_doc:
        return False
    overlap = min(chunk.end, gold_section.end) - max(chunk.start, gold_section.start)
    return overlap / (gold_section.end - gold_section.start) >= 0.5


def _gold_section(docs, gold):
    doc = docs[gold["doc"]]
    return next(s for s in doc.sections if s.heading == gold["heading"])


def retrieval_metrics(docs, questions, chunks, mode, embedder, depth=20):
    retr = Retriever(chunks, mode=mode, embedder=embedder)
    rows = []
    for q in questions:
        if not q["gold"]:
            continue
        gs = _gold_section(docs, q["gold"])
        hits = retr.search(q["question"], depth)
        rank = next((i for i, h in enumerate(hits, 1) if is_hit(h.chunk, gs, q["gold"]["doc"])), None)
        rows.append({"id": q["id"], "type": q["type"], "rank": rank})

    def recall(sub, k):
        return sum(1 for r in sub if r["rank"] and r["rank"] <= k) / len(sub)

    out = {"n": len(rows), "mrr": sum(1 / r["rank"] for r in rows if r["rank"]) / len(rows)}
    for k in KS:
        out[f"recall@{k}"] = recall(rows, k)
    for t in ("exact", "paraphrase"):
        sub = [r for r in rows if r["type"] == t]
        out[f"recall@5_{t}"] = recall(sub, 5)
    out["misses_at_5"] = [r["id"] for r in rows if not (r["rank"] and r["rank"] <= 5)]
    return out


def generation_metrics(docs, questions, chunks, embedder, generator, min_support):
    pipe = RAGPipeline(chunks, "hybrid", embedder, generator, top_k=5, min_support=min_support)
    ans_rows, unans_rows, lat, invalid = [], [], [], 0
    for q in questions:
        a = pipe.answer(q["question"])
        lat.append(a.latency_s)
        invalid += sum(1 for c in a.citations if c["chunk_id"] not in a.retrieved)
        if q["gold"]:
            gs = _gold_section(docs, q["gold"])
            by_id = {c.chunk_id: c for c in chunks}
            cited_gold = any(is_hit(by_id[c["chunk_id"]], gs, q["gold"]["doc"]) for c in a.citations)
            ans_rows.append({"answered": a.status == "answered", "cited_gold": cited_gold})
        else:
            unans_rows.append({"refused": a.status == "not_found"})
    n_a, n_u = len(ans_rows), len(unans_rows)
    return {
        "min_support": min_support,
        "answered_rate": sum(r["answered"] for r in ans_rows) / n_a,
        "gold_cited_rate": sum(r["cited_gold"] for r in ans_rows) / n_a,
        "refusal_rate_unanswerable": sum(r["refused"] for r in unans_rows) / n_u,
        "invalid_citations": invalid,
        "median_latency_ms": 1000 * statistics.median(lat),
        "n_answerable": n_a, "n_unanswerable": n_u,
    }


def run(papers="data/papers", questions="data/eval/questions.json", embedder="lsa",
        generator=None, min_support=0.6, out_dir="results"):
    docs_l = load_documents(papers)
    docs = {d.doc_id: d for d in docs_l}
    qs = json.loads(Path(questions).read_text())
    report = {"embedder": embedder, "retrieval": {}, "generation": None, "support_sweep": []}
    for strat, mode in product(("section", "fixed"), ("bm25", "dense", "hybrid")):
        chunks = chunk_corpus(docs_l, strat)
        report["retrieval"][f"{strat}/{mode}"] = {
            **retrieval_metrics(docs, qs, chunks, mode, embedder), "n_chunks": len(chunks)}
    chunks = chunk_corpus(docs_l, "section")
    from .generate import ExtractiveGenerator
    gen = generator or ExtractiveGenerator()
    report["generation"] = generation_metrics(docs, qs, chunks, embedder, gen, min_support)
    for ms in (0.3, 0.4, 0.5, 0.6, 0.7, 0.8):
        report["support_sweep"].append(generation_metrics(docs, qs, chunks, embedder, gen, ms))
    report["generator"] = gen.name
    out = Path(out_dir)
    out.mkdir(exist_ok=True)
    (out / "eval_results.json").write_text(json.dumps(report, indent=1))
    (out / "eval_results.md").write_text(to_markdown(report))
    return report


def to_markdown(r) -> str:
    L = [f"# Evaluation results\n", f"Dense embedder: `{r['embedder']}`; generator: `{r['generator']}`.\n",
         "## Retrieval (answerable questions)\n",
         "| chunking/retriever | chunks | recall@1 | recall@3 | recall@5 | MRR | recall@5 exact | recall@5 paraphrase |",
         "|---|---|---|---|---|---|---|---|"]
    for name, m in r["retrieval"].items():
        L.append(f"| {name} | {m['n_chunks']} | {m['recall@1']:.2f} | {m['recall@3']:.2f} | {m['recall@5']:.2f} | "
                 f"{m['mrr']:.2f} | {m['recall@5_exact']:.2f} | {m['recall@5_paraphrase']:.2f} |")
    g = r["generation"]
    L += ["", f"## End-to-end (hybrid, section chunks, min_support={g['min_support']})\n",
          f"- Answered {g['answered_rate']:.0%} of {g['n_answerable']} answerable questions; "
          f"a cited passage is the gold section for {g['gold_cited_rate']:.0%}.",
          f"- Refused {g['refusal_rate_unanswerable']:.0%} of {g['n_unanswerable']} out-of-collection questions.",
          f"- Invalid citations returned: {g['invalid_citations']}. Median latency: {g['median_latency_ms']:.0f} ms.",
          "", "## Refusal threshold sweep\n",
          "| min_support | answered | gold cited | refused (unanswerable) |", "|---|---|---|---|"]
    for s in r["support_sweep"]:
        L.append(f"| {s['min_support']} | {s['answered_rate']:.0%} | {s['gold_cited_rate']:.0%} | "
                 f"{s['refusal_rate_unanswerable']:.0%} |")
    return "\n".join(L) + "\n"
