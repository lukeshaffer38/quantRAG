"""Command line: python -m ragqa {ask,eval,demo} ..."""
from __future__ import annotations
import argparse
import json
import sys

from .chunk import chunk_corpus
from .generate import ClaudeGenerator, ExtractiveGenerator, default_generator
from .ingest import load_documents
from .pipeline import RAGPipeline


def build_pipeline(args) -> RAGPipeline:
    docs = load_documents(args.papers)
    chunks = chunk_corpus(docs, args.chunking)
    gen = {"auto": default_generator, "claude": ClaudeGenerator, "extractive": ExtractiveGenerator}[args.generator]()
    return RAGPipeline(chunks, args.retriever, args.embedder, gen, args.top_k, args.min_support)


def render(a) -> str:
    lines = [f"Q: {a.question}", f"[{a.status}; generator={a.generator}; {a.latency_s * 1000:.0f} ms]", f"A: {a.answer}"]
    for c in a.citations:
        pg = f", p.{c['page']}" if c["page"] else ""
        lines.append(f"  [{c['marker']}] {c['document']} > {c['section']}{pg} ({c['chunk_id']})")
        lines.append(f"      \"{c['passage'][:160]}{'...' if len(c['passage']) > 160 else ''}\"")
    if a.flags:
        lines.append("  flags: " + "; ".join(a.flags))
    return "\n".join(lines)


def main(argv=None):
    p = argparse.ArgumentParser(prog="ragqa", description=__doc__)
    p.add_argument("command", choices=["ask", "eval", "demo"])
    p.add_argument("question", nargs="?")
    p.add_argument("--papers", default="data/papers")
    p.add_argument("--questions", default="data/eval/questions.json")
    p.add_argument("--retriever", choices=["bm25", "dense", "hybrid"], default="hybrid")
    p.add_argument("--chunking", choices=["section", "fixed"], default="section")
    p.add_argument("--embedder", choices=["lsa", "bge"], default="lsa")
    p.add_argument("--generator", choices=["auto", "claude", "extractive"], default="auto")
    p.add_argument("--top-k", type=int, default=5)
    p.add_argument("--min-support", type=float, default=0.6)
    p.add_argument("--json", action="store_true", help="print the answer as JSON")
    args = p.parse_args(argv)

    if args.command == "eval":
        from .evaluate import run, to_markdown
        gen = None if args.generator in ("auto", "extractive") else ClaudeGenerator()
        print(to_markdown(run(args.papers, args.questions, args.embedder, gen, args.min_support)))
        return 0
    pipe = build_pipeline(args)
    if args.command == "ask":
        if not args.question:
            p.error("ask needs a question")
        a = pipe.answer(args.question)
        print(json.dumps(a.to_dict(), indent=1) if args.json else render(a))
        return 0
    qs = [q["question"] for q in json.loads(open(args.questions).read())]
    for q in (qs[0], qs[3], qs[19], qs[-6], qs[-1]):
        print(render(pipe.answer(q)), "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
