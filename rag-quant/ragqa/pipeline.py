"""End-to-end pipeline: retrieve -> support check -> generate -> validate citations."""
from __future__ import annotations
import time
from dataclasses import dataclass, field, asdict

from .generate import ExtractiveGenerator, GenerationError
from .retrieve import Retriever
from .textutil import tokenize
from .types import Chunk
from .validate import validate


@dataclass
class Answer:
    question: str
    answer: str
    status: str                       # "answered" or "not_found"
    citations: list[dict] = field(default_factory=list)
    retrieved: list[str] = field(default_factory=list)       # chunk ids, best first
    flags: list[str] = field(default_factory=list)
    generator: str = ""
    latency_s: float = 0.0

    def to_dict(self) -> dict:
        return asdict(self)


def query_support(question: str, chunks: list[Chunk]) -> float:
    """Fraction of the question's content terms that appear somewhere in the retrieved text.
    Low support means retrieval found nothing relevant, so we refuse instead of guessing."""
    q = set(tokenize(question))
    if not q:
        return 0.0
    vocab = {t for c in chunks for t in tokenize(c.index_text)}
    return len(q & vocab) / len(q)


class RAGPipeline:
    def __init__(self, chunks: list[Chunk], mode: str = "hybrid", embedder: str = "lsa",
                 generator=None, top_k: int = 5, min_support: float = 0.6):
        self.chunks = chunks
        self.retriever = Retriever(chunks, mode=mode, embedder=embedder)
        self.generator = generator or ExtractiveGenerator()
        self.top_k, self.min_support = top_k, min_support
        self.fallback = ExtractiveGenerator()

    def answer(self, question: str) -> Answer:
        t0 = time.perf_counter()
        hits = self.retriever.search(question, self.top_k)
        ctx = [h.chunk for h in hits]
        ans = Answer(question, "", "not_found", retrieved=[c.chunk_id for c in ctx],
                     generator=self.generator.name)
        if not ctx or query_support(question, ctx) < self.min_support:
            ans.flags.append("low_retrieval_support")
            ans.answer = "I could not find this in the document collection."
            ans.latency_s = time.perf_counter() - t0
            return ans
        try:
            raw = self.generator.generate(question, ctx)
        except GenerationError as exc:
            ans.flags.append(f"llm_failed_used_extractive_fallback: {exc}")
            ans.generator = self.fallback.name
            raw = self.fallback.generate(question, ctx)
        v = validate(raw, len(ctx))
        ans.flags += [f"removed_invalid_citation {m}" for m in v.dropped_markers]
        ans.flags += [f"dropped_uncited_sentence: {s[:60]}" for s in v.dropped_sentences]
        if v.not_found:
            ans.answer = "I could not find this in the document collection."
        else:
            ans.status, ans.answer = "answered", v.text
            for n in v.cited:
                c = ctx[n - 1]
                ans.citations.append({"marker": f"C{n}", "chunk_id": c.chunk_id, "document": c.doc_title,
                                      "section": c.heading, "page": c.page, "passage": c.text})
        ans.latency_s = time.perf_counter() - t0
        return ans
