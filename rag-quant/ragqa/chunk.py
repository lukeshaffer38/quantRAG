"""Chunking strategies. Both record character offsets so retrieval can be scored
against known source passages regardless of how a document was split."""
from __future__ import annotations
import re

from .types import Chunk, Document

_WORD = re.compile(r"\S+")


def _windows(spans, max_words, overlap):
    if overlap >= max_words:
        raise ValueError("overlap must be smaller than max_words")
    step, i = max_words - overlap, 0
    while i < len(spans):
        yield spans[i:i + max_words]
        if i + max_words >= len(spans):
            break
        i += step


def chunk_section_aware(doc: Document, max_words: int = 220, overlap: int = 30) -> list[Chunk]:
    """Never crosses a section boundary; long sections are split with overlap.
    The heading is prepended to the indexed text so headings help retrieval."""
    out = []
    for si, sec in enumerate(doc.sections):
        spans = [(m.start() + sec.start, m.end() + sec.start)
                 for m in _WORD.finditer(doc.text[sec.start:sec.end])]
        for k, win in enumerate(_windows(spans, max_words, overlap)):
            s, e = win[0][0], win[-1][1]
            text = doc.text[s:e]
            out.append(Chunk(f"{doc.doc_id}:s{si}:{k}", doc.doc_id, doc.title, sec.heading, text,
                             f"{doc.title}. {sec.heading}. {text}", s, e, sec.page))
    return out


def chunk_fixed(doc: Document, max_words: int = 220, overlap: int = 30) -> list[Chunk]:
    """Baseline: fixed-size windows over the whole document, ignoring headings."""
    spans = [(m.start(), m.end()) for m in _WORD.finditer(doc.text)]
    out = []
    for k, win in enumerate(_windows(spans, max_words, overlap)):
        s, e = win[0][0], win[-1][1]
        sec = doc.section_at(s)
        text = doc.text[s:e]
        out.append(Chunk(f"{doc.doc_id}:f{k}", doc.doc_id, doc.title, sec.heading if sec else "",
                         text, f"{doc.title}. {text}", s, e, sec.page if sec else None))
    return out


STRATEGIES = {"section": chunk_section_aware, "fixed": chunk_fixed}


def chunk_corpus(docs: list[Document], strategy: str = "section", **kw) -> list[Chunk]:
    fn = STRATEGIES[strategy]
    return [c for d in docs for c in fn(d, **kw)]
