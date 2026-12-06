"""Deterministic citation validation (no LLM). Answers cite context blocks as [C1], [C2], ...
Any marker that does not refer to a retrieved block is removed, and any sentence left with no
valid citation is dropped, so the system never shows an unsupported or fabricated citation."""
from __future__ import annotations
import re
from dataclasses import dataclass, field

from .textutil import split_sentences

MARK = re.compile(r"\[C(\d+)\]")
NOT_FOUND = "NOT_FOUND"


@dataclass
class Validation:
    text: str
    cited: list[int]                        # valid 1-based context indices, in order of first use
    not_found: bool = False
    dropped_markers: list[str] = field(default_factory=list)
    dropped_sentences: list[str] = field(default_factory=list)


def validate(raw: str, n_context: int) -> Validation:
    raw = (raw or "").strip()
    if not raw or raw.upper().startswith(NOT_FOUND):
        return Validation("", [], not_found=True)
    # Models often write "claim. [C1]"; move trailing markers in front of the full stop
    # so the marker stays attached to the sentence it supports.
    raw = re.sub(r"([.!?])\s*((?:\[C\d+\]\s*)+)(?=\s|$)", lambda m: " " + m.group(2).strip() + m.group(1), raw)
    kept, cited, bad_marks, bad_sents = [], [], [], []
    for sent in split_sentences(raw):
        marks = [int(m) for m in MARK.findall(sent)]
        good = [m for m in marks if 1 <= m <= n_context]
        bad_marks += [f"[C{m}]" for m in marks if m not in good]
        if not good:
            bad_sents.append(sent)
            continue
        cleaned = MARK.sub(lambda m: m.group(0) if 1 <= int(m.group(1)) <= n_context else "", sent)
        kept.append(re.sub(r"\s+([.,;])", r"\1", re.sub(r"\s{2,}", " ", cleaned)).strip())
        for m in good:
            if m not in cited:
                cited.append(m)
    if not kept:
        return Validation("", [], not_found=True, dropped_markers=bad_marks, dropped_sentences=bad_sents)
    return Validation(" ".join(kept), cited, False, bad_marks, bad_sents)
