from __future__ import annotations
import re

STOPWORDS = set("""a an the and or but if then of to in on at by for with from as is are was were be been being it its
this that these those which who whom whose what when where why how do does did can could should would will may might
must about into over under between than so such not no yes also more most less very per via vs i you we they their our
your my me us he she his her them there here have has had get gets got use used using make makes made give gives given
explain describe tell say says paper papers text according main key""".split())

_TOKEN = re.compile(r"[a-z0-9]+")


def stem(w: str) -> str:
    """Very light suffix stripper (enough to match plural/-ing/-ed variants)."""
    for suf in ("ization", "ations", "ation", "ingly", "ing", "edly", "ies", "ed", "es", "ly", "s"):
        if w.endswith(suf) and len(w) - len(suf) >= 4:
            return w[: -len(suf)] + ("y" if suf == "ies" else "")
    return w


def tokenize(text: str, drop_stop: bool = True) -> list[str]:
    toks = _TOKEN.findall(text.lower())
    if drop_stop:
        toks = [t for t in toks if t not in STOPWORDS]
    return [stem(t) for t in toks]


def split_sentences(text: str) -> list[str]:
    return [s for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s]
