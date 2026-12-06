import json
from pathlib import Path

import pytest

from ragqa.chunk import chunk_corpus, chunk_fixed, chunk_section_aware
from ragqa.evaluate import is_hit
from ragqa.generate import ClaudeGenerator, ExtractiveGenerator, GenerationError, build_prompt
from ragqa.ingest import load_documents
from ragqa.pipeline import RAGPipeline
from ragqa.retrieve import Retriever, rrf_fuse
from ragqa.validate import validate

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def docs():
    return load_documents(ROOT / "data" / "papers")


@pytest.fixture(scope="module")
def chunks(docs):
    return chunk_corpus(docs, "section")


# ---- ingestion & chunking ---------------------------------------------------------------
def test_ingest_finds_sections(docs):
    assert len(docs) == 8 and all(len(d.sections) == 4 for d in docs)
    d = next(x for x in docs if x.doc_id == "backtesting")
    s = d.sections[0]
    assert d.text[s.start:s.end].startswith("Look-ahead bias occurs")


def test_section_chunks_never_cross_sections(docs):
    for d in docs:
        for c in chunk_section_aware(d):
            sec = d.section_at(c.start)
            assert c.end <= sec.end and c.heading == sec.heading


def test_long_section_is_split_with_overlap(docs):
    d = docs[0]
    small = chunk_section_aware(d, max_words=40, overlap=10)
    assert len(small) > len(chunk_section_aware(d))
    a, b = small[0], small[1]
    assert b.start < a.end          # overlap


def test_fixed_chunks_cover_whole_text(docs):
    d = docs[0]
    cs = chunk_fixed(d, max_words=50, overlap=10)
    assert cs[0].start == 0 and cs[-1].end == len(d.text.rstrip())


def test_bad_overlap_rejected(docs):
    with pytest.raises(ValueError):
        chunk_section_aware(docs[0], max_words=10, overlap=10)


# ---- retrieval --------------------------------------------------------------------------
def test_rrf_prefers_items_ranked_well_in_both_lists():
    fused = rrf_fuse([[1, 2], [3, 2]])
    assert fused[0][0] == 2                         # appears in both lists, so it wins
    assert dict(fused)[1] == dict(fused)[3]         # symmetric rank-1 items tie


@pytest.mark.parametrize("mode", ["bm25", "dense", "hybrid"])
def test_exact_term_query_finds_gold(docs, chunks, mode):
    r = Retriever(chunks, mode)
    top = r.search("How does the GARCH(1,1) model forecast variance?", 3)
    vol = next(d for d in docs if d.doc_id == "volatility_estimation")
    gold = next(s for s in vol.sections if s.heading == "EWMA and GARCH models")
    assert any(is_hit(h.chunk, gold, "volatility_estimation") for h in top)


def test_empty_query_returns_nothing(chunks):
    assert Retriever(chunks, "bm25").search("the and of", 5) == []


# ---- citation validation ----------------------------------------------------------------
def test_validator_removes_fabricated_citation_and_uncited_sentence():
    v = validate("Delta is the hedge ratio [C1]. Gamma is huge [C9]. Vega is volatility sensitivity.", 3)
    assert v.text == "Delta is the hedge ratio [C1]." and v.cited == [1]
    assert "[C9]" in v.dropped_markers and len(v.dropped_sentences) == 2


def test_validator_keeps_valid_marker_when_one_is_invalid():
    v = validate("Costs matter [C1][C7].", 2)
    assert v.text == "Costs matter [C1]." and v.cited == [1]


def test_validator_handles_marker_after_full_stop():
    v = validate("Delta is the hedge ratio. [C1] Gamma is the change in delta. [C2]", 2)
    assert v.cited == [1, 2] and not v.dropped_sentences
    assert v.text == "Delta is the hedge ratio [C1]. Gamma is the change in delta [C2]."


@pytest.mark.parametrize("raw", ["NOT_FOUND", "", "  not_found because...", "Unsupported claim with no marker."])
def test_validator_not_found(raw):
    assert validate(raw, 3).not_found


# ---- pipeline ---------------------------------------------------------------------------
def test_pipeline_answers_with_valid_citations(chunks):
    a = RAGPipeline(chunks).answer("What is expected shortfall and why is it coherent?")
    assert a.status == "answered" and a.citations
    assert all(c["chunk_id"] in a.retrieved for c in a.citations)
    assert a.citations[0]["section"] == "Expected shortfall"


def test_pipeline_refuses_out_of_collection(chunks):
    a = RAGPipeline(chunks).answer("What is the recipe for sourdough bread?")
    assert a.status == "not_found" and "low_retrieval_support" in a.flags and not a.citations


class FakeClient:
    """Stands in for the Anthropic client so the Claude path is testable offline."""
    def __init__(self, text=None, exc=None):
        self.text, self.exc, self.calls = text, exc, 0
        self.messages = self

    def create(self, **kw):
        self.calls += 1
        if self.exc:
            raise self.exc
        assert "NOT_FOUND" in kw["system"] and kw["temperature"] == 0
        return type("R", (), {"content": [type("B", (), {"type": "text", "text": self.text})()]})()


def test_claude_path_validates_fabricated_citations(chunks, tmp_path):
    fake = FakeClient("Expected shortfall averages losses beyond VaR [C1]. It is invented [C42].")
    gen = ClaudeGenerator(client=fake, model="test-model", cache_path=tmp_path / "c.json")
    a = RAGPipeline(chunks, generator=gen).answer("What is expected shortfall and why is it coherent?")
    assert a.status == "answered" and "[C42]" not in a.answer
    assert any("C42" in f for f in a.flags)


def test_claude_failure_falls_back_to_extractive(chunks, tmp_path):
    gen = ClaudeGenerator(client=FakeClient(exc=RuntimeError("boom")), model="m", cache_path=tmp_path / "c.json")
    a = RAGPipeline(chunks, generator=gen).answer("What is expected shortfall and why is it coherent?")
    assert a.status == "answered" and a.generator == "extractive"
    assert any(f.startswith("llm_failed") for f in a.flags)


def test_claude_responses_are_cached(chunks, tmp_path):
    fake = FakeClient("Kelly sizing maximizes growth [C1].")
    gen = ClaudeGenerator(client=fake, model="m", cache_path=tmp_path / "c.json")
    ctx = chunks[:2]
    gen.generate("q?", ctx); gen.generate("q?", ctx)
    assert fake.calls == 1
    assert ClaudeGenerator(client=fake, model="m", cache_path=tmp_path / "c.json").generate("q?", ctx)
    assert fake.calls == 1


def test_prompt_contains_numbered_blocks(chunks):
    p = build_prompt("Why?", chunks[:2])
    assert "[C1]" in p and "[C2]" in p and "Question: Why?" in p


# ---- evaluation data --------------------------------------------------------------------
def test_eval_questions_reference_real_sections(docs):
    by_id = {d.doc_id: d for d in docs}
    qs = json.loads((ROOT / "data/eval/questions.json").read_text())
    assert sum(1 for q in qs if q["gold"]) >= 25
    for q in qs:
        if q["gold"]:
            assert any(s.heading == q["gold"]["heading"] for s in by_id[q["gold"]["doc"]].sections)
