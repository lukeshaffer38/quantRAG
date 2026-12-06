import pytest

pytest.importorskip("pymupdf")
reportlab = pytest.importorskip("reportlab")

from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas

from ragqa.chunk import chunk_corpus
from ragqa.ingest import load_documents
from ragqa.pipeline import RAGPipeline


def make_pdf(path):
    c = canvas.Canvas(str(path), pagesize=letter)
    y = 740
    def line(txt, font="Helvetica", size=10):
        nonlocal y
        c.setFont(font, size); c.drawString(72, y, txt); y -= size + 6
    line("A Study of Tail Risk Hedging", "Helvetica-Bold", 20); y -= 8
    line("Introduction", "Helvetica-Bold", 13)
    for t in ["Tail hedges are options bought to pay off during market crashes.",
              "They usually lose a small premium in calm years."]:
        line(t)
    y -= 8
    line("Cost of carry", "Helvetica-Bold", 13)
    for t in ["The premium paid for protection is a drag on returns,",
              "so the hedge must be sized against its annual carry cost."]:
        line(t)
    c.showPage()
    y = 740
    line("Results", "Helvetica-Bold", 13)
    line("Rolling put spreads reduced the maximum drawdown in the sample period.")
    c.save()


def test_pdf_sections_and_end_to_end(tmp_path):
    make_pdf(tmp_path / "tail_risk.pdf")
    docs = load_documents(tmp_path)
    d = docs[0]
    assert d.title == "A Study of Tail Risk Hedging"
    assert [s.heading for s in d.sections] == ["Introduction", "Cost of carry", "Results"]
    assert d.sections[2].page == 2
    pipe = RAGPipeline(chunk_corpus(docs, "section"), min_support=0.4)
    a = pipe.answer("How does the carry cost of the hedge affect returns?")
    assert a.status == "answered" and a.citations[0]["section"] == "Cost of carry"
    assert a.citations[0]["page"] == 1
