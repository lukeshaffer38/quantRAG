"""Load documents (.md, .txt, .pdf) into Document objects with section structure."""
from __future__ import annotations
import re
import statistics
from pathlib import Path

from .types import Document, Section

_WS = re.compile(r"[ \t]+")


def _clean(text: str) -> str:
    text = text.replace("\u00ad", "")                  # soft hyphens
    text = re.sub(r"-\n(?=[a-z])", "", text)            # de-hyphenate line breaks
    text = re.sub(r"\s*\n\s*", " ", text)
    return _WS.sub(" ", text).strip()


def _assemble(doc_id: str, title: str, parts: list[tuple[str, str, int | None]]) -> Document:
    """parts: (heading, body, page). Builds Document.text with section offsets."""
    text, sections, pos = "", [], 0
    for heading, body, page in parts:
        body = _clean(body)
        if not body:
            continue
        if text:
            text += "\n\n"
            pos += 2
        sections.append(Section(heading, pos, pos + len(body), page))
        text += body
        pos += len(body)
    return Document(doc_id, title, text, sections)


def load_markdown(path: Path) -> Document:
    title, parts, heading, buf = path.stem.replace("_", " ").title(), [], None, []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("# ") and not line.startswith("## "):
            title = line[2:].strip()
        elif line.startswith("## "):
            if heading is not None:
                parts.append((heading, " ".join(buf), None))
            heading, buf = line[3:].strip(), []
        else:
            buf.append(line)
    if heading is not None:
        parts.append((heading, " ".join(buf), None))
    elif buf:
        parts.append(("Full text", " ".join(buf), None))
    return _assemble(path.stem, title, parts)


def load_text(path: Path) -> Document:
    return _assemble(path.stem, path.stem.replace("_", " ").title(),
                     [("Full text", path.read_text(encoding="utf-8"), None)])


def load_pdf(path: Path) -> Document:
    """Heading detection from font size/weight (PyMuPDF). Pages with no extractable
    text are reported to stderr so bad extraction is visible rather than silent."""
    import sys
    import pymupdf
    lines = []   # (text, size, bold, page)
    with pymupdf.open(path) as pdf:
        for pno, page in enumerate(pdf, start=1):
            before = len(lines)
            for block in page.get_text("dict")["blocks"]:
                for ln in block.get("lines", []):
                    spans = [s for s in ln["spans"] if s["text"].strip()]
                    if not spans:
                        continue
                    txt = " ".join(s["text"].strip() for s in spans)
                    size = max(s["size"] for s in spans)
                    bold = all(bool(s["flags"] & 16) or "bold" in s["font"].lower() for s in spans)
                    lines.append((txt, size, bold, pno))
            if len(lines) == before:
                print(f"[ingest] warning: no text extracted from {path.name} page {pno}", file=sys.stderr)
    if not lines:
        return Document(path.stem, path.stem, "", [])
    body_size = statistics.median([round(l[1], 1) for l in lines for _ in range(max(1, len(l[0]) // 20))])
    title, parts, heading, buf, hpage = None, [], None, [], None
    for txt, size, bold, pno in lines:
        is_head = (size >= body_size * 1.12 or (bold and size >= body_size * 0.98)) \
            and len(txt.split()) <= 12 and not txt.endswith(".")
        if is_head and title is None and size > body_size * 1.3:
            title = txt
        elif is_head:
            if heading is not None or buf:
                parts.append((heading or "Introduction", " ".join(buf), hpage))
            heading, buf, hpage = txt, [], pno
        else:
            if heading is None and not buf:
                hpage = pno
            buf.append(txt)
    parts.append((heading or "Introduction", " ".join(buf), hpage))
    return _assemble(path.stem, title or path.stem, parts)


def load_documents(folder: str | Path) -> list[Document]:
    folder = Path(folder)
    loaders = {".md": load_markdown, ".txt": load_text, ".pdf": load_pdf}
    docs = [loaders[p.suffix.lower()](p) for p in sorted(folder.iterdir())
            if p.suffix.lower() in loaders]
    docs = [d for d in docs if d.text]
    if not docs:
        raise FileNotFoundError(f"No readable .md/.txt/.pdf documents in {folder}")
    return docs
