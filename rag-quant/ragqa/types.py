from __future__ import annotations
from dataclasses import dataclass, field


@dataclass
class Section:
    heading: str
    start: int          # char offsets into Document.text
    end: int
    page: int | None = None


@dataclass
class Document:
    doc_id: str
    title: str
    text: str
    sections: list[Section] = field(default_factory=list)

    def section_at(self, pos: int) -> Section | None:
        for s in self.sections:
            if s.start <= pos < s.end:
                return s
        return self.sections[-1] if self.sections else None


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    doc_id: str
    doc_title: str
    heading: str
    text: str            # what the LLM sees and what is shown as the citation
    index_text: str      # what the retrievers index (text plus title/heading context)
    start: int           # char offsets into Document.text (used by the evaluation)
    end: int
    page: int | None = None
