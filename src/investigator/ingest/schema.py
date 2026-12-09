"""One schema for every format: downstream code never sees HTML, PDF or JSON again."""
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class Section:
    title: str                    # "Part II Item 7", "page 12", "10-K filed 2024-02-21 (FY2024 FY)"
    text: str                     # normalised text; tables wrapped in [TABLE] ... [/TABLE] lines
    page: Optional[int] = None    # PDFs only


@dataclass
class Document:
    doc_id: str
    format: str                   # html, pdf, json, txt
    meta: dict                    # the manifest row (ticker, cik, company, form, dates, url, sha256 ...)
    sections: list
    title: str = ""
    facts: list = field(default_factory=list)  # XBRL fact records (JSON company facts only)

    @property
    def n_chars(self):
        return sum(len(s.text) for s in self.sections)


@dataclass
class Chunk:
    chunk_id: str                 # "<doc_id>::<seq>"
    doc_id: str
    seq: int
    section: str
    page: Optional[int]
    kind: str                     # "text", "table" or "facts"
    header: str                   # "[NVIDIA Corp | 10-K | FY2024 | Part II Item 7]"
    body: str                     # the chunk's own words (used for NLI and verification)
    n_tokens: int

    @property
    def text(self):
        """What gets indexed: the context header plus the body."""
        return f"{self.header}\n{self.body}"
