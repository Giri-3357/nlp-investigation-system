"""Section-aware chunking with context headers (Step 2.2).

Design decisions (each is something to defend and, later, to measure in Step 8):
  * Chunks never cross a section boundary, so every chunk cites one section (or page).
  * Text is packed sentence by sentence up to `target_tokens`, never cutting a sentence;
    consecutive chunks overlap by up to `overlap_tokens` so a fact on a boundary survives.
  * Tables become their own chunks, rows grouped, with the header row repeated in each.
  * Every chunk gets a context header "[company | form | period | section]" because
    chunks rarely repeat the company name or the year, and both BM25 and embeddings need them.
"""
import math
import re

from .normalise import TABLE_END, TABLE_START
from .schema import Chunk

ABBREVIATIONS = {
    "inc", "corp", "co", "ltd", "llc", "plc", "no", "nos", "u.s", "e.g", "i.e", "etc", "vs", "approx",
    "mr", "mrs", "ms", "dr", "jan", "feb", "mar", "apr", "jun", "jul", "aug", "sep", "sept", "oct",
    "nov", "dec", "fig", "st", "n.a", "s.a", "dept", "est", "u.k", "a.m", "p.m",
}
_BOUNDARY = re.compile(r"(?:(?<=[.!?])|(?<=[.!?][\"')]))\s+(?=[A-Z0-9\"(\[•])")


def split_sentences(text):
    out = []
    for part in _BOUNDARY.split(text):
        part = part.strip()
        if not part:
            continue
        if out:
            last_word = out[-1].split()[-1].rstrip(".").lower()
            if last_word in ABBREVIATIONS or re.fullmatch(r"[a-z]", last_word):  # "Inc." / "J. Smith"
                out[-1] += " " + part
                continue
        out.append(part)
    return out


class TokenCounter:
    """Counts tokens with a real tokenizer if one is configured, otherwise estimates.

    The estimate (words x 1.3) reflects that English subword tokenizers produce roughly
    1.3 tokens per word; filings with many numbers produce more. Once you choose an
    embedding model (Step 3), set chunking.tokenizer so chunk sizes are exact.
    """

    def __init__(self, tokenizer_name=None):
        self.tokenizer = None
        if tokenizer_name:
            from transformers import AutoTokenizer
            self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)

    def __call__(self, text):
        if self.tokenizer is not None:
            return len(self.tokenizer.encode(text, add_special_tokens=False))
        return math.ceil(len(text.split()) * 1.3)


def make_header(meta, period_label, section_title):
    form = meta.get("form", "")
    if meta.get("exhibit_type"):
        form = f"{form} {meta['exhibit_type']}"
    if meta.get("source_type") == "xbrl_companyfacts":
        form = "XBRL facts"
    parts = [meta.get("company") or meta.get("ticker", ""), form, period_label, section_title]
    return "[" + " | ".join(p for p in parts if p) + "]"


class Chunker:
    def __init__(self, target_tokens=256, overlap_tokens=48, min_tokens=40, table_rows_per_chunk=25,
                 counter=None, **_ignored):
        if overlap_tokens >= target_tokens:
            raise ValueError("overlap_tokens must be smaller than target_tokens")
        self.target = target_tokens
        self.overlap = overlap_tokens
        self.min_tokens = min_tokens
        self.table_rows = table_rows_per_chunk
        self.count = counter or TokenCounter()

    # ------------------------------------------------------------------ public
    def chunk_document(self, doc, period_label=""):
        chunks = []
        for section in doc.sections:
            header = make_header(doc.meta, period_label, section.title)
            for kind, body in self.section_pieces(section.text, doc.format):
                seq = len(chunks)
                chunks.append(Chunk(
                    chunk_id=f"{doc.doc_id}::{seq:04d}", doc_id=doc.doc_id, seq=seq, section=section.title,
                    page=section.page, kind=kind, header=header, body=body, n_tokens=self.count(body)))
        return chunks

    def section_pieces(self, text, fmt="html"):
        """Yield (kind, body) pieces for one section, in reading order."""
        for kind, block in _blocks(text):
            if kind == "table":
                for body in self._pack_table(block):
                    yield "table", body
            elif fmt == "json":                      # one fact sentence per line, no overlap needed
                for body in self._pack(block, overlap=0):
                    yield "facts", body
            else:
                paragraphs = _paragraphs(block, join_lines=(fmt == "pdf"))
                sentences = [s for p in paragraphs for s in split_sentences(p)]
                for body in self._pack(sentences, overlap=self.overlap):
                    yield "text", body

    # ----------------------------------------------------------------- packing
    def _pack(self, units, overlap):
        units = [p for u in units for p in self._split_long(u)]
        packed = []                     # list of (units, number of carried-over overlap units)
        cur, carried, tokens = [], 0, 0
        for u in units:
            t = self.count(u)
            if cur and tokens + t > self.target and len(cur) > carried:
                packed.append((cur, carried))
                keep, kept = [], 0
                for prev in reversed(cur):
                    pt = self.count(prev)
                    if kept + pt > overlap:
                        break
                    keep.insert(0, prev)
                    kept += pt
                cur, carried, tokens = keep, len(keep), kept
            cur.append(u)
            tokens += t
        if cur and len(cur) > carried:
            packed.append((cur, carried))
        # A small final piece joins the previous chunk instead of standing alone.
        if len(packed) > 1:
            last, carried_last = packed[-1]
            new_units = last[carried_last:]
            if self.count(" ".join(new_units)) < self.min_tokens:
                prev_units, prev_carried = packed[-2]
                packed[-2:] = [(prev_units + new_units, prev_carried)]
        return [" ".join(units) for units, _ in packed]

    def _split_long(self, unit):
        """A single sentence longer than the target is cut at word boundaries."""
        if self.count(unit) <= self.target:
            return [unit]
        words = unit.split()
        step = max(1, int(len(words) * self.target / self.count(unit)))
        return [" ".join(words[i:i + step]) for i in range(0, len(words), step)]

    def _pack_table(self, rows):
        header, body_rows = rows[0], rows[1:]
        pieces, cur, tokens = [], [], self.count(header)
        for row in body_rows:
            t = self.count(row)
            if cur and (len(cur) >= self.table_rows or tokens + t > self.target):
                pieces.append([header] + cur)
                cur, tokens = [], self.count(header)
            cur.append(row)
            tokens += t
        if cur or not pieces:
            pieces.append([header] + cur)
        return ["\n".join(p) for p in pieces]


def _blocks(text):
    """Split section text into ('text', [lines]) and ('table', [rows]) blocks."""
    blocks, lines, rows, in_table = [], [], [], False
    for line in text.split("\n"):
        if line == TABLE_START:
            if lines:
                blocks.append(("text", lines))
            lines, rows, in_table = [], [], True
        elif line == TABLE_END:
            if rows:
                blocks.append(("table", rows))
            rows, in_table = [], False
        elif in_table:
            rows.append(line)
        else:
            lines.append(line)
    if rows:
        blocks.append(("table", rows))
    if lines:
        blocks.append(("text", lines))
    return [(k, b) for k, b in blocks if any(x.strip() for x in b)]


def _paragraphs(lines, join_lines):
    """HTML: each line is a paragraph. PDF: lines are visual lines; blank lines separate paragraphs."""
    if not join_lines:
        return [l for l in lines if l.strip()]
    paras, cur = [], []
    for line in lines:
        if line.strip():
            cur.append(line.strip())
        elif cur:
            paras.append(" ".join(cur))
            cur = []
    if cur:
        paras.append(" ".join(cur))
    return paras
