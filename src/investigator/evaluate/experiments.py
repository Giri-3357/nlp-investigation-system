"""Helpers for the design-choice experiments of requirement G (scripts/18_experiments.py).

Chunk size. Re-cutting every filing from scratch would mean parsing again; instead the stored
chunks (sentence-aligned, about 300 words) are split or merged into other sizes:

  0.5x  each chunk split in two at the sentence boundary nearest its middle (tables at a line)
  1x    the chunks as stored
  2x    two consecutive chunks of the same document and section joined
  4x    four consecutive chunks joined

Every size covers exactly the same text, so only the size changes. Relevance is decided the
same way as for the silver questions (the unit states the reported figure), recomputed for
each size.

A larger unit is more likely to contain the figure, so hit@k favours large chunks: the
reader then has to read more. The fair comparison is therefore at a fixed reading budget:
was the figure found within the first N words of the ranked results?
"""
import re

SENTENCE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9(\"$])")


def split_in_two(text, kind="text"):
    """Two halves of a chunk, cut at the sentence (or, for tables, line) boundary nearest the middle."""
    parts = text.split("\n") if kind == "table" else SENTENCE.split(text)
    parts = [p for p in parts if p.strip()]
    if len(parts) < 2:
        return [text]
    joiner = "\n" if kind == "table" else " "
    total, run, cut = sum(len(p) for p in parts), 0, 1
    best = None
    for i in range(1, len(parts)):
        run += len(parts[i - 1])
        gap = abs(run - total / 2)
        if best is None or gap < best:
            best, cut = gap, i
    return [joiner.join(parts[:cut]), joiner.join(parts[cut:])]


def chunk_variant(rows, factor):
    """Units of text for one size. rows: dicts with doc_id, section, kind, ticker, body, ordered by
    (doc_id, seq). Returns [(ticker, text)]."""
    if factor == 1:
        return [(r["ticker"], r["body"]) for r in rows]
    if factor == 0.5:
        return [(r["ticker"], half) for r in rows for half in split_in_two(r["body"], r["kind"])]
    n = int(factor)
    out, group, key = [], [], None
    for r in rows:
        k = (r["doc_id"], r["section"], r["kind"])
        if group and (k != key or len(group) == n):
            out.append((group[0]["ticker"], "\n".join(g["body"] for g in group)))
            group = []
        group.append(r)
        key = k
    if group:
        out.append((group[0]["ticker"], "\n".join(g["body"] for g in group)))
    return out


def words(text):
    return len(text.split())


def found_within_budget(ranked, relevant, lengths, budget):
    """1 if a relevant unit starts before `budget` words have been read down the ranking."""
    read = 0
    for i in ranked:
        if read >= budget:
            return 0.0
        if i in relevant:
            return 1.0
        read += lengths[i]
    return 0.0


def words_to_answer(ranked, relevant, lengths):
    """Words read down the ranking up to and including the first relevant unit (None if not found)."""
    read = 0
    for i in ranked:
        read += lengths[i]
        if i in relevant:
            return read
    return None
