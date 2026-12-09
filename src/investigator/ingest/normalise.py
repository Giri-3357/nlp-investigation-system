"""Text normalisation shared by all parsers.

Decisions (and why):
  * Unicode NFKC: folds non-breaking spaces, full-width digits and ligatures into plain
    characters, so "26,974" always looks the same to BM25 and to the number parser.
  * Curly quotes -> straight quotes, Unicode minus -> "-": the same word or number must
    produce the same token.
  * Numbers, signs, parentheses and case are kept: "(1,234)" is a negative number, and
    "Item 1A" or "NVDA" must stay findable. Lower-casing happens later, inside BM25.
  * Line structure is kept (paragraphs and table rows); runs of blank lines are collapsed.
"""
import re
import unicodedata

_SPACES = re.compile(r"[ \t  -​  　﻿]+")
_TRANSLATE = str.maketrans({
    "‘": "'", "’": "'", "“": '"', "”": '"',
    "−": "-", "­": "",            # minus sign, soft hyphen
})
# Bare page numbers ("12", "F-7", "iv") and navigation links, outside tables only.
_JUNK_LINE = re.compile(r"^(?:\d{1,3}|F-\d{1,3}|[ivxlc]{1,5}|(?i:page \d+(?: of \d+)?|table of contents|index))$")
TABLE_START, TABLE_END = "[TABLE]", "[/TABLE]"


def normalise_text(text):
    text = unicodedata.normalize("NFKC", text).translate(_TRANSLATE)
    out, blank, in_table = [], False, False
    for line in text.split("\n"):
        line = _SPACES.sub(" ", line).strip()
        if line == TABLE_START:
            in_table = True
        elif line == TABLE_END:
            in_table = False
        if not line:
            if not blank and out and not in_table:
                out.append("")
            blank = True
            continue
        if not in_table and _JUNK_LINE.match(line):
            continue
        out.append(line)
        blank = False
    return "\n".join(out).strip()
