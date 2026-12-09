"""Format-specific parsers (Step 2.1). Each returns a Document whose sections hold normalised text.

Supported source types:
  html  SEC filings and exhibits (10-K, 10-Q, 8-K EX-99.x), inline XBRL included
  pdf   annual / sustainability reports collected by hand
  json  SEC XBRL "company facts" (structured facts -> fact table + readable sentences)
  txt   plain-text filings;  docx  optional fourth format
"""
import json
import re
from collections import Counter, defaultdict
from datetime import date
from pathlib import Path

from bs4 import BeautifulSoup, NavigableString

from ..acquire.edgar import base_form
from ..config import absolute_from_root
from .normalise import TABLE_END, TABLE_START, normalise_text
from .schema import Document, Section

# ----------------------------------------------------------------------------- HTML
BLOCK_TAGS = ["p", "div", "tr", "li", "ul", "ol", "h1", "h2", "h3", "h4", "h5", "h6",
              "section", "article", "dt", "dd", "pre", "blockquote", "center", "hr"]
HIDDEN = re.compile(r"display\s*:\s*none", re.I)
BULLETS = {"•", "●", "◦", "▪", "■", "·", "-", "–", "—", "o"}
PREFIX_CELLS = {"$", "(", "$(", "€", "£"}           # belong to the next cell
SUFFIX_CELLS = {")", "%", ")%", "%)"}                           # belong to the previous cell

ITEM_RE = re.compile(
    r"^item\s*(1a|1b|1c|1|2|3|4|5|6|7a|7|8|9a|9b|9c|9|10|11|12|13|14|15|16)\s*(?:[.:\-–—]|\s|$)(.{0,150})$",
    re.I)
PART_RE = re.compile(r"^part\s+(iv|iii|ii|i)\b\.?(.{0,100})$", re.I)


def parse_html(path, meta):
    soup = BeautifulSoup(Path(path).read_bytes(), "lxml")
    title = soup.title.get_text(" ", strip=True) if soup.title else ""

    # 1. Remove what a reader never sees: scripts, styles, the hidden inline-XBRL header.
    for tag in soup.find_all(["script", "style", "head", "noscript"]):
        tag.decompose()
    for tag in soup.find_all(lambda t: t.name == "ix:header"):
        tag.decompose()
    for tag in soup.find_all(style=HIDDEN):
        tag.decompose()

    # 2. Tables -> marked blocks of " | "-separated rows (innermost tables first).
    for table in reversed(soup.find_all("table")):
        table.replace_with(NavigableString(table_to_text(table)))

    # 3. Line breaks only at block boundaries, so inline spans stay in one sentence.
    for br in soup.find_all("br"):
        br.replace_with("\n")
    for tag in soup.find_all(BLOCK_TAGS):
        tag.insert_before("\n")
        tag.insert_after("\n")

    text = normalise_text(soup.get_text())
    if base_form(meta.get("form", "")) in ("10-K", "10-Q"):
        sections = split_items(text)
    else:
        sections = [Section(meta.get("exhibit_type") or "Full text", text)]
    return Document(meta["doc_id"], "html", meta, sections, title=title or meta.get("title", ""))


def table_rows(table):
    """Cells as text, with '$', '(' , ')' and '%' cells glued to their numbers."""
    rows = []
    for tr in table.find_all("tr"):
        merged, carry = [], ""
        for cell in tr.find_all(["td", "th"]):
            c = cell.get_text(" ", strip=True)
            if not c:
                continue
            if c in PREFIX_CELLS:
                carry += c
            elif c in SUFFIX_CELLS and merged:
                merged[-1] += c
            else:
                merged.append(carry + c)
                carry = ""
        if carry:
            merged.append(carry)
        if merged:
            rows.append(merged)
    return rows


def table_to_text(table):
    rows = table_rows(table)
    if not rows:
        return "\n"
    # Layout tables (one row, or one column, or bullet + text) are really paragraphs.
    if len(rows) == 1 or all(len(r) == 1 for r in rows):
        return "\n" + "\n".join(" ".join(r) for r in rows) + "\n"
    if all(len(r) == 2 and r[0] in BULLETS for r in rows):
        return "\n" + "\n".join(f"• {r[1]}" for r in rows) + "\n"
    body = "\n".join(" | ".join(r) for r in rows)
    return f"\n{TABLE_START}\n{body}\n{TABLE_END}\n"


def split_items(text):
    """Split a 10-K/10-Q into 'Part X Item Y' sections.

    Item headings appear twice: in the table of contents and in the body. We
    (1) drop a leading run of five or more tiny sections (a table of contents written
    as text; TOCs written as tables are already skipped), then (2) keep the longest
    occurrence of each heading. The run must start at the first heading: Part III
    items 10-14 are often tiny too ("incorporated by reference"), and must stay.
    """
    lines = text.split("\n")
    marks, part, in_table = [], None, False
    for i, line in enumerate(lines):
        if line == TABLE_START:
            in_table = True
        elif line == TABLE_END:
            in_table = False
        if in_table:
            continue
        m = PART_RE.match(line)
        if m:
            part = m.group(1).upper()
            continue
        m = ITEM_RE.match(line)
        if m:
            num = m.group(1).upper()
            marks.append((i, f"Part {part} Item {num}" if part else f"Item {num}"))
    if not marks:
        return [Section("Full text", text)]

    def lines_between(i, j):
        chunk = lines[i:j]
        while chunk and (not chunk[-1].strip() or PART_RE.match(chunk[-1])):
            chunk = chunk[:-1]  # a "PART II" line belongs to the next section, not this one
        return "\n".join(chunk).strip()

    bodies = []
    for k, (i, title) in enumerate(marks):
        j = marks[k + 1][0] if k + 1 < len(marks) else len(lines)
        bodies.append((title, lines_between(i, j)))

    # (1) table of contents as plain text: a leading run of tiny sections
    lead = 0
    while lead < len(bodies) and len(bodies[lead][1]) < 200:
        lead += 1
    toc = set(range(lead)) if 5 <= lead < len(bodies) else set()

    # (2) longest occurrence of each heading
    best = {}
    for k, (title, text_k) in enumerate(bodies):
        if k in toc:
            continue
        if title not in best or len(text_k) > len(bodies[best[title]][1]):
            best[title] = k

    front_end = marks[min(best.values())][0] if best else len(lines)
    front = lines_between(0, front_end)
    sections = [Section("Front matter", front)] if front else []
    sections += [Section(bodies[k][0], bodies[k][1]) for k in sorted(best.values())]
    return sections


# ------------------------------------------------------------------------------ PDF
def parse_pdf(path, meta):
    import pdfplumber

    with pdfplumber.open(path) as pdf:
        pages = [(i + 1, page.extract_text() or "") for i, page in enumerate(pdf.pages)]
    pages = strip_running_lines(pages)
    sections = []
    for number, text in pages:
        text = re.sub(r"([a-z])-\n([a-z])", r"\1\2", text)   # re-join hyphenated line breaks
        text = normalise_text(text)
        if text:
            sections.append(Section(f"page {number}", text, page=number))
    if not sections:
        raise ValueError(f"{path}: no extractable text (scanned PDF? it would need OCR)")
    return Document(meta["doc_id"], "pdf", meta, sections, title=meta.get("title", ""))


def strip_running_lines(pages, edge=2, min_share=0.5):
    """Remove headers/footers: lines in the top or bottom `edge` lines of most pages.

    Digits are masked so "Annual Report 2023 | 14" and "... | 15" count as the same line.
    """
    if len(pages) < 3:
        return pages
    key = lambda s: re.sub(r"\d+", "#", s.strip().lower())
    counts = Counter()
    split = [(n, [l for l in t.split("\n") if l.strip()]) for n, t in pages]
    for _, lines in split:
        counts.update({key(l) for l in lines[:edge] + lines[-edge:]})
    running = {k for k, c in counts.items() if c >= max(3, min_share * len(pages))}
    out = []
    for n, lines in split:
        keep = [l for i, l in enumerate(lines)
                if not ((i < edge or i >= len(lines) - edge) and key(l) in running)]
        out.append((n, "\n".join(keep)))
    return out


# ----------------------------------------------------------------- XBRL company facts
UNIT_TEXT = {"USD": "USD", "USD/shares": "USD per share", "shares": "shares", "pure": ""}


def parse_companyfacts(path, meta, key_tags, filed_from=None, filed_to=None):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    entity = data.get("entityName") or meta.get("company", "")
    cik = int(data.get("cik") or meta.get("cik") or 0)

    facts = []
    for taxonomy, tags in (data.get("facts") or {}).items():
        for tag, body in tags.items():
            label = body.get("label") or tag
            for unit, entries in (body.get("units") or {}).items():
                for e in entries:
                    facts.append({
                        "cik": cik, "ticker": meta.get("ticker", ""), "taxonomy": taxonomy, "tag": tag,
                        "label": label, "unit": unit, "period_start": e.get("start"), "period_end": e.get("end"),
                        "val": e.get("val"), "accn": e.get("accn"), "fy": e.get("fy"), "fp": e.get("fp"),
                        "form": e.get("form"), "filed": e.get("filed"), "frame": e.get("frame"),
                    })

    # Readable sentences for key metrics, grouped by the filing that reported them.
    wanted = set(key_tags)
    by_filing = defaultdict(set)
    for f in facts:
        if f["taxonomy"] != "us-gaap" or f["tag"] not in wanted:
            continue
        if base_form(f["form"] or "") not in ("10-K", "10-Q"):
            continue
        filed = f["filed"] or ""
        if (filed_from and filed < filed_from) or (filed_to and filed > filed_to):
            continue
        by_filing[(filed, f["form"], f["accn"], f["fy"], f["fp"])].add(fact_sentence(entity, f))

    sections = []
    for (filed, form, accn, fy, fp), sentences in sorted(by_filing.items(), key=lambda kv: (kv[0][0], kv[0][2] or "")):
        sections.append(Section(f"{form} filed {filed} (fiscal {fy} {fp}, accession {accn})",
                                "\n".join(sorted(sentences))))
    doc = Document(meta["doc_id"], "json", meta, sections, title=f"{entity} XBRL company facts", facts=facts)
    return doc


def fact_sentence(entity, f):
    val = f["val"]
    if isinstance(val, (int, float)) and float(val).is_integer() and abs(val) >= 1000:
        value = f"{int(val):,}"
    else:
        value = str(val)
    unit = UNIT_TEXT.get(f["unit"], f["unit"])
    if f["period_start"]:
        months = round((date.fromisoformat(f["period_end"]) - date.fromisoformat(f["period_start"])).days / 30.44)
        period = f"for the {months} months from {f['period_start']} to {f['period_end']}"
    else:
        period = f"as of {f['period_end']}"
    return (f"{entity} reported {f['label']} of {value} {unit} {period} "
            f"(XBRL {f['tag']}; {f['form']} filed {f['filed']}; fiscal {f['fy']} {f['fp']}).").replace("  ", " ")


# ------------------------------------------------------------------ TXT and DOCX
def parse_text(path, meta):
    raw = Path(path).read_text(encoding="utf-8", errors="replace")
    if "<html" in raw[:5000].lower():
        return parse_html(path, meta)
    text = normalise_text(re.sub(r"<[^>]+>", " ", raw))     # strip SGML wrappers of old filings
    sections = split_items(text) if base_form(meta.get("form", "")) in ("10-K", "10-Q") else [Section("Full text", text)]
    return Document(meta["doc_id"], "txt", meta, sections, title=meta.get("title", ""))


def parse_docx(path, meta):
    import docx  # python-docx

    d = docx.Document(str(path))
    sections, title, lines = [], "Full text", []
    for p in d.paragraphs:
        if p.style is not None and p.style.name.lower().startswith("heading") and p.text.strip():
            if lines:
                sections.append(Section(title, normalise_text("\n".join(lines))))
            title, lines = p.text.strip(), []
        else:
            lines.append(p.text)
    for t in d.tables:
        rows = [[c.text.strip() for c in r.cells if c.text.strip()] for r in t.rows]
        rows = [r for r in rows if r]
        if rows:
            lines += [TABLE_START, *[" | ".join(r) for r in rows], TABLE_END]
    if lines:
        sections.append(Section(title, normalise_text("\n".join(lines))))
    return Document(meta["doc_id"], "docx", meta, sections, title=meta.get("title", ""))


# ------------------------------------------------------------------------ dispatch
def parse_document(meta, cfg):
    path = absolute_from_root(cfg, meta["path"])
    fmt = meta["format"]
    if fmt == "html":
        return parse_html(path, meta)
    if fmt == "pdf":
        return parse_pdf(path, meta)
    if fmt == "json" and meta.get("source_type") == "xbrl_companyfacts":
        c = cfg["corpus"]
        return parse_companyfacts(path, meta, cfg["xbrl"]["key_tags"], c.get("filed_from"), c.get("filed_to"))
    if fmt == "txt":
        return parse_text(path, meta)
    if fmt == "docx":
        return parse_docx(path, meta)
    raise ValueError(f"No parser for format '{fmt}' ({meta['doc_id']})")
