"""Format-specific parsers (Step 2.1). Each returns a Document whose sections hold normalised text.

Supported source types:
  html  SEC filings and exhibits (10-K, 10-Q, 8-K EX-99.x), inline XBRL included
  pdf   annual / sustainability reports collected by hand
  json  SEC XBRL "company facts" (structured facts -> fact table + readable sentences)
  txt   plain-text filings;  docx  optional fourth format
"""
import json
import re
import warnings
from collections import Counter, defaultdict
from datetime import date
from pathlib import Path

from bs4 import BeautifulSoup, NavigableString, XMLParsedAsHTMLWarning

from ..acquire.edgar import base_form
from ..config import absolute_from_root
from .normalise import TABLE_END, TABLE_START, normalise_text
from .schema import Document, Section

# Some filers (e.g. Intel) publish strict XHTML. Reading it as HTML is what we want.
warnings.filterwarnings("ignore", category=XMLParsedAsHTMLWarning)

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

# Fallback for filers that lay out the 10-K like an annual report, with their own headings
# and a "Form 10-K Cross-Reference Index" instead of "Item 7." headings (Intel does this).
# Whole-line headings are mapped to the SEC item they correspond to. "Legal Proceedings" is
# left out on purpose: it is also a sub-heading inside the notes to the financial statements.
HEADING_ALIASES = {
    "10-K": {
        "business": "Item 1",
        "fundamentals of our business": "Item 1",
        "our strategy": "Item 1",          # older Intel layouts start the business section here
        "risk factors": "Item 1A",
        "cybersecurity": "Item 1C",
        "properties": "Item 2",
        "market for our common stock": "Item 5",
        "market for registrant's common equity, related stockholder matters and issuer purchases of equity securities": "Item 5",
        "management's discussion and analysis": "Item 7",
        "management's discussion and analysis of financial condition and results of operations": "Item 7",
        "quantitative and qualitative disclosures about market risk": "Item 7A",
        "financial statements and supplementary data": "Item 8",
        "financial statements and supplemental details": "Item 8",
        "controls and procedures": "Item 9A",
        "exhibits": "Item 15",
        "exhibits and financial statement schedules": "Item 15",
    },
    "10-Q": {
        "financial statements": "Part I Item 1",
        "management's discussion and analysis": "Part I Item 2",
        "management's discussion and analysis of financial condition and results of operations": "Part I Item 2",
        "quantitative and qualitative disclosures about market risk": "Part I Item 3",
        "controls and procedures": "Part I Item 4",
        "risk factors": "Part II Item 1A",
        "exhibits": "Part II Item 6",
    },
}

# Running page footers such as "MD&A 13", "Our Capital 5" or "Acme Corp 2024 Form 10-K 45".
FOOTER_RE = re.compile(r"^(?P<prefix>.*[A-Za-z].*?)\s+(?P<page>\d{1,3})$")
NOT_A_FOOTER = re.compile(
    r"^(item|part|note|level|tier|phase|step|stage|class|series|scope|fab|figure|table|exhibit|schedule)\b", re.I)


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

    text = remove_running_footers(normalise_text(soup.get_text()))
    form = base_form(meta.get("form", ""))
    if form in ("10-K", "10-Q"):
        sections = split_items(text, form)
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


def remove_running_footers(text, min_repeats=3):
    """Drop page footers: short lines "<same words> <page number>" that repeat with increasing numbers.

    A footer such as "MD&A 13", "MD&A 14", ... has the same words each time and a page
    number that only goes up. Requiring 3+ repeats, distinct increasing numbers, and a
    prefix that is not "Item", "Note", "Level" ... keeps real content such as headings
    "Item 1"/"Item 2" or "Level 1"/"Level 2". Lines inside tables are never touched.
    """
    lines = text.split("\n")
    hits = defaultdict(list)            # prefix -> [(line index, page number)]
    in_table = False
    for i, line in enumerate(lines):
        if line == TABLE_START:
            in_table = True
        elif line == TABLE_END:
            in_table = False
        elif not in_table and len(line) <= 100:
            m = FOOTER_RE.match(line)
            if m and len(m["prefix"].strip()) >= 4 and not NOT_A_FOOTER.match(m["prefix"]):
                hits[m["prefix"].strip()].append((i, int(m["page"])))
    drop = set()
    for prefix, found in hits.items():
        pages = [p for _, p in found]
        if len(found) >= min_repeats and len(set(pages)) == len(pages) and pages == sorted(pages):
            drop.update(i for i, _ in found)
    return "\n".join(line for i, line in enumerate(lines) if i not in drop)


def _item_marks(lines):
    """(line index, key, title) for every "Item N." heading outside tables."""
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
            title = f"Part {part} Item {m.group(1).upper()}" if part else f"Item {m.group(1).upper()}"
            marks.append((i, title, title))
    return marks


def _alias_marks(lines, form):
    """(line index, key, title) for whole-line headings listed in HEADING_ALIASES."""
    aliases = HEADING_ALIASES.get(form, {})
    marks, in_table = [], False
    for i, line in enumerate(lines):
        if line == TABLE_START:
            in_table = True
        elif line == TABLE_END:
            in_table = False
        if in_table:
            continue
        heading = line.strip(" .:")
        key = aliases.get(heading.lower())
        if key:
            marks.append((i, key, f"{key}: {heading}"))
    return marks


def split_items(text, form="10-K"):
    """Split a 10-K/10-Q into item sections, e.g. "Part II Item 7".

    1. Find "Item N." headings. If there are none (an annual-report layout such as
       Intel's), fall back to known whole-line headings (HEADING_ALIASES).
    2. Headings appear twice: in the table of contents and in the body. Drop a leading
       run of five or more tiny sections (a table of contents written as text; TOCs
       written as tables are skipped already). The run must start at the first heading:
       Part III items 10-14 are often tiny too ("incorporated by reference") and must stay.
    3. Keep the longest occurrence of each heading. A section runs until the next KEPT
       heading, so text after a dropped duplicate is never lost. Consecutive headings
       that map to the same item are merged first.
    """
    lines = text.split("\n")
    marks = _item_marks(lines) or _alias_marks(lines, form)
    if not marks:
        return [Section("Full text", text)]
    # Two headings for the same item in a row ("Fundamentals of Our Business" directly
    # followed by "Our Strategy") are one section: keep the first heading as its title.
    marks = [m for k, m in enumerate(marks) if k == 0 or m[1] != marks[k - 1][1]]

    def lines_between(i, j):
        chunk = lines[i:j]
        while chunk and (not chunk[-1].strip() or PART_RE.match(chunk[-1])):
            chunk = chunk[:-1]  # a "PART II" line belongs to the next section, not this one
        return "\n".join(chunk).strip()

    ends = [marks[k + 1][0] if k + 1 < len(marks) else len(lines) for k in range(len(marks))]
    sizes = [len(lines_between(i, end)) for (i, _, _), end in zip(marks, ends)]

    lead = 0
    while lead < len(marks) and sizes[lead] < 200:
        lead += 1
    toc = set(range(lead)) if 5 <= lead < len(marks) else set()

    best = {}
    for k, (_, key, _) in enumerate(marks):
        if k not in toc and (key not in best or sizes[k] > sizes[best[key]]):
            best[key] = k
    kept = sorted(best.values())

    sections = []
    front = lines_between(0, marks[kept[0]][0])
    if front:
        sections.append(Section("Front matter", front))
    for n, k in enumerate(kept):
        end = marks[kept[n + 1]][0] if n + 1 < len(kept) else len(lines)
        sections.append(Section(marks[k][2], lines_between(marks[k][0], end)))
    return sections


# ------------------------------------------------------------------------------ PDF
def parse_pdf(path, meta, layout="columns"):
    """One section per page, with page numbers kept for citations.

    layout="columns" (default) uses pdfminer's layout analysis: text is grouped into
    blocks (paragraphs, column segments) and read block by block, so two- and three-
    column pages are not mixed line by line. layout="plain" reads straight across the
    page (pdfplumber), which interleaves columns; it is kept for comparison (Step 8).
    """
    pages = _pdf_pages_columns(path) if layout == "columns" else _pdf_pages_plain(path)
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


def _pdf_pages_columns(path):
    """[(page number, text)], each text block separated by a blank line (= a paragraph)."""
    from pdfminer.high_level import extract_pages
    from pdfminer.layout import LAParams, LTTextContainer

    pages = []
    for number, layout in enumerate(extract_pages(str(path), laparams=LAParams()), start=1):
        blocks = [el.get_text().strip("\n") for el in layout if isinstance(el, LTTextContainer)]
        pages.append((number, "\n\n".join(b for b in blocks if b.strip())))
    return pages


def _pdf_pages_plain(path):
    import pdfplumber

    with pdfplumber.open(path) as pdf:
        return [(i + 1, page.extract_text() or "") for i, page in enumerate(pdf.pages)]


def strip_running_lines(pages, edge=2, min_share=0.5):
    """Remove headers/footers: lines in the top or bottom `edge` text lines of most pages.

    Digits are masked so "Annual Report 2023 | 14" and "... | 15" count as the same line.
    Blank lines are kept: they separate the text blocks (paragraphs) of a page.
    """
    if len(pages) < 3:
        return pages
    key = lambda s: re.sub(r"\d+", "#", s.strip().lower())
    split = [(n, t.split("\n")) for n, t in pages]

    def edge_lines(lines):
        filled = [i for i, l in enumerate(lines) if l.strip()]
        return set(filled[:edge] + filled[-edge:])

    counts = Counter()
    for _, lines in split:
        counts.update({key(lines[i]) for i in edge_lines(lines)})
    running = {k for k, c in counts.items() if c >= max(3, min_share * len(pages))}
    out = []
    for n, lines in split:
        edges = edge_lines(lines)
        keep = [l for i, l in enumerate(lines) if not (i in edges and key(l) in running)]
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
    text = remove_running_footers(normalise_text(re.sub(r"<[^>]+>", " ", raw)))  # strip old SGML wrappers
    form = base_form(meta.get("form", ""))
    sections = split_items(text, form) if form in ("10-K", "10-Q") else [Section("Full text", text)]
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
        return parse_pdf(path, meta, cfg.get("ingest", {}).get("pdf_layout", "columns"))
    if fmt == "json" and meta.get("source_type") == "xbrl_companyfacts":
        c = cfg["corpus"]
        return parse_companyfacts(path, meta, cfg["xbrl"]["key_tags"], c.get("filed_from"), c.get("filed_to"))
    if fmt == "txt":
        return parse_text(path, meta)
    if fmt == "docx":
        return parse_docx(path, meta)
    raise ValueError(f"No parser for format '{fmt}' ({meta['doc_id']})")
