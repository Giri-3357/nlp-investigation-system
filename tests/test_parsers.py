from investigator.ingest.normalise import normalise_text
from investigator.ingest.parsers import parse_companyfacts, parse_html, parse_pdf, split_items

META_10K = {"doc_id": "ACME_10-K", "form": "10-K", "company": "ACME CORP"}


def test_html_hidden_xbrl_header_removed(fixtures_dir):
    doc = parse_html(fixtures_dir / "sample_10k.html", META_10K)
    assert "HIDDENXBRLTEXT" not in "\n".join(s.text for s in doc.sections)


def test_html_sections_found_and_toc_skipped(fixtures_dir):
    doc = parse_html(fixtures_dir / "sample_10k.html", META_10K)
    titles = [s.title for s in doc.sections]
    assert titles[0] == "Front matter"
    for t in ["Part I Item 1", "Part I Item 1A", "Part I Item 1B", "Part II Item 7", "Part II Item 8",
              "Part III Item 10", "Part III Item 14", "Part IV Item 15"]:
        assert t in titles, t
    item7 = next(s for s in doc.sections if s.title == "Part II Item 7")
    assert "Revenue for fiscal 2023 was $26.9 billion" in item7.text
    assert not item7.text.rstrip().endswith("PART III")


def test_html_inline_spans_stay_in_one_sentence(fixtures_dir):
    doc = parse_html(fixtures_dir / "sample_10k.html", META_10K)
    item1 = next(s for s in doc.sections if s.title == "Part I Item 1")
    assert "Acme Corp designs semiconductors for data centers" in item1.text


def test_html_table_cells_are_glued(fixtures_dir):
    doc = parse_html(fixtures_dir / "sample_10k.html", META_10K)
    item7 = next(s for s in doc.sections if s.title == "Part II Item 7").text
    assert "Revenue | $26,974 | $26,914" in item7
    assert "Operating income (loss) | $(1,234) | $4,224" in item7
    assert "Gross margin | 56.9% | 64.9%" in item7


def test_bullet_layout_table_becomes_paragraphs(fixtures_dir):
    doc = parse_html(fixtures_dir / "sample_10k.html", META_10K)
    item1a = next(s for s in doc.sections if s.title == "Part I Item 1A").text
    assert "• We depend on a limited number of customers" in item1a
    assert "[TABLE]" not in item1a


def test_page_numbers_removed_but_table_numbers_kept():
    text = normalise_text("Intro\n12\nF-3\n[TABLE]\nYear | Units\n100\n[/TABLE]\nEnd")
    assert text.split("\n") == ["Intro", "[TABLE]", "Year | Units", "100", "[/TABLE]", "End"]


def test_text_table_of_contents_is_dropped_but_part_iii_kept():
    toc = "\n".join(f"Item {n}. Heading {n}" for n in ["1", "1A", "2", "3", "7", "8"])
    body = "\n".join(f"Item {n}. Heading {n}\n" + ("Real content sentence. " * 15) for n in ["1", "1A", "2", "3", "7", "8"])
    part3 = "\n".join(f"Item {n}. Heading {n}\nIncorporated by reference." for n in ["10", "11", "12", "13", "14"])
    sections = split_items(toc + "\n" + body + "\n" + part3 + "\nItem 15. Exhibits\n" + "Exhibit list. " * 30)
    by_title = {s.title: s.text for s in sections}
    assert "Real content sentence" in by_title["Item 7"]
    assert all(f"Item {n}" in by_title for n in ["10", "11", "12", "13", "14"])


def test_pdf_running_header_footer_removed_and_hyphens_joined(fixtures_dir):
    doc = parse_pdf(fixtures_dir / "sample_report.pdf", {"doc_id": "ACME_pdf", "title": "Annual report"})
    assert [s.page for s in doc.sections] == [1, 2, 3, 4]
    all_text = "\n".join(s.text for s in doc.sections)
    assert "Acme Corp Annual Report 2023" not in all_text
    assert "Annual Report 2023 |" not in all_text
    assert "manufacturing by our suppliers" in all_text


def test_companyfacts_facts_and_sentences(fixtures_dir):
    doc = parse_companyfacts(fixtures_dir / "companyfacts_sample.json", {"doc_id": "ACME_companyfacts", "ticker": "ACME"},
                             ["Revenues", "EarningsPerShareDiluted", "Assets"], "2021-01-01", "2025-06-30")
    assert len(doc.facts) == 9                      # every fact, all tags and years, goes to the facts table
    titles = [s.title for s in doc.sections]
    assert len(titles) == 3                         # 3 filings in range; the 2017 filing is excluded
    fy23 = next(s.text for s in doc.sections if "2024-02-21" in s.title)
    assert "Revenues of 26,974,000,000 USD for the 12 months from 2023-01-01 to 2023-12-31" in fy23
    assert "Assets of 41,182,000,000 USD as of 2023-12-31" in fy23
    assert "1.74 USD per share" in fy23
    assert "AccountsPayableCurrent" not in fy23     # not a key tag


# --------------------------------------------------- annual-report-style 10-K (e.g. Intel)
from investigator.ingest.parsers import remove_running_footers  # noqa: E402

META_AR = {"doc_id": "ACME_10-K_ar", "form": "10-K", "company": "ACME CORPORATION"}


def test_annual_report_style_headings_map_to_items(fixtures_dir):
    doc = parse_html(fixtures_dir / "sample_10k_annual_report_style.html", META_AR)
    titles = [s.title for s in doc.sections]
    assert titles == [
        "Front matter",
        "Item 1: Fundamentals of Our Business",
        "Item 7: Management's Discussion and Analysis",
        "Item 1A: Risk Factors",
        "Item 1C: Cybersecurity",
        "Item 2: Properties",
        "Item 5: Market for Our Common Stock",
        "Item 8: Financial Statements and Supplemental Details",
        "Item 9A: Controls and Procedures",
        "Item 15: Exhibits",
    ]
    by_title = {s.title: s.text for s in doc.sections}
    # the short "Organization of Our Form 10-K" overview stays in the front matter
    assert "Organization of Our Form 10-K" in by_title["Front matter"]
    # the real MD&A body (not the overview entry) became Item 7
    assert "Revenue for 2024 was $53.1 billion" in by_title["Item 7: Management's Discussion and Analysis"]
    # "Legal Proceedings" inside the notes does not split the financial statements
    assert "patent claims" in by_title["Item 8: Financial Statements and Supplemental Details"]


def test_annual_report_style_footers_removed_content_kept(fixtures_dir):
    doc = parse_html(fixtures_dir / "sample_10k_annual_report_style.html", META_AR)
    text = "\n".join(s.text for s in doc.sections)
    for footer in ["MD&A 13", "MD&A 15", "Our Capital 5", "Risk Factors and Other Key Information 31"]:
        assert footer not in text.split("\n"), footer
    for kept in ["Level 1", "Level 2", "Level 3", "2024 vs. 2023", "Note 19 : Commitments and Contingencies"]:
        assert kept in text.split("\n"), kept


def test_footer_rule_is_conservative():
    text = "\n".join([
        "Item 1", "Business text.", "Item 2", "Properties text.", "Item 3", "Legal text.",   # headings, not footers
        "Annual Report 12", "a", "Annual Report 13", "b", "Annual Report 14",               # footers
        "PCIe Gen 5", "PCIe Gen 6",                                                         # only twice: kept
        "Page totals 9", "Page totals 3", "Page totals 4",                                   # not increasing: kept
        "[TABLE]", "Segment 1", "Segment 2", "Segment 3", "[/TABLE]",                       # inside a table: kept
    ])
    out = remove_running_footers(text).split("\n")
    assert "Annual Report 12" not in out and "Annual Report 14" not in out
    for kept in ["Item 1", "Item 2", "Item 3", "PCIe Gen 5", "Page totals 9", "Segment 2"]:
        assert kept in out, kept


def test_text_after_a_dropped_duplicate_heading_is_not_lost():
    filler = "Real content sentence number {}. " * 1
    body = "\n".join([
        "Item 7. Management's Discussion", *[filler.format(i) * 20 for i in range(3)],
        "Item 8. Financial Statements", "Statement text A. " * 20,
        "Item 7. See Item 7 above",                        # a short cross-reference: a duplicate
        "This sentence must survive in Item 8. " * 3,
    ])
    sections = split_items(body)
    by_title = {s.title: s.text for s in sections}
    assert "This sentence must survive in Item 8." in by_title["Item 8"]
    assert "Real content sentence number 2." in by_title["Item 7"]


def test_older_annual_report_layout_starts_item_1_at_our_strategy(fixtures_dir):
    # Older Intel 10-Ks have no "Fundamentals of Our Business" heading: the business
    # description starts directly with "Our Strategy".
    html = (fixtures_dir / "sample_10k_annual_report_style.html").read_text(encoding="utf-8")
    older = html.replace("<div><p>Fundamentals of Our Business</p></div>", "")
    path = fixtures_dir.parent / "_older_layout_tmp.html"
    path.write_text(older, encoding="utf-8")
    try:
        doc = parse_html(path, META_AR)
    finally:
        path.unlink()
    by_title = {s.title: s.text for s in doc.sections}
    assert "Item 1: Our Strategy" in by_title
    assert "Natural Capital" in by_title["Item 1: Our Strategy"]          # business text is in Item 1 ...
    assert "Natural Capital" not in by_title["Front matter"]              # ... not in the front matter


# ------------------------------------------------------------- multi-column PDF pages
def test_pdf_columns_are_read_one_after_the_other(fixtures_dir):
    doc = parse_pdf(fixtures_dir / "sample_two_column.pdf", {"doc_id": "ACME_pdf_cols", "title": "t"})
    page1 = doc.sections[0].text
    flat = " ".join(page1.split())
    # each column's sentence stays whole ...
    assert "Our Steering Committee sets the sustainability strategy and reviews progress every quarter." in flat
    assert "Accelerated computing helps researchers model wildfires and protect wildlife habitats." in flat
    # ... and lines of different columns are never glued together
    assert "sustainability Accelerated" not in flat
    # the left column comes before the right one, the heading first, running header/footer removed
    assert flat.index("Governance and Impact Overview") < flat.index("Our Steering") < flat.index("Accelerated computing")
    assert "Acme Sustainability Report 2024" not in flat and "Sustainability Report |" not in flat


def test_pdf_plain_layout_interleaves_columns(fixtures_dir):
    # the old reader, kept for comparison: it reads straight across the page
    doc = parse_pdf(fixtures_dir / "sample_two_column.pdf", {"doc_id": "ACME_pdf_plain", "title": "t"}, layout="plain")
    assert "sustainability Accelerated" in " ".join(doc.sections[0].text.split())
