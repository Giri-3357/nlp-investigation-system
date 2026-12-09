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
