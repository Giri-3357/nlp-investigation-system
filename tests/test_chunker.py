from investigator.ingest.chunker import Chunker, TokenCounter, make_header, split_sentences
from investigator.ingest.parsers import parse_html
from investigator.ingest.schema import Document, Section


def test_sentence_splitter_respects_abbreviations():
    s = split_sentences("Acme Inc. sells in the U.S. and Europe. Revenue rose 12%. No. 1 product is X.")
    assert s == ["Acme Inc. sells in the U.S. and Europe.", "Revenue rose 12%.", "No. 1 product is X."]


def test_sentence_splitter_keeps_decimals():
    assert split_sentences("Revenue was $26.9 billion. Margin was 56.9%.") == [
        "Revenue was $26.9 billion.", "Margin was 56.9%."]


def test_token_estimate():
    assert TokenCounter()("one two three four five six seven eight nine ten") == 13


def test_chunks_respect_target_and_overlap():
    sentences = [f"Sentence number {i} talks about revenue and margins in some detail." for i in range(40)]
    doc = Document("d", "html", {"company": "ACME", "form": "10-K"}, [Section("Item 7", "\n".join(sentences))])
    chunker = Chunker(target_tokens=60, overlap_tokens=15, min_tokens=10)
    chunks = chunker.chunk_document(doc, "FY2023")
    assert len(chunks) > 5
    assert all(c.n_tokens <= 60 + 15 for c in chunks)            # target, plus at most a merged tail
    first_sentence_of_second = chunks[1].body.split(". ")[0]
    assert first_sentence_of_second in chunks[0].body            # overlap carried over
    assert chunks[0].header == "[ACME | 10-K | FY2023 | Item 7]"
    assert chunks[0].text.startswith("[ACME | 10-K | FY2023 | Item 7]\n")


def test_no_sentence_is_lost():
    sentences = [f"Fact {i} is stated here clearly." for i in range(30)]
    doc = Document("d", "html", {}, [Section("S", " ".join(sentences))])
    bodies = " ".join(c.body for c in Chunker(target_tokens=40, overlap_tokens=8, min_tokens=5).chunk_document(doc))
    assert all(s in bodies for s in sentences)


def test_table_chunks_repeat_header():
    rows = ["Metric | 2023 | 2022"] + [f"Line {i} | {i},000 | {i},100" for i in range(60)]
    doc = Document("d", "html", {}, [Section("Item 8", "[TABLE]\n" + "\n".join(rows) + "\n[/TABLE]")])
    chunks = Chunker(target_tokens=200, overlap_tokens=20, table_rows_per_chunk=25).chunk_document(doc)
    assert [c.kind for c in chunks] == ["table"] * 3
    assert all(c.body.startswith("Metric | 2023 | 2022\n") for c in chunks)


def test_small_tail_is_merged():
    text = " ".join(f"Sentence {i} has exactly seven words here." for i in range(9)) + " Tiny end."
    doc = Document("d", "html", {}, [Section("S", text)])
    chunks = Chunker(target_tokens=40, overlap_tokens=0, min_tokens=10).chunk_document(doc)
    assert chunks[-1].body.endswith("Tiny end.") and chunks[-1].n_tokens > 10


def test_header_for_exhibit_and_facts():
    assert make_header({"company": "ACME", "form": "8-K", "exhibit_type": "EX-99.1"}, "filed 2024-02-21", "EX-99.1") \
        == "[ACME | 8-K EX-99.1 | filed 2024-02-21 | EX-99.1]"
    assert make_header({"company": "ACME", "source_type": "xbrl_companyfacts"}, "", "10-K filed 2024-02-21") \
        == "[ACME | XBRL facts | 10-K filed 2024-02-21]"


def test_real_10k_chunks_never_mix_text_and_tables(fixtures_dir):
    doc = parse_html(fixtures_dir / "sample_10k.html", {"doc_id": "x", "form": "10-K", "company": "ACME"})
    chunks = Chunker(target_tokens=80, overlap_tokens=16, min_tokens=10).chunk_document(doc, "FY2023")
    for c in chunks:
        if c.kind == "text":
            assert " | $" not in c.body
    assert any(c.kind == "table" and "$(1,234)" in c.body for c in chunks)
