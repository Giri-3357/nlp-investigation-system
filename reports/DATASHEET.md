# Datasheet: SEC filings investigation corpus

Fill in every `TODO` from `scripts/04_inspect.py` and `data/manifest.csv`. Structure based on
"Datasheets for Datasets" (Gebru et al.).

## 1. Motivation

- **Purpose:** evaluate a multi-document investigation system that connects facts across filings, detects contradictions, and gives traceable answers.
- **Why this domain:** filings are publicly disclosed, multi-format, and contain figures that differ for legitimate reasons (reporting period, segment, entity, accounting basis, restatement). This makes them a realistic test for contradiction handling.
- **Created by:** TODO (your name), TODO (course), TODO (date).

## 2. Composition

| Item | Value |
| --- | --- |
| Companies | TODO (list tickers; why these: supply-chain links) |
| Filing dates covered | TODO (e.g. 2021-01-01 to 2025-06-30) |
| Documents by source type | TODO (10-K, 10-K/A, 10-Q, 8-K EX-99.x, XBRL facts, PDFs) |
| Documents by format | TODO (html, pdf, json) |
| Chunks (text / table / facts) | TODO |
| XBRL facts | TODO |
| Total raw size | TODO MB |

- **Instances:** one document = one file in `data/manifest.csv`; one chunk = a passage of about 256 tokens inside one section.
- **Language:** English.
- **Known duplicates:** amended filings (10-K/A) repeat much of the original; annual-report PDFs repeat parts of the 10-K; XBRL facts repeat values printed in filings. These are kept on purpose and are linked in Phase 2.

## 3. Collection process

- **SEC EDGAR** (filings, exhibits, XBRL company facts), downloaded with `scripts/01_download_sec.py`:
  - access followed the SEC fair-access policy: a declared User-Agent (name and email) and at most about 7 requests per second (limit: 10);
  - endpoints: `data.sec.gov/submissions`, `www.sec.gov/Archives/edgar/data`, `data.sec.gov/api/xbrl/companyfacts`;
  - selection: forms 10-K, 10-Q (with amendments) and 8-K with item 2.02 (results of operations), EX-99 exhibits only.
- **Manual PDFs:** TODO (which reports, from which investor-relations pages, on which dates).
- **Retrieval dates:** TODO (range of `retrieved_at` in the manifest).
- **Integrity:** every file has a SHA-256 hash in the manifest; raw files are never modified.

## 4. Preprocessing

- HTML: hidden inline-XBRL header removed; tables flattened to rows, with `$`, `(`, `)` and `%` cells joined to their numbers; layout tables turned back into paragraphs.
- 10-K/10-Q: split into "Part X Item Y" sections; table-of-contents entries dropped.
- PDF: running headers and footers removed; hyphenated line breaks re-joined; page numbers kept.
- XBRL: all facts stored in the `facts` table; facts for TODO key metrics turned into sentences.
- Text: Unicode NFKC, straight quotes, Unicode minus to "-", bare page numbers removed; numbers, signs and case kept.
- Chunking: section-aware, sentence-aligned, target TODO tokens, overlap TODO tokens, context header per chunk.

## 5. Uses

- **Intended:** research and evaluation of retrieval, contradiction detection and verification methods (this exam project).
- **Not intended:** investment advice or any claim about the companies beyond what the cited filings say.

## 6. Licences and terms

- SEC filings: publicly disclosed regulatory documents, accessed under the SEC fair-access policy. They are authored by the filing companies, so every use cites the accession number and URL.
- Manual PDFs: TODO (terms of each website; reuse limited to research with citation).
- FinQA (MIT licence) and TAT-QA (CC BY 4.0): used only as training or development material, if used at all. TODO (yes or no).

## 7. Personal data

The corpus describes companies. Names of executives and directors appear in their public roles as company officers. No other personal data is collected, and the system does not profile individuals. TODO (confirm after inspecting the corpus).

## 8. Known limitations

- US filers, English only, and companies chosen by the author (selection bias).
- Flattened tables lose some structure (merged cells, multi-row headers).
- Non-GAAP figures are company-defined, and may not be comparable across companies.
- Fiscal years end in different months per company; "2023" is ambiguous without the company's fiscal calendar.
- XBRL facts reflect what was tagged; untagged figures appear only in text.
- TODO (anything else you find while inspecting the corpus).
