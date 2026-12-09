# Changelog

Each entry says what changed in the pipeline and why. Bump `project.pipeline_version`
in `configs/default.yaml` to match, so every document in the database records which
version processed it (column `documents.pipeline_version`).

## 0.3.1 (2026-12-09)

Found by the first Phase 2a run on the real corpus (603 documents, 88,789 chunks).

- **Classifier label schemes.** With EDGAR filing slots as classes, `supplementary_exhibit`
  had F1 0.0: all 43 EX-99.2 exhibits were predicted as press releases. They come from only
  4 companies (NVIDIA 18, AMD 18, ADI 5, Intel 2) and read like the press release they
  accompany, so company-grouped folds leave nothing general to learn. New default
  `--labels merged` (press releases + EX-99.2 = `earnings_release`); `--labels fine` keeps
  the old classes for comparison. Each scheme writes its own results file.
- **Masking sanity check:** the classifier now reports how many documents the cover-word
  masking actually changed, so an unchanged score can be told apart from a no-op ablation.
- **Document-level threshold 0.9** (`--doc-threshold`); chunks stay at 0.8. At 0.8 the
  5 document "duplicates" were all pairs of consecutive 10-Qs (similarity 0.80-0.84).
- **MinHash estimate error is measured on planted pairs** (mean and 95th percentile).
  Before, it was measured on random pairs, where both values are about 0, so the reported
  0.000 said nothing.
- Progress messages every 100 documents during the document stage.
- Tests: 49 -> 52.

## 0.3.0 (2026-12-09)

Phase 2a: document classification (Step 2.3) and duplicate detection (Step 2.4).

- `process/classify.py`, `scripts/05_classify_documents.py`: labels from EDGAR metadata;
  majority and keyword-rule baselines; TF-IDF (1-2 grams) + logistic regression;
  cross-validation grouped by company; an ablation with cover-page words masked;
  classes with too few documents are predicted as out-of-scope tests, and predictions
  below 0.6 confidence become "uncertain". Results go to `documents.doc_class`.
- `process/dedup.py`, `scripts/06_find_duplicates.py`: exact (normalised SHA-256) and
  near-duplicates with MinHash (128 hashes, word 5-gram shingles, numpy) and LSH
  (16 bands x 8 rows), written from scratch; document and chunk level; signatures cached
  in the `minhash` table; groups linked to a canonical (earliest) member in `duplicates`;
  planted-perturbation evaluation and a pair sample for manual precision labelling.
- Database: new tables `minhash` and `duplicates`, new columns `documents.doc_class` and
  `documents.class_conf`, added automatically to existing databases.
- Requirements: numpy, scikit-learn.
- Tests: 38 -> 49.

## 0.2.2 (2026-12-09)

Found by reading PDF chunks after adding the first manual source (NVIDIA Sustainability
Report FY2025): sentences from two or three text columns were woven together, e.g.
"This committee is helping protect wildlife and mitigate include in our reporting...".

- **Column-aware PDF reading.** `parse_pdf` now uses pdfminer's layout analysis (already
  installed with pdfplumber): text is grouped into blocks (paragraphs, column segments)
  and read block by block. The old line-by-line reader stays available as
  `layout="plain"` (config `ingest.pdf_layout: plain`) so the two can be compared later.
- Header/footer removal on PDF pages keeps blank lines, which now separate text blocks.
- Known limitation: very complex layouts (sidebars, text inside charts or images) can still
  come out in an imperfect order; scanned PDFs still need OCR.
- Tests: 36 -> 38 (two-column and three-column test PDF).

## 0.2.1 (2026-12-09)

Found by the Item 1 coverage check (61/66): Intel's 10-Ks filed 2021-2024 have no
"Fundamentals of Our Business" heading, so their business description (about 77,000
characters in the 2023 filing) sat unlabelled in "Front matter".

- "Our Strategy" added to `HEADING_ALIASES` as Item 1: older Intel layouts start the
  business section there. "A Year in Review" is deliberately not mapped: in the newest
  layout it is a sub-heading inside MD&A.
- Consecutive headings that map to the same item are merged (the first heading is the
  section title), so the newest layout stays "Item 1: Fundamentals of Our Business".
- Known limitation: Intel's "Other Key Information" part (customers, sales and
  marketing) stays inside the MD&A section in the older layout.
- Tests: 35 -> 36.

## 0.2.0 (2026-12-09)

Found by the 10-K section-coverage check on the full corpus: all five Intel 10-Ks
(2021-2025) came out as one "Full text" section.

- **Heading fallback for annual-report-style 10-Ks.** Intel lays out its 10-K with its own
  section names ("Fundamentals of Our Business", "Management's Discussion and Analysis",
  "Financial Statements and Supplemental Details") and a cross-reference index, not
  "Item 7." headings. When no Item headings exist, whole-line headings listed in
  `HEADING_ALIASES` (parsers.py) are mapped to their SEC items, e.g.
  "Item 7: Management's Discussion and Analysis". "Legal Proceedings" is deliberately not
  mapped, because it also appears inside the notes to the financial statements.
- **Running page footers removed** ("MD&A 13", "Our Capital 5", "... 2024 Form 10-K 45"):
  short lines with the same words and a page number that repeat 3+ times with increasing
  numbers. Conservative by design: "Item 1/2/3", "Level 1/2/3" and table rows are kept.
- **No text lost after duplicate headings.** A section now runs to the next *kept* heading,
  so text after a short cross-reference ("Item 7. See above") stays in the right section.
- **Inspection:** item numbers are read by pattern (both heading styles count), a 10-Q MD&A
  coverage line, and a list of 10-K/10-Q filings with no Item section at all.
- `--force` runs now report documents as `reprocessed` instead of `unchanged`.
- BeautifulSoup's XMLParsedAsHTMLWarning (Intel's XHTML files) is silenced.
- Tests: 31 -> 35.

## 0.1.0 (2026-12-09)

Phase 1: SEC download with provenance manifest, HTML/PDF/XBRL-JSON parsers, section-aware
chunking with context headers, SQLite store with incremental ingestion, inspection report.
