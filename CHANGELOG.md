# Changelog

Each entry says what changed in the pipeline and why. Bump `project.pipeline_version`
in `configs/default.yaml` to match, so every document in the database records which
version processed it (column `documents.pipeline_version`).

## 1.1.2 (2026-12-13)

- Fix: `15_eval_system.py` stopped with `KeyError: 'nli_context'`. `evaluate.system.run` rebuilt the engine's
  settings from its own list for each configuration and so dropped settings it does not know; it now keeps the
  engine's own settings and changes only those a configuration names. The engine also reads the setting with
  a default.
- The source lead-in for NLI (1.1.1) is now on by default (`nli_context: True`), as measured: true claims
  accepted 0.02 -> 0.92, wrong claims rejected 1.00 -> 0.90 (distilroberta-base).
- Tests: 160 -> 161 (the evaluation keeps engine settings it does not set).

## 1.1.1 (2026-12-13)

Found by the new self-check test (19_eval_selfcheck.py) on the real corpus: every NLI model accepted only
2-3% of the true paraphrased claims (word overlap: 88%), while catching 99-100% of the broken ones. The model
size made no difference (distilroberta-base, deberta-v3-xsmall, deberta-v3-base), so the cause is the input,
not the model: a filing sentence such as "Revenue for fiscal 2022 was $6,522 million" does not name the
company, and the company is only in the passage header, which the NLI premise did not include.

- `selfcheck.source_context` turns the citation header into a lead-in ("In Micron Technology Inc's 10-K for
  fiscal 2022:") and `check(..., context=True)` puts it in front of each NLI premise. Off by default; the
  engine option `nli_context` turns it on.
- `19_eval_selfcheck.py` tests every NLI model with and without the lead-in, and saves each claim's
  entailment score in `selfcheck_claims.csv`.
- `requirements.txt` lists streamlit and plotly for the dashboard.
- Tests: 158 -> 160.

## 1.1.0 (2026-12-12)

The brief, checked line by line, had four open points; this version closes the three that need code.

- **E: answers in five parts.** New `answer/sections.py` sorts what the engine already records (claims with
  their checks and computed values, contradictions, search steps, verdict) into supported facts, inferences,
  conflicting evidence, missing information and uncertainty. Shown by `14_ask.py` and the app.
- **E: scope, period, unit and entity differences.** `contradict.explain_difference` labels a text-vs-XBRL
  difference `basis_difference`, `unit_difference`, `entity_difference`, `period_difference` or
  `scope_difference` when the sentence shows why; only the rest stays `mismatch`. Before, 3,187 of 4,552
  comparable figures were "disagree" with no reason given. `13_find_contradictions.py --no-textual` re-runs the
  numeric detectors in seconds and keeps the textual results and the labelling sheet.
- **F: independent test of the self-check** (`19_eval_selfcheck.py`, `evaluate/verifier.py`). True claims
  (figure written as the filing prints it, so the test is about meaning rather than number formats) and five
  kinds of broken claim; precision, recall and F1 of rejection, per error type, for a lexical baseline and
  NLI models of three sizes. Built from silver facts, independent of the gold questions.
- **G: four more design choices measured** (`18_experiments.py`, `evaluate/experiments.py`): chunk size by
  splitting and merging the stored chunks (same text, only the size changes), compared at a fixed reading
  budget because larger units contain more figures; embedding models on the same candidate pools (the corpus
  is not re-embedded); QA and generator context length; reranker size within one model family.
- `17_make_report.py`: sections 8 and 9 of RESULTS.md. The app shows the five answer parts (version 2.2).
- Tests: 147 -> 158.

## 1.0.1 (2026-12-10)

Fixes found by the first full run (FULL 0.394 accuracy, but 0.939 without the self-check: the check
rejected correct answers).

- **Table figures in the number check.** 10-K tables print `$60,922` (unit in the heading). A `$` figure
  without a scale word was taken as exact dollars, so "$60.9 billion" never matched it and 12 of 17
  factual answers were declined. Evidence figures without a scale word may now be in thousands or millions.
- **Long premises in the NLI check.** NLI models are trained on short premises and say "neutral" for a
  whole 300-word passage, even when it contains the claim. A claim quoted word for word from its passage
  is now supported directly; other claims are checked against the two best-matching two-sentence
  windows (as in SummaC). Explanatory answers scored 0 because of this.
- **Contradiction answers** declare the computed percentage difference, so the number check accepts it.
- **Stock splits.** Per-share figures that fall to exactly 1/N are labelled `stock_split` (NVIDIA,
  Broadcom and Lam Research split 10-for-1 in 2024): explained, not contradictory.
- **Reranker off by default.** Measured on this corpus: it lowered silver hit@1 from 0.450 to 0.333 and
  answer accuracy, and cost about 4 s per question on a laptop CPU. The evaluation now reports
  "FULL + reranker" as the ablation; `14_ask.py --rerank` turns it on.
- Tests: 145 -> 147, reproducing both bugs.

## 1.0.0 (2026-12-10)

Final version: Steps 3-8, requirements B-G, with one command (`scripts/run_all.py`).

- **Router** (rules, measured against labelled question types), **XBRL fact book** (corpus filings only,
  derived Q4, gross margin), **graph retrieval** (one hop, intersection, chained questions, co-mention
  ranking), **multi-step retrieval** (sub-searches per company or year, sufficiency check and retry).
- **Transformer components**, all optional with fallbacks: cross-encoder reranker, NLI, extractive QA
  with no-answer detection, Qwen2.5-0.5B-Instruct generator; **fine-tuning** of MiniLM for section
  classification (full and LoRA, against majority, TF-IDF and a frozen probe) on unseen companies.
- **Contradictions**: XBRL restatements, text-vs-XBRL disagreements (also an automatic precision estimate
  of REPORTS extraction), textual contradictions by NLI over similar passages, labelled conflict or
  change over time.
- **Answer engine** with citations, scope checks and abstention, sentence-level self-check (numbers, NLI,
  citations), fallback from a failed generation to the verified draft, confidence score, known
  contradictions in the answer.
- **Evaluation**: 68 hand-written questions over 8 types with automatically checkable answers;
  baselines, full system, 6 ablations, generation; per-question file for failure analysis.
- **Optimisation**: stage latency, memory, vector compression (float16, int8, binary + rescoring),
  reranker pool size, dynamic int8 quantisation, adaptive compute.
- `17_make_report.py` writes `reports/RESULTS.md` with every table; `run_all.py` runs everything.
- `07_extract_entities.py --relations-only` re-runs the relation patterns in about a minute.
- Tests: 116 -> 145, including tiny local transformer models, so the model code is tested without downloads.

## 0.5.0 (2026-12-10)

Phase 3a: retrieval (Step 3, requirement B).

- **BM25 from scratch** (`retrieve/bm25.py`) on a sparse term-frequency matrix; the weighted
  matrix for any (k1, b) is derived on demand, so a parameter sweep needs no re-tokenising.
  Tested against the textbook formula. Cached on disk until the chunks change.
- **Tokeniser** with canonical period tokens ("fiscal 2024", "FY24", "FY2024" -> `fy2024`;
  "fourth quarter" -> `q4`), numbers without thousands separators, stop words, plural folding.
- **Dense retrieval** with `BAAI/bge-small-en-v1.5` (configurable), L2-normalised float16
  vectors in the database, exact cosine search; incremental and resumable like Steps 2.4-2.5.
- **Hybrid** search with Reciprocal Rank Fusion (k = 60).
- **Filters**: company (hard) from names, short names and tickers in the question; period
  soft (+20 places) or hard. Annual questions prefer annual reports. Earnings-release 8-Ks
  inherit the fiscal label of the next 10-Q/10-K. Section hints ("risks" -> Item 1A).
- **Duplicate collapse** with the Step 2.4 groups, showing how many copies were folded.
- **Evaluation**: about 300 silver questions from XBRL facts (annual, quarterly, balance
  sheet) with relevance by figure matching; hit@k, MRR, nDCG, recall from scratch with 95%
  bootstrap intervals; paired differences; BM25 tokenisation ablations; k1/b grid; latency;
  a per-query file for failure analysis.
- Scripts `09_build_indexes.py`, `10_search.py`, `11_eval_retrieval.py`.
- Fix from the 0.4.1 run: programme names such as Intel's "IDM 2.0" are not counterparties.
- Tests: 101 -> 116.

## 0.4.1 (2026-12-10)

Found by the first full Step 2.5 run on the real corpus (148,002 ORG mentions, 29.3% linked).

- **Spans that are not organisations are dropped**: "Consolidated Financial Statements" (3,427
  mentions, the most frequent unlinked "organisation"), "Board of Directors", "Revolving Credit
  Facility", "Registrant", "ESPP". Laws tagged as ORG ("THE SECURITIES EXCHANGE ACT") become LAW.
- **Years outside 1990-2035 are not periods**: "Act of 1934" produced 1,469 `CY1934` periods.
- **Acquisitions rewritten.** Before, any company in a sentence containing "acquisition" was
  "acquired" (5,021 relations, including "AMD acquired Microsoft" and "NVIDIA acquired Arm").
  Now the target must follow the cue closely ("the acquisition of Xilinx"), not after "from" or
  "licenses"; terminated deals are skipped; pending deals become `AGREED_TO_ACQUIRE`; a
  third-party acquirer is recognised ("Broadcom completed its acquisition of VMware" in a Dell
  10-K), as is the passive voice ("was acquired by").
- **Unknown acronyms are not counterparties**: business units such as Intel's CCG or Dell's CSG
  and ISG produced relations like "CCG supplier of Intel".
- **Supplier and partner cues need the company within 120 characters**, because "wafers" or
  "partners" anywhere in a long sentence linked every company in it.
- **Acquired companies are known by name** (VMware: 3,000 unlinked mentions; Xilinx, Maxim,
  Mellanox, Linear Technology, Altera, EMC ...), so "maxim" and "maxim integrated products" are
  one graph node. Config aliases can be keyed by CIK for delisted companies. "Applied" links to
  Applied Materials when the model already tagged it as an organisation.
- "employees" alone is no longer a headcount METRIC mention (7,917, mostly not about headcount).
- Report: mentions found only by the gazetteer, and the companies most mentioned in *other*
  companies' filings (the top linked list was dominated by each filer naming itself).
- `ENTITY_VERSION` 2: the next run re-processes every chunk.
- Fix: scikit-learn 1.10 warned that `precision_recall_fscore_support` will change its default
  `average` in 1.12; the classifier now passes `average=None` explicitly.
- Tests: 87 -> 101.

## 0.4.0 (2026-12-10)

Phase 2b: entities, relations and the knowledge graph (Step 2.5).

- **NER** with spaCy `en_core_web_sm`, NER component only (same entities as the full pipeline,
  about 2.5 times faster). Table and XBRL-fact chunks are skipped.
- **METRIC** phrase rules with canonical ids and **PERIOD** normalisation (`FY2024-Q4`,
  `3M-ending-2023-07-30`, `asof-2024-01-28`). The regex also catches "Q3 FY25" and "FY24",
  which spaCy leaves out.
- **Entity linking** to SEC CIKs: company names without legal suffixes from the SEC ticker file,
  curated short names ("Micron", "TSMC"), and config aliases. Ambiguous names are not linked.
  Linked spans become ORG, which corrects model errors ("Qualcomm" tagged as PERSON).
- **Gazetteer** (case-sensitive) for known company names, because the small model misses some
  entirely: it finds no entity in "NVIDIA Corporation today reported revenue ...".
- **Canonical names for companies without a CIK** (Samsung, SK hynix, Foxconn ...), so name
  variants become one graph node. Anonymous customers ("Customer A") are kept per filer.
- **Relations** from sentence patterns: REPORTS (value, unit, level or change, period, GAAP
  basis), CUSTOMER_OF (with share of revenue), SUPPLIER_OF, COMPETES_WITH, ACQUIRED,
  PARTNERS_WITH, EXECUTIVE_OF (roles attached to the right person). "Competitive" alone no
  longer counts as competition. Government bodies and the filer itself are never counterparties.
- **Knowledge graph** (networkx): one edge per distinct triple, with the filings, periods and
  chunks that support it; saved as GraphML.
- **Incremental and resumable**: a checksum per chunk, saved every 2,000 chunks; results of
  chunks deleted by a re-ingest are removed.
- **Evaluation sheets** that skip repeated evidence (half of the chunks are near-duplicates),
  and `08_score_labels.py`: precision per label, source and relation type with 95% Wilson
  intervals. Reads CSVs saved by Excel with German regional settings (`;`, Windows code page).
- Setup check covers spaCy and the model; `requirements.txt` installs the model.
- Tests: 52 -> 87 (one end-to-end test needs spaCy and the model, and is skipped without them).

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
