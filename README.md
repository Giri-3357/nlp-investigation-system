# Investigator: Phase 1 (data acquisition and ingestion)

This is the starting point of your NLP exam project: an investigation system over SEC filings.
Phase 1 covers **Steps 0–2** of the build guide. By the end, you have a documented corpus in
three formats (HTML, PDF, JSON), parsed into sections, cut into chunks with context headers,
and stored in SQLite with incremental updates.

| You will have | Brief requirement it serves |
| --- | --- |
| `data/manifest.csv`: one row per file, with URL, hash, date, terms | Dataset provenance (section 3) |
| Parsers for HTML/inline XBRL, PDF, XBRL JSON (plus TXT, DOCX) | A: three or more formats |
| Section splitting (10-K/10-Q items), PDF page tracking | A: metadata; later, precise citations |
| Chunks with `[company \| form \| period \| section]` headers | A: justified text representation |
| SQLite tables `documents`, `chunks`, `facts` | A: metadata management; B: temporal and numeric retrieval later |
| `add_document()`, re-runs that skip unchanged files | A: incremental addition without rebuilding |
| 52 tests that run offline | Evidence that the pipeline is correct |

Still to come in Phase 2: document classification (2.3), duplicate detection (2.4), and entity and relation extraction (2.5).

---

## 0. Install (about 15 minutes)

You need Python 3.10 or newer. Check with `python --version`.

```bash
cd investigator
python -m venv .venv
# Windows:        .venv\Scripts\activate
# macOS / Linux:  source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
pytest -q
```

Expected: `52 passed`. The tests use a fake SEC server, so they need no internet. If any test fails, stop and fix it first.

## 1. Configure

Open `configs/default.yaml` and set your identity. The SEC refuses automated requests without one (HTTP 403):

```yaml
sec:
  user_agent: "Firstname Lastname your.name@university.edu"
```

Read the rest of the file too. Every setting is commented, and you should be able to explain each in your defence.

```bash
python scripts/00_check_setup.py --online
```

Expected: `All checks passed.` and the number of tickers in the SEC's ticker file.

## 2. A small test download first

```bash
python scripts/01_download_sec.py --tickers NVDA AMD --max-per-form 1
```

This fetches the newest 10-K, 10-K/A (if any), 10-Q and earnings 8-K per company, plus their XBRL facts.

**Check:**

- `data/manifest.csv` has one row per file. Open it in a spreadsheet and look at the columns.
- `data/raw/NVDA/<accession>/` holds the raw files. Open the 10-K `.htm` in your browser: this is what the parser reads.

## 3. Test ingestion and inspect the result

```bash
python scripts/03_ingest.py
python scripts/04_inspect.py --samples 8
```

**Check, and write down what you see (it goes into the report):**

- [ ] **10-K section coverage**: Items 1, 1A, 7 and 8 found in every 10-K. If not, see Troubleshooting.
- [ ] **Random chunks**: clean text, whole sentences, a correct header. Tables readable as `Revenue | $60,922 | $26,974`.
- [ ] **Fiscal labels**: 10-K/10-Q headers say `FY2024` or `Q2 FY2025`, taken from the XBRL facts.
- [ ] **Documents with no chunks**: should be none.
- [ ] `data/processed/ingest_errors.csv`: should be empty.

Run `03_ingest.py` again: every file is reported `unchanged`. That is the incremental behaviour requirement A asks for.

## 4. Download the full corpus

```bash
python scripts/01_download_sec.py --dry-run     # see what would be fetched
python scripts/01_download_sec.py               # fetch it
```

With the default 15 companies and filings from 2021-01-01 to 2025-06-30, expect several hundred files and roughly 1 GB.
That can take 10–30 minutes, depending on your connection. If it stops, run the same command again: finished files are skipped.

If your laptop or disk is small, cut `corpus.tickers` to 8–10 companies. Keep companies that do business with each other.

## 5. Add PDFs (your manual source)

1. Download 1–2 annual or sustainability report PDFs per company from investor-relations pages. Pick text PDFs, not scans.
2. Save them under `data/raw/manual/`.
3. Run `python scripts/02_register_manual.py` once. It creates `data/manual_sources.csv`.
4. Add one row per PDF to that CSV:

   ```text
   path,url,ticker,company,title,published,terms_note
   data/raw/manual/nvda_ar_2024.pdf,https://...,NVDA,NVIDIA CORP,NVIDIA Annual Report 2024,2024-04-01,"Investor-relations website; used for non-commercial research with citation"
   ```

5. Run `python scripts/02_register_manual.py` again. Then run `03_ingest.py` (only the new PDFs are processed) and `04_inspect.py`.

## 6. Fill in the datasheet

Complete `reports/DATASHEET.md` with the numbers from `04_inspect.py`. It is a graded item (provenance, scope, limitations) and takes 30 minutes now, or much longer at the end.

## 7. Save your work in git

```bash
git init
git add .
git commit -m "Phase 1: corpus acquisition and ingestion"
```

`.gitignore` keeps `data/raw/` and `data/processed/` out of git, because they are large and can be rebuilt. `data/manifest.csv` **is** committed: it records exactly what your corpus contains.

---

## Exercises: make the code yours before the defence

1. **Explain the table-of-contents handling.** Read `split_items()` in `src/investigator/ingest/parsers.py`. Why does the longest occurrence of each heading win? Why must a dropped run start at the first heading? Find a 10-K in your corpus where coverage fails, and fix the parser.
2. **Two-row table headers.** SEC tables often have two header rows (years, then "in millions"). Change `Chunker._pack_table()` to repeat both, and add a test.
3. **First evidence for requirement A.** Time `03_ingest.py --force` (full rebuild) against adding one new document. Record both numbers in `reports/results/`.
4. **Write your 10 sample questions now** (guide, Step 1). For each one, find the answer in the database. If you can't, your corpus is missing something; fix that before Phase 2.
5. **Count tokens exactly.** Once you choose an embedding model (Step 3), set `chunking.tokenizer` to its name, re-ingest with `--force`, and compare chunk sizes with the estimate.

### Looking inside the database

```bash
python -c "import sqlite3; c = sqlite3.connect('data/processed/corpus.db'); [print(r) for r in c.execute('SELECT section, COUNT(*) FROM chunks GROUP BY section ORDER BY 2 DESC LIMIT 20')]"
```

For a graphical view, open the file with DB Browser for SQLite (free). Useful queries:

```sql
-- every revenue fact NVIDIA reported, with the filing it came from
SELECT period_start, period_end, val, form, filed, accn FROM facts
WHERE ticker = 'NVDA' AND tag = 'Revenues' ORDER BY period_end, filed;

-- the same period reported with different values = a restatement (useful for Step 6)
SELECT tag, period_start, period_end, COUNT(DISTINCT val) AS versions FROM facts
WHERE ticker = 'NVDA' GROUP BY tag, period_start, period_end HAVING versions > 1;
```

---

## Phase 2a: classification and duplicates (Steps 2.3–2.4)

New libraries (numpy, scikit-learn), so install once more, then run the tests:

```bash
pip install -r requirements.txt
pytest -q
```

Expected: `52 passed`.

### Step 2.3: classify documents from their text

```bash
python scripts/05_classify_documents.py --labels fine    # EDGAR's filing slots as classes (the "before")
python scripts/05_classify_documents.py                  # merged, content-based classes (default, the "after")
```

Each run writes its own results file (`doc_classifier_fine.json`, `doc_classifier_merged.json`); the database keeps the labels of the last run, so run the merged one last.

**Why two label schemes:** with filing slots, EX-99.2 exhibits are never recognised (F1 0.0 on the real corpus). Only 4 companies file them (NVIDIA, AMD, ADI, Intel), and they read like the press release they accompany, so under company-grouped evaluation there is nothing general to learn. "merged" defines the class by content: press releases and their supplementary exhibits are both `earnings_release`. Report both: the comparison shows why the label definition matters.

The labels come free from EDGAR (10-K → annual report, 10-Q → quarterly report, 8-K EX-99.1 → press release, other EX-99.x → supplementary exhibit). The classifier must recognise them from the words alone, so it also works for files without metadata.

**Read the output like an examiner would:**

- [ ] **Majority baseline**: the floor. Your model must beat it clearly.
- [ ] **Keyword rules vs TF-IDF + logistic regression**: if the rules are already near-perfect, say so. Cover pages print "FORM 10-K".
- [ ] **The masked ablation** (`masked_cover_words`) removes cover-page giveaways. Rules should collapse; a model that learned the *content* of each document type should hold. This is your evidence that the classifier is not just reading the cover.
- [ ] **Confusion matrix**: press releases and supplementary exhibits (CFO commentary) are the hard pair. Explain why.
- [ ] **Out-of-scope**: your PDF(s) are a class too small to train on. A good classifier says "uncertain" instead of forcing a wrong label.

Saved: `reports/results/doc_classifier.json` (all metrics), `models/doc_classifier.joblib`, and `documents.doc_class` in the database.

### Step 2.4: find exact and near-duplicates

```bash
python scripts/06_find_duplicates.py
```

The first run computes about 90,000 MinHash signatures (a few minutes; the document stage prints progress every 100 documents); later runs reuse them and only hash new or changed text. **Don't press keys while it runs**: Ctrl+C stops it.

**Two thresholds:** chunks use 0.8; whole documents use 0.9 (`--doc-threshold`). Consecutive 10-Qs of one company share about 80% of their wording, so at 0.8 different quarters were flagged as "duplicates"; true copies (re-filed or copied documents) sit near 1.0.

**Read the output:**

- [ ] **Document level**: amendments (10-K/A) and repeated filings.
- [ ] **Chunk level, share by section type**: risk factors are copied from year to year, so expect a high share in Item 1A. That matters later: duplicate evidence should be cited once, and the *changed* sentences between years are candidates for Step 6.
- [ ] **Planted evaluation**: recall on near-copies of real chunks per kind of change, false-positive rate on random pairs, and how close the MinHash estimate is to the true Jaccard.
- [ ] **Precision by hand**: open `reports/results/dedup_pairs_to_label.csv`, fill the last column with `y` or `n` for the 50 pairs, and report the share of `y`. The planted test measures recall; only your labels measure precision on real data.

### Exercises (good material for the report)

1. **Threshold sweep:** run with `--threshold 0.7` and `--threshold 0.9`. How do group counts and planted recall change? Pick a threshold and justify it.
2. **Chunk length matters:** deleting one sentence from a 40-word chunk removes far more shingles than from a 200-word chunk. Compare planted recall with what you expect from your chunk sizes.
3. **Read 10 groups in Item 1A:** are they true duplicates, or the same paragraph with one number changed? The second kind are exactly the "differences in reporting period" that Step 6 must handle.

## How the code is organised

```text
configs/default.yaml              every tunable value
scripts/00_check_setup.py         Step 0: environment check
scripts/01_download_sec.py        Step 1: SEC filings, earnings exhibits, XBRL facts
scripts/02_register_manual.py     Step 1: hand-collected PDFs
scripts/03_ingest.py              Step 2: parse, chunk, store (incremental)
scripts/04_inspect.py             Step 2: statistics and samples to check by eye
scripts/05_classify_documents.py  Step 2.3: document classifier with baselines and ablation
scripts/06_find_duplicates.py     Step 2.4: MinHash + LSH duplicates, planted evaluation
scripts/07_extract_entities.py    Step 2.5: NER, entity linking, relations, knowledge graph
scripts/08_score_labels.py        precision with confidence intervals from your hand labels
scripts/09_build_indexes.py       Step 3: BM25 index and chunk embeddings (incremental)
scripts/10_search.py              Step 3: search from the command line
scripts/11_eval_retrieval.py      Step 3: evaluation with baselines, ablations, failure analysis
scripts/12_train_section_classifier.py  Step 4: fine-tuning (full, LoRA) against baselines
scripts/13_find_contradictions.py Step 5: restatements, text vs XBRL, textual contradictions
scripts/14_ask.py                 the demo: ask questions, see citations and the self-check
scripts/15_eval_system.py         Step 8: 68 questions, baselines, ablations, generation
scripts/16_optimise.py            Step 7: latency, memory, compression, quantisation
scripts/17_make_report.py         all results into reports/RESULTS.md
scripts/run_all.py                every remaining step in order, with logs
eval/gold_queries.csv             the hand-written evaluation questions and their answer specifications
src/investigator/acquire/         edgar.py (polite SEC client), manifest.py, pipeline.py
src/investigator/ingest/          parsers.py, normalise.py, chunker.py, store.py, pipeline.py, inspect.py
src/investigator/process/         classify.py (2.3), dedup.py (2.4), entities.py, relations.py, extract.py (2.5),
                                  labels.py (scoring hand labels)
src/investigator/retrieve/        text.py, bm25.py, dense.py, meta.py (filters), search.py, load.py,
                                  xbrl.py (fact book), router.py, graph.py, multistep.py, numbers.py
src/investigator/models/          pairs.py (reranker, NLI), qa.py, llm.py, finetune.py, load.py
src/investigator/answer/          engine.py (the question-answering pipeline), selfcheck.py
src/investigator/contradict.py    Step 5 detectors
src/investigator/evaluate/        silver.py (questions from XBRL), metrics.py, retrieval.py, gold.py, system.py
tests/                            offline tests with a fake SEC server and sample files
reports/DATASHEET.md              dataset documentation to complete
```

## Troubleshooting

| Problem | Cause and fix |
| --- | --- |
| `403 Forbidden` | `sec.user_agent` is missing a name or email, or requests came too fast. Fix the config; keep `min_interval_s` at 0.15 or more. |
| SSL or proxy errors on a university network | Try another network, or set the `HTTPS_PROXY` environment variable your network requires. |
| A 10-K produces only "Full text" | Its item headings use an unusual format. Print the parsed text around "Item 7" and adjust `ITEM_RE` in `parsers.py`. |
| `no extractable text (scanned PDF?)` | The PDF is an image. Choose another PDF; OCR is out of scope. |
| A ticker is "not found in the SEC ticker file" | It may be delisted, renamed or a foreign filer (20-F). Replace it. |
| Windows: `python3` not found | Use `python`. In `manual_sources.csv`, use forward slashes in paths. |
| `spaCy model 'en_core_web_sm' is not installed` | `pip install -r requirements.txt` again, or `python -m spacy download en_core_web_sm`. |
| `07_extract_entities.py` is slow | Try `--processes 2`. If it fails on Windows, go back to 1 and let the full run finish; it can be resumed. |
| `08_score_labels.py` says no rows are labelled | Write only `y` or `n` in the last column, and save as CSV, not as .xlsx. |
| Warning about symlinks from `huggingface_hub` | Harmless on Windows: the model is stored without symlinks and uses a little more disk space. |
| `10_search.py` says "using BM25 only" | The embeddings are missing or incomplete: run `python scripts/09_build_indexes.py`. |

## Phase 2b: entities, relations and the knowledge graph (Step 2.5)

New libraries: spaCy, its small English model and networkx. `requirements.txt` installs the model too:

```bash
pip install -r requirements.txt
python scripts/00_check_setup.py
pytest -q
```

Expected: the setup check shows `[ok] spaCy model en_core_web_sm`, and the tests show `101 passed`.

### Run it: a short trial first, then everything

```bash
python scripts/07_extract_entities.py --limit 2000
python scripts/07_extract_entities.py
```

The trial prints a speed in chunks per second. Divide your number of text chunks (about 65,000) by it to know how long the full run takes, usually 10 to 20 minutes on a laptop. The full run continues where the trial stopped, saves every 2,000 chunks, and prints progress. If it is interrupted, run the same command again: finished chunks are skipped. The first run also downloads the SEC ticker file (about 10,000 company names) used for entity linking.

### What happens to each text chunk

| Stage | Method | Output |
| --- | --- | --- |
| Named entities | spaCy `en_core_web_sm`, NER component only (same entities, about 2.5 times faster) | ORG, PERSON, GPE, PRODUCT, MONEY, PERCENT, DATE |
| Metrics | phrase rules, case-insensitive | METRIC with a canonical id: "net sales" → `revenue` |
| Periods | DATE spans plus regex, normalised | "the fourth quarter of fiscal 2024" → `FY2024-Q4`, "three months ended July 30, 2023" → `3M-ending-2023-07-30` |
| Entity linking | alias table: SEC company names without legal suffixes, plus curated short names | ORG with a CIK. Also corrects the model: it tags "Qualcomm" as PERSON |
| Gazetteer | case-sensitive list of known company names | ORG mentions the model misses: it finds no entity at all in "NVIDIA Corporation today reported" |
| Filters | domain lists | drops spans that are not organisations ("Consolidated Financial Statements", "Board of Directors"), relabels laws ("Securities Exchange Act") as LAW, ignores years outside 1990–2035 |
| Relations | sentence patterns | `REPORTS`, `CUSTOMER_OF`, `SUPPLIER_OF`, `COMPETES_WITH`, `ACQUIRED`, `AGREED_TO_ACQUIRE` (pending deals), `PARTNERS_WITH`, `EXECUTIVE_OF` |

Table chunks and XBRL fact chunks are skipped, because they are already structured. Every relation keeps its evidence sentence and chunk id, so any answer built on it can be cited.

### Read the output

- [ ] **Mentions by label and by source.** `model` = spaCy alone, `model+link` = spaCy and then matched to a known company, `gazetteer` = found only by the name list, `rule` = metrics and regex periods.
- [ ] **Linking rate.** The share of ORG mentions that got a CIK. Read the **top unlinked** list: government bodies (no CIK by design), product lines tagged as ORG (model errors), and real companies missing an alias. Add the last kind to your config (below) and run with `--force`.
- [ ] **REPORTS facts.** How many state their period in the sentence, and how many only inherit it from the chunk header. Step 6 compares these numbers with XBRL facts to find contradictions.
- [ ] **Knowledge graph.** Edges seen in 2 or more filings are better supported than edges from one sentence. Each edge stores its filings and periods, so Step 3 can answer "who competed with AMD in FY2023?"

Saved: tables `mentions` and `relations` in the database, `data/processed/knowledge_graph.graphml` (opens in Gephi), `reports/results/entities.json`.

### Measure precision by hand (Step 2.5 evaluation)

Rule-based extraction has no labelled test set, so you make a small one. Open the two sheets in Excel or VS Code, write `y` or `n` in the column `correct (y/n)`, and save as CSV:

- `reports/results/ner_sample_to_label.csv`: 90 mentions; the entity is marked `[[like this]]` in its context. `y` means both the span and the label are right.
- `reports/results/relations_sample_to_label.csv`: 10 relations per type. `y` means the sentence states the relation.

Then score them, together with the duplicate pairs from Step 2.4:

```bash
python scripts/08_score_labels.py
```

You get precision per label, per source and per relation type, with a 95% Wilson confidence interval. With only 10 to 30 labels per group, the interval is wide, and the report should say so: "precision 0.90 [0.60, 0.98] on 10 labels" is honest, "90% precision" alone is not. Labelling takes 30 to 45 minutes.

### Add your own aliases

When the top unlinked list shows a company you care about, add it to `configs/default.yaml` under its ticker. A company that is no longer listed (acquired, so not in today's SEC ticker file) can be given by its CIK number instead:

```yaml
entities:
  spacy_model: en_core_web_sm
  extra_aliases:
    TSM: ["Taiwan Semi"]
    1124610: ["VMware"]      # CIK of VMware, Inc. (look it up on EDGAR full-text search)
```

Companies without a ticker that matter in this supply chain (Samsung, SK hynix, Foxconn, and acquired companies such as VMware, Xilinx, Maxim and Mellanox) are already known by name in `entities.py` (`COMPANIES_WITHOUT_TICKER`), so their name variants become one graph node.

Then `python scripts/07_extract_entities.py --force` processes everything again.

### Known limitations (write them in the report)

1. **Mostly filer-centred relations.** Acquisitions recognise a third-party acquirer ("Broadcom completed its acquisition of VMware" in a Dell filing), but for suppliers, customers, competitors and partners one side is always the filer. "Lam Research sells to Samsung" in an NVIDIA filing would become a wrong NVIDIA relation.
2. **Pattern recall.** A relation phrased in an unusual way is missed. Precision is measured; recall is not, unless you also label sentences the patterns did not match.
3. **One period per metric.** "Revenue was $60.9 billion, up from $27.0 billion in fiscal 2023" keeps only the first value. Step 6 will need the comparison value too.
4. **A small model.** `en_core_web_sm` is the fastest spaCy model and the least accurate. Step 4 compares it with a transformer model on your labelled sample.

### Exercises

1. **Gazetteer ablation:** compare the ORG precision of `model` and `gazetteer` mentions in `08_score_labels.py`, and count how many linked mentions come only from the gazetteer. What would the graph lose without it?
2. **Read 20 REPORTS facts** for one company and compare them with its XBRL facts (`SELECT * FROM facts WHERE ticker = 'NVDA' AND tag = 'Revenues'`). Do the numbers agree? Disagreements are the first test cases for Step 6.
3. **Graph question:** in Python, load `knowledge_graph.graphml` with `networkx.read_graphml` and list everyone who appears as a supplier of two or more of your companies.

## Phase 3a: retrieval (Step 3, requirement B)

New libraries: PyTorch (CPU version, about 200 MB) and sentence-transformers. Install, then run the tests:

```bash
pip install -r requirements.txt
pytest -q
```

Expected: `116 passed`.

### Step 3.1–3.2: build the indexes

```bash
python scripts/09_build_indexes.py --limit 1000
python scripts/09_build_indexes.py
```

The first command builds the BM25 index (under a minute) and embeds a trial of 1,000 chunks. It prints the speed and how long the rest will take. The first run also downloads the embedding model (about 130 MB). The second command embeds all remaining chunks, which takes 20 to 60 minutes on a laptop CPU, saving every 1,024 chunks. If it is interrupted, run it again: it continues where it stopped.

If the embedding speed is below about 25 chunks per second, switch to a model that is twice as fast (and somewhat less accurate) by adding this to `configs/default.yaml`, then run the command again:

```yaml
retrieval:
  embedding_model: sentence-transformers/all-MiniLM-L6-v2
```

### Search

```bash
python scripts/10_search.py "What was NVIDIA's revenue in fiscal 2024?"
python scripts/10_search.py "export control risks" --compare
```

The output first shows how the question was understood (companies and periods), then the chunks with their citation header. `*` marks a chunk from the asked period; "+N copies" means near-duplicates of that chunk in other filings were collapsed. `--compare` runs BM25, dense and hybrid one after another, which is a good way to see how they differ.

### How it works

| Part | Method | Why |
| --- | --- | --- |
| BM25 | written from scratch on a sparse term matrix (`retrieve/bm25.py`), tested against the textbook formula | exact words: tickers, metric names, numbers |
| Tokeniser | "fiscal 2024", "FY24" and the header's "FY2024" all become `fy2024`; "fourth quarter" becomes `q4`; plurals folded | a question and a chunk must use the same period words |
| Dense | `BAAI/bge-small-en-v1.5` embeddings of header + chunk, exact cosine search | paraphrases: "sales" vs "revenue", "chip shortage" vs "supply constraints" |
| Hybrid | Reciprocal Rank Fusion: score = Σ 1 / (60 + rank) | combines both without calibrating their scores |
| Company filter | names, short names and tickers in the question; only those companies are searched | "NVIDIA's revenue" must not return AMD's |
| Period filter | soft by default: chunks from the asked period move 20 places up; `--period hard` keeps only them | a fiscal 2024 figure is also printed in the fiscal 2025 10-K |
| Earnings releases | an 8-K takes the fiscal label of the company's next 10-Q or 10-K (filed within 75 days) | releases have no XBRL labels of their own |
| Duplicate collapse | near-duplicates from Step 2.4 shown once | risk factors repeat every year |

### Step 3 evaluation

```bash
python scripts/11_eval_retrieval.py
python scripts/11_eval_retrieval.py --ablations --grid
```

**The questions** are generated from your XBRL facts, about 300 of them, for example "What was AMD's net income in fiscal 2023?". A chunk counts as relevant if it comes from that company and contains the reported figure in a format filings use ("60,922", "$60.9 billion"). The question never contains the number, so a method only scores by finding the text that states it. The set is saved in `reports/results/silver_queries.csv` for your appendix.

**Read the output:**

- [ ] **Raw baselines:** BM25, dense and hybrid with no filters. Which one finds the figure more often?
- [ ] **One change at a time:** + company filter, + period (soft or hard), + duplicate collapse. Each line shows what that design decision is worth.
- [ ] **Paired differences:** an interval that excludes 0 means a real difference on these questions, not chance.
- [ ] **By question type:** annual, quarterly and balance-sheet ("at the end of fiscal 2024") questions.
- [ ] **Ablations** (`--ablations`): BM25 without the period tokens, without plural folding, with stop words, and without the context header. This tests the Step 2.2 claim that chunks need the header.
- [ ] **k1/b grid** (`--grid`): is the textbook default (1.2, 0.75) near the best? Report it as a sensitivity analysis. Choosing parameters on the same questions you report would overstate the result.
- [ ] **Failure analysis:** open `reports/results/retrieval_per_query.csv`, filter on `hit@10 = 0`, and read 10 failures. Typical causes: the figure is only in a table chunk, the question uses a word the filing does not, or the period was parsed wrongly.

**Limits of this test set (write them in the report):** the questions are factual look-ups of headline numbers. They say nothing about multi-hop, comparison or "why" questions. A chunk that states the figure in an unusual format counts as irrelevant. Hand-written questions with labelled answers come in Step 8.

## Final phase: everything else in one command (Steps 3–8, requirements B–G)

This version completes the project. After installing, one command runs every remaining step in order:

```bash
pip install -r requirements.txt
pytest -q
python scripts/run_all.py
```

Expected from `pytest -q`: `147 passed`. `run_all.py` takes 2 to 3 hours on a laptop, mostly unattended. The first run downloads about 2 GB of models. Each step prints its progress and saves a log in `reports/results/logs/`. A failed step does not stop the others, and the summary at the end says what to re-run. `python scripts/run_all.py --quick` (about an hour, no language model) is a good first pass if time is short.

| Step | Script | Requirement | Output in `reports/results/` |
| --- | --- | --- | --- |
| 1 | `07_extract_entities.py --relations-only` | A (fixes from Step 2.5) | relations table |
| 2 | `09_build_indexes.py` | B | BM25 index, embeddings |
| 3 | `11_eval_retrieval.py --ablations --grid` | B | `retrieval_eval.json` |
| 4 | `12_train_section_classifier.py` | C | `section_classifier.json` |
| 5 | `13_find_contradictions.py` | E | `contradictions.json`, `contradictions_to_label.csv` |
| 6 | `15_eval_system.py` | D, F, evaluation | `system_eval.json`, `system_per_query.csv` |
| 7 | `16_optimise.py` | G | `optimisation.json` |
| 8 | `17_make_report.py` | report | `reports/RESULTS.md` |

At the end, **`reports/RESULTS.md` contains every table for your written report**, filled with your numbers.

### Ask questions (the demo)

```bash
python scripts/14_ask.py "What was NVIDIA's revenue in fiscal 2024?"
python scripts/14_ask.py "Who is the CEO of the company that acquired Xilinx?" --explain
python scripts/14_ask.py --generate "What risks do export controls pose to NVIDIA?"
python scripts/14_ask.py
```

You get the answer with numbered citations, the self-check verdict ("supported", "partial", or "abstained"), a confidence score, and the cited passages. `--explain` also shows how the question was routed, every search step, and the check of each sentence. With no question, it asks interactively.

### How a question is answered

1. **Router** (`retrieve/router.py`). It decides the question type: factual, comparative, trend, relational, contradiction or explanatory. It also finds the companies, periods, metric and relation in the question.
2. **Scope check.** A period after the corpus, or a figure question about a company that is not in the corpus, gets an abstention instead of a guess.
3. **Evidence.** (The cross-encoder reranker is off by default: on this corpus it lowered accuracy and cost about 4 s per question on a laptop CPU. `--rerank` turns it on; the evaluation reports it as an ablation.)
   - *XBRL look-up* (`retrieve/xbrl.py`): the company's own reported figure. It is cited to a passage that states it, and fourth quarters are derived as the year minus Q1–Q3.
   - *Knowledge graph* (`retrieve/graph.py`): one hop, the intersection of two companies' neighbours, chained questions ("the CEO of the company that acquired Xilinx"), and ranking by co-mention.
   - *Multi-step search* (`retrieve/multistep.py`): one search per company or year, reranked by a cross-encoder. If no figure comes back, it retries with the metric's other names.
4. **Draft.** Templates from verified structured data, or the most relevant sentences (cross-encoder) for open questions, or a short span (QA model) for "who/which" questions. With `--generate`, the small language model writes the answer from numbered evidence.
5. **Self-check** (`answer/selfcheck.py`). Every sentence must have its numbers found in the cited passages (rounding allowed) and be entailed by them (NLI model). Unsupported sentences are dropped. A generated answer that fails falls back to the verified draft, and if nothing survives, the system abstains.
6. **Contradictions.** If the filings disagree on the figure asked about (a restatement), the answer says so.

### The transformer models (requirement C)

| Model | Use | Size |
| --- | --- | --- |
| `BAAI/bge-small-en-v1.5` | dense retrieval (bi-encoder) | 33M |
| `cross-encoder/ms-marco-MiniLM-L6-v2` | reranking, sentence selection | 22M |
| `cross-encoder/nli-distilroberta-base` | self-check, textual contradictions | 82M |
| `deepset/tinyroberta-squad2` | extractive answers, "no answer" detection | 82M |
| `Qwen/Qwen2.5-0.5B-Instruct` | answer generation | 494M |
| `sentence-transformers/all-MiniLM-L6-v2` | fine-tuned for section classification: full fine-tuning vs LoRA vs frozen probe | 22M |

All of them can be changed in `configs/default.yaml` (see `models/__init__.py` for the names):

```yaml
models:
  generator: Qwen/Qwen2.5-1.5B-Instruct    # better answers, about 3 times slower
```

### Evaluation (68 hand-written questions)

`eval/gold_queries.csv` covers 8 types: factual, comparative, trend, relational, multi-hop, explanatory, contradiction, and unanswerable. Expected figures are read from your XBRL facts at scoring time, so they are the companies' own numbers. `15_eval_system.py` compares:

- **baselines:** BM25 + QA; hybrid + reranker + QA
- **the full system**
- **six ablations:** each removes one part (router, multi-step, XBRL look-up, graph, reranker, self-check)
- **the full system with generation**

For each, you get accuracy by type with confidence intervals, faithfulness (the share of answer sentences supported by evidence), abstention precision and recall, router accuracy, evidence recall, latency, and whether higher confidence means more accurate answers.

**Failure analysis:** open `system_per_query.csv`, filter on `config = FULL (extractive)` and `correct = 0`, and read the `steps` column. It shows where each failure started (routing, search, extraction, or the check). Group 10–15 failures by cause for the report.

### What to write in the report (checklist)

- [ ] Corpus and datasheet: Section 1 of RESULTS.md and `reports/DATASHEET.md`
- [ ] Each requirement A–G: method, the baseline it beats, and the ablation that shows what each part is worth
- [ ] Confidence intervals, and the paired differences (intervals that exclude 0)
- [ ] Hand-labelled precision (entities, relations, duplicates, contradictions): label the sheets and run `08_score_labels.py`, then `17_make_report.py` again
- [ ] Failure analysis with examples, and the known limitations listed in each phase section above
- [ ] Resource use: Section 7 of RESULTS.md (what each optimisation costs in accuracy)

### If something fails

| Problem | What to do |
| --- | --- |
| A model cannot be downloaded | Check the internet connection and re-run the step. The system keeps working without that model and says so (`[note] could not load ...`). |
| `run_all.py` stopped or a step failed | `python scripts/run_all.py --from N` with the step number from the summary. Send the log from `reports/results/logs/`. |
| Out of memory | Close other programs. Use `--skip-llm`, or set a smaller generator in the config. |
| Fine-tuning is too slow | `python scripts/12_train_section_classifier.py --quick` or `--skip-full`. |
