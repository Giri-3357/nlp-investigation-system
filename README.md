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
| 31 tests that run offline | Evidence that the pipeline is correct |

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

Expected: `31 passed`. The tests use a fake SEC server, so they need no internet. If any test fails, stop and fix it first.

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

## How the code is organised

```text
configs/default.yaml              every tunable value
scripts/00_check_setup.py         Step 0: environment check
scripts/01_download_sec.py        Step 1: SEC filings, earnings exhibits, XBRL facts
scripts/02_register_manual.py     Step 1: hand-collected PDFs
scripts/03_ingest.py              Step 2: parse, chunk, store (incremental)
scripts/04_inspect.py             Step 2: statistics and samples to check by eye
src/investigator/acquire/         edgar.py (polite SEC client), manifest.py, pipeline.py
src/investigator/ingest/          parsers.py, normalise.py, chunker.py, store.py, pipeline.py, inspect.py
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

## Next: Phase 2

Phase 2 is document classification, duplicate detection, and entity and relation extraction (guide sections 2.3–2.5). Start it once `04_inspect.py` looks clean on the full corpus.
