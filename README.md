# Intelligent Multi-Document Investigation System

An NLP application that investigates SEC filings of 15 semiconductor and hardware companies. It answers
questions with traceable evidence, connects information across documents, detects contradictions and keeps
supported facts apart from inferences, conflicting evidence, missing information and uncertainty.

- **Domain:** financial intelligence
- **Data:** 604 public SEC EDGAR documents, January 2021 to June 2025
- **Hardware:** runs on a laptop CPU, no GPU and no paid API
- **Author:** Giridhar Reddy Nalla, SRH University (NLP examination project)

| Result | Value |
| --- | --- |
| Answer accuracy, full system (68 test questions) | **92.4%** (95% interval 86–98%) |
| Baselines: BM25 + QA / hybrid + reranker + QA | 43.9% / 47.0% |
| Router accuracy | 98% |
| Self-check on 360 test claims (F1) | 0.94 |
| Time per question | under a second |
| Tests | 161 passed |

---

## 1. Architecture

![Architecture](reports/architecture.png)
![alt text](image-1.png)
**How a question is answered**

1. **Router** (`retrieve/router.py`) finds the question type (factual, comparative, trend, relational,
   contradiction, explanatory), the companies, periods, metric and relation, and picks the strategy.
2. **Scope check.** A question about a period after the corpus, or about a company that is not in it, gets
   an abstention instead of a guess.
3. **Evidence**, in one or more steps:
   - **XBRL look-up** (`retrieve/xbrl.py`): the company's own reported figure, cited to a passage that states it.
   - **Hybrid search** (`retrieve/search.py`): BM25 and dense results fused with Reciprocal Rank Fusion.
   - **Knowledge graph** (`retrieve/graph.py`): relations such as acquisitions and executives, including
     chained questions ("the CEO of the company that acquired Xilinx").
   - **Multi-step search** (`retrieve/multistep.py`): one sub-search per company or year, then combined.
4. **Answer extraction.** Templates from verified structured data, the most relevant sentences, or a short
   span from the extractive QA model. An optional small LLM can write the answer instead; it is off by default.
5. **Self-check** (`answer/selfcheck.py`). Each sentence must have its numbers found in the cited passages and
   be entailed by them (NLI). Unsupported sentences are dropped; if nothing survives, the system abstains.
6. **Answer** (`answer/sections.py`) in five parts: supported facts, inferences, conflicting evidence,
   missing information and uncertainty. Every fact has a numbered source.

---

## 2. Requirements coverage

| Requirement | Implementation | Main evidence |
| --- | --- | --- |
| **A** Document processing | Parsers for HTML, XBRL JSON and PDF; TF-IDF document classifier; MinHash near-duplicates; spaCy NER and relation patterns; metadata in SQLite; incremental ingest | Classifier macro-F1 0.99 with cover words hidden; 48% of chunks in near-duplicate groups |
| **B** Adaptive retrieval | BM25 written from scratch, dense (BGE-small), hybrid (RRF), XBRL look-up, knowledge graph; rule-based router | Router 98% correct; BM25 about 13 ms per query |
| **C** Transformer tasks | NLI, semantic similarity, extractive QA, relation extraction; MiniLM fine-tuned (full and LoRA) for section classification against TF-IDF and a majority baseline | TF-IDF 0.82, full fine-tuning 0.77, LoRA 0.64 macro-F1 |
| **D** Multi-step retrieval | Planner splits comparisons and trends into sub-searches; chained graph look-ups | Ablations in `15_eval_system.py` |
| **E** Contradictions and evidence | XBRL restatements (with stock splits), text vs XBRL with explained differences (basis, unit, company, period, scope), textual changes by NLI; five-part answers with sources | 4,552 figures compared: 845 agree, 1,692 explained, 2,015 unexplained |
| **F** Self-evaluation | Number check + NLI per claim, retry and abstention; tested independently on 60 true and 300 broken claims | F1 0.94 at 101 ms per claim |
| **G** Optimisation | Chunk size, embedding model, model size, retrieval depth, exact vs compressed index, context length, generation latency | `16_optimise.py`, `18_experiments.py` |
| **Evaluation** | 68 hand-written questions in 8 types, baselines, 6 ablations, runtime, failure analysis, 20 answers checked by hand against sec.gov | `15_eval_system.py`, `eval/reference_check.csv` |

---

## 3. Dataset

| Source | Format | Documents |
| --- | --- | --- |
| Annual reports (10-K, 10-K/A) | HTML (inline XBRL) | 66 |
| Quarterly reports (10-Q) | HTML (inline XBRL) | 205 |
| Earnings press releases (8-K exhibit 99) | HTML | 317 |
| XBRL company facts | JSON | 15 |
| Sustainability report | PDF | 1 |
| **Total** | | **604** |

- **Companies:** NVDA, AMD, INTC, MU, QCOM, AVGO, TXN, AMAT, LRCX, KLAC, ADI, MRVL, AAPL, DELL, HPQ.
- **After ingestion:** 90,197 text chunks, 390,882 XBRL facts and 1,042 knowledge-graph relations.
- **Provenance:** every file is listed in `data/manifest.csv` with its URL, hash and date.
- **Legal use:** SEC EDGAR filings are public. They were downloaded with a declared User-Agent at no more than about 7 requests per second, within the SEC's fair-access limit of 10.
- **No personal data** beyond the names of company executives published in the filings.
- **Full documentation:** `reports/DATASHEET.md`.

---

## 4. Installation

Python 3.10 or newer.

```bash
cd investigator
python -m venv .venv
# Windows:        .venv\Scripts\activate
# macOS / Linux:  source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
pytest -q                     # expected: 161 passed (offline, uses a fake SEC server)
```

## 5. Configuration

All settings are in `configs/default.yaml`. The SEC requires a name and an email in the User-Agent:

```yaml
sec:
  user_agent: "Firstname Lastname your.name@university.edu"
```

Check the setup:

```bash
python scripts/00_check_setup.py --online
```

## 6. Running the system

### Build the corpus (once)

```bash
python scripts/01_download_sec.py            # SEC filings and XBRL facts (10-30 min, resumable)
python scripts/02_register_manual.py         # registers the PDF(s) in data/raw/manual/
python scripts/03_ingest.py                  # parse, chunk, store (only new or changed files)
python scripts/04_inspect.py                 # statistics and samples
python scripts/05_classify_documents.py      # document classification
python scripts/06_find_duplicates.py         # exact and near-duplicates
python scripts/07_extract_entities.py        # entities, relations, knowledge graph
```

### Indexes, models, evaluation (one command)

```bash
python scripts/run_all.py              # 2-3 hours, unattended; logs in reports/results/logs/
python scripts/run_all.py --quick      # about 1 hour, no language model
python scripts/run_all.py --from 4     # resume from a step after a failure
```

`run_all.py` builds the indexes, evaluates retrieval, fine-tunes the section classifier, finds
contradictions, evaluates the system, runs the optimisation and writes `reports/RESULTS.md`.

Two further experiments:

```bash
python scripts/19_eval_selfcheck.py    # independent test of the self-check (10-15 min)
python scripts/18_experiments.py       # chunk size, embedding model, context length, model size (about 12 min)
python scripts/17_make_report.py       # rebuild RESULTS.md with all results
```

### Ask questions

```bash
python scripts/14_ask.py "What was NVIDIA's revenue in fiscal 2024?"
python scripts/14_ask.py "Who is the CEO of the company that acquired Xilinx?" --explain
python scripts/14_ask.py                # interactive
```

### Dashboard

```bash
streamlit run app.py --server.fileWatcherType none
```

Opens at http://localhost:8501 with one tab per requirement:

| Tab | Shows |
| --- | --- |
| Ask | Live answers: five evidence parts, sources, route and steps, check of each claim (D, E, F) |
| A Document processing | Formats, classification, duplicates, entities, relations, metadata, incremental addition |
| B Retrieval | Router decision; BM25, dense and hybrid side by side |
| C Transformer tasks | Models used; fine-tuned classifier against its baselines |
| E Contradictions | Detected differences with their explanations, two statements side by side |
| F Self-check evaluation | Checker tested on true and broken claims |
| G Optimisation | Measured trade-offs |
| Evaluation | Accuracy, baselines, ablations, retrieval metrics, failures, hand check |

To start without contacting Hugging Face, using only the models already downloaded (Windows PowerShell):

```powershell
$env:HF_HUB_OFFLINE = "1"
streamlit run app.py --server.fileWatcherType none
```

---

## 7. Models

All models are encoders except the optional generator, which is a decoder-only LLM using greedy decoding.

| Model | Task | Parameters | Default |
| --- | --- | --- | --- |
| `BAAI/bge-small-en-v1.5` | Dense retrieval (bi-encoder) | 33M | on |
| `deepset/tinyroberta-squad2` | Extractive question answering | 82M | on |
| `cross-encoder/nli-distilroberta-base` | Self-check, textual contradictions (NLI) | 82M | on |
| `sentence-transformers/all-MiniLM-L6-v2` | Fine-tuned for section classification | 22M | evaluation |
| `cross-encoder/ms-marco-MiniLM-L6-v2` | Re-ranking | 22M | off: it lowered accuracy |
| `Qwen/Qwen2.5-0.5B-Instruct` | Answer generation | 494M | off: 84.8% accuracy and 8.4 s per question |
| spaCy `en_core_web_sm` | Named entity recognition | small | on |

Model names can be changed in `configs/default.yaml` (see `src/investigator/models/__init__.py`).

---

## 8. Results

| Configuration | Accuracy |
| --- | --- |
| **Full system** | **92.4%** |
| Full system + LLM generation | 84.8% |
| Without router | 48.5% |
| Without XBRL look-up | 57.6% |
| Without knowledge graph | 81.8% |
| Without self-check | 93.9% |
| Without multi-step search | 92.4% |
| With re-ranker | 92.4% |
| Baseline B1: BM25 + QA | 43.9% |
| Baseline B2: hybrid + reranker + QA | 47.0% |

- **Main components.** The XBRL look-up and the router contribute most. Removing the XBRL look-up costs 34.8 points (95% interval 24–47).
- **Generation.** The LLM lowered accuracy by 7.6 points (interval 1.5–13.6) and took 8.4 s per question.
- **No measurable effect.** Multi-step search and the re-ranker made no difference on these questions.
- **Self-check.** It trades a little accuracy for faithfulness: without it, accuracy is 1.5 points higher, but unsupported sentences are shown.
- **Hand check.** Of 20 reference answers checked against sec.gov, 15 were correct, 3 had a minor flaw and 2 were partly correct (`eval/reference_check.csv`).
- **All tables.** Every table, with confidence intervals, is in `reports/RESULTS.md` and in the dashboard.

---

## 9. Project structure

```text
app.py                          Streamlit dashboard
configs/default.yaml            all settings
eval/gold_queries.csv           68 evaluation questions with answer specifications
eval/reference_check.csv        hand check of 20 answers against the filings
scripts/00-19_*.py              pipeline steps, evaluation and experiments (see section 6)
scripts/run_all.py              runs the remaining steps in order, with logs
src/investigator/acquire/       polite SEC client, manifest
src/investigator/ingest/        parsers, chunker, SQLite store, incremental pipeline
src/investigator/process/       classification, duplicates, entities, relations
src/investigator/retrieve/      BM25, dense, hybrid, router, XBRL, graph, multi-step
src/investigator/models/        NLI, re-ranker, QA, LLM, fine-tuning
src/investigator/answer/        answer engine, self-check, five answer sections
src/investigator/contradict.py  contradiction detectors
src/investigator/evaluate/      metrics, retrieval and system evaluation, self-check test
tests/                          161 offline tests
reports/RESULTS.md              all results tables
reports/DATASHEET.md            dataset documentation
```

---

## 10. Limitations

- **Fixed corpus.** The filings end in June 2025, so later events are unknown. For example, NVIDIA's CEO change in November 2026 is not in the corpus.
- **Relation extraction errors.** One test answer listed NVIDIA's cancelled Arm deal as an acquisition.
- **Sentence splitting.** The splitter cuts sentences at "U.S.".
- **Source data errors.** Some XBRL values carry wrong period dates; for example, Intel's first-half 2023 revenue appears with first-half 2022 dates. The contradiction detector cannot tell such errors from real restatements.
- **Self-check gaps.** It catches wrong numbers and negations well, but only 60% of claims with a wrong period.
- **Small models and budget.** Fine-tuning on a CPU budget did not beat the TF-IDF baseline, and larger models or longer training may change this.
- **Small test set.** 68 test questions give wide confidence intervals. Expected figures come from the same XBRL data the system uses, which is why 20 answers were also checked by hand.

## 11. Troubleshooting

| Problem | Fix |
| --- | --- |
| `403 Forbidden` from the SEC | Set a name and email in `sec.user_agent`. |
| `run_all.py` stopped | `python scripts/run_all.py --from N`, with N taken from the summary. |
| Warning about `HF_TOKEN` | Harmless. Set `HF_HUB_OFFLINE=1` to use the downloaded models only. |
| Dashboard still shows an old version | Stop it with Ctrl+C and start it again, then press F5 in the browser. |
| `10_search.py` says "using BM25 only" | Embeddings are missing: `python scripts/09_build_indexes.py`. |
