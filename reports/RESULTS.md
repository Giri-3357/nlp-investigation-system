# Results: Intelligent Multi-Document Investigation System

Generated 2026-12-10 by `scripts/17_make_report.py` from `reports/results/`. Numbers come from your own runs.

## 1. Corpus (Step 1, requirement A)

| form | documents |
|---|---|
| 8-K | 317 |
| 10-Q | 205 |
| 10-K | 65 |
| XBRL | 15 |
| REPORT | 1 |
| 10-K/A | 1 |

| chunk kind | chunks |
|---|---|
| facts | 1408 |
| table | 25087 |
| text | 63702 |

Companies: 15; XBRL facts: 390,882.

## 2. Document processing (Steps 2.3-2.5)

**Document type classifier**

see doc_classifier_merged.json

**Near-duplicates:** see `dedup_eval.json` (planted evaluation and duplicate shares).

**Entities:** 440,377 mentions; ORG linking rate 34.6%; relations: REPORTS 13863, SUPPLIER_OF 1569, ACQUIRED 1325, PARTNERS_WITH 1309, EXECUTIVE_OF 879, COMPETES_WITH 766, AGREED_TO_ACQUIRE 244, CUSTOMER_OF 143.

*Hand-labelled precision: not yet scored (label the sheets, run `08_score_labels.py`).*

## 3. Retrieval (Step 3, requirement B)

300 silver questions generated from XBRL facts.

| configuration | hit@1 | hit@10 | MRR@10 | nDCG@10 | ms |
|---|---|---|---|---|---|
| bm25 (raw) | 0.267 [0.22, 0.32] | 0.660 [0.60, 0.71] | 0.377 [0.33, 0.42] | 0.145 | 5 |
| dense (raw) | 0.157 [0.12, 0.20] | 0.467 [0.41, 0.52] | 0.239 [0.20, 0.28] | 0.111 | 10 |
| hybrid (raw) | 0.220 [0.17, 0.27] | 0.663 [0.61, 0.71] | 0.335 [0.29, 0.38] | 0.157 | 10 |
| hybrid +company | 0.217 [0.17, 0.27] | 0.660 [0.61, 0.71] | 0.334 [0.29, 0.38] | 0.157 | 11 |
| hybrid +company +period(soft) | 0.430 [0.37, 0.48] | 0.820 [0.78, 0.86] | 0.567 [0.52, 0.61] | 0.245 | 11 |
| hybrid +company +period(hard) | 0.433 [0.38, 0.48] | 0.903 [0.87, 0.93] | 0.588 [0.54, 0.63] | 0.304 | 11 |
| hybrid FULL (+collapse, sections) | 0.430 [0.37, 0.48] | 0.820 [0.78, 0.86] | 0.567 [0.52, 0.61] | 0.245 | 11 |
| bm25 FULL | 0.510 [0.45, 0.57] | 0.820 [0.78, 0.86] | 0.629 [0.58, 0.68] | 0.236 | 7 |
| dense FULL | 0.333 [0.28, 0.38] | 0.623 [0.57, 0.68] | 0.435 [0.39, 0.48] | 0.176 | 10 |
| bm25 FULL - period tokens | 0.493 [0.43, 0.55] | 0.770 [0.72, 0.82] | 0.593 [0.54, 0.64] | 0.217 | 7 |
| bm25 FULL - plural folding | 0.487 [0.43, 0.54] | 0.797 [0.75, 0.84] | 0.603 [0.56, 0.65] | 0.229 | 6 |
| bm25 FULL - stop words kept | 0.457 [0.39, 0.52] | 0.783 [0.74, 0.83] | 0.578 [0.53, 0.63] | 0.227 | 7 |
| bm25 FULL - no context header | 0.720 [0.67, 0.77] | 0.967 [0.95, 0.98] | 0.809 [0.77, 0.84] | 0.253 | 9 |

| comparison (MRR@10) | difference [95% CI] |
|---|---|
| bm25 FULL vs bm25 (raw) | +0.251 [+0.217, +0.286] |
| hybrid FULL (+collapse, sections) vs hybrid (raw) | +0.232 [+0.196, +0.267] |
| hybrid FULL (+collapse, sections) vs bm25 FULL | -0.062 [-0.106, -0.022] |
| hybrid FULL (+collapse, sections) vs dense FULL | +0.132 [+0.090, +0.174] |
| dense (raw) vs bm25 (raw) | -0.138 [-0.195, -0.085] |
| hybrid +company +period(hard) vs hybrid +company +period(soft) | +0.022 [+0.000, +0.043] |

## 4. Transformer fine-tuning (Step 4, requirement C)

Section classification, base model `sentence-transformers/all-MiniLM-L6-v2`; 2367 training and 1354 test passages; test companies AAPL, INTC, KLAC, QCOM (unseen in training).

| method | accuracy | macro-F1 [95% CI] | trainable parameters | minutes |
|---|---|---|---|---|
| majority class | 0.185 | 0.052 [0.05, 0.06] |  |  |
| TF-IDF + logistic regression | 0.818 | 0.823 [0.80, 0.84] |  | 0.3 |
| frozen MiniLM + LR (probe) | 0.784 | 0.793 [0.77, 0.81] | 2,304 | 3.5 |
| LoRA r=8 (2 epoch) | 0.631 | 0.643 [0.62, 0.67] | 76,038 | 19.9 |
| full fine-tuning (2 epoch) | 0.767 | 0.774 [0.75, 0.79] | 22,715,526 | 18.3 |

## 5. Contradictions (Step 5, requirement E)

- XBRL restatements: 135 (of which 21 are explained by stock splits)
- Text vs XBRL: 4552 comparable figures, 845 agree, 3187 disagree, 520 non-GAAP
- Textual (NLI): 491 pairs {'conflict': 0, 'change_over_time': 491}

## 6. End-to-end question answering (Steps 6 and 8, requirements D and F)

68 hand-written questions.

| configuration | accuracy [95% CI] | comparative | contradiction | explanatory | factual | multihop | relational | trend | unanswerable | faithfulness | abstain P/R | s/question |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| B1 baseline: BM25 + QA | 0.439 [0.32, 0.56] | 0.14 | 0.75 | 0.89 | 0.35 | 0.20 | 0.50 | 0.29 | 0.40 | 1.00 | 0.13/0.40 | 0.01 |
| B2 hybrid + reranker + QA | 0.470 [0.35, 0.59] | 0.00 | 0.75 | 0.89 | 0.18 | 0.40 | 0.67 | 0.71 | 0.40 | 1.00 | 0.17/0.40 | 1.77 |
| FULL (extractive) | 0.924 [0.86, 0.98] | 1.00 | 0.75 | 0.89 | 1.00 | 0.80 | 0.83 | 1.00 | 1.00 | 0.99 | 0.83/1.00 | 0.02 |
| FULL - router | 0.485 [0.36, 0.61] | 0.14 | 0.75 | 0.89 | 0.47 | 0.20 | 0.50 | 0.43 | 0.40 | 1.00 | 0.15/0.40 | 0.03 |
| FULL - multi-step | 0.924 [0.86, 0.98] | 1.00 | 0.75 | 0.89 | 1.00 | 0.80 | 0.83 | 1.00 | 1.00 | 0.99 | 0.83/1.00 | 0.02 |
| FULL - XBRL look-up | 0.576 [0.45, 0.70] | 0.00 | 0.75 | 0.89 | 0.41 | 0.80 | 0.83 | 0.14 | 1.00 | 0.99 | 0.62/1.00 | 0.02 |
| FULL - graph | 0.818 [0.73, 0.89] | 1.00 | 0.75 | 0.89 | 1.00 | 0.20 | 0.50 | 1.00 | 1.00 | 0.99 | 0.33/1.00 | 0.05 |
| FULL + reranker | 0.924 [0.86, 0.98] | 1.00 | 0.75 | 0.89 | 1.00 | 0.80 | 0.83 | 1.00 | 1.00 | 0.99 | 0.83/1.00 | 1.33 |
| FULL - self-check | 0.939 [0.88, 0.98] | 1.00 | 1.00 | 0.89 | 1.00 | 0.80 | 0.83 | 1.00 | 1.00 | 1.00 | 1.00/1.00 | 0.02 |
| FULL + generation (LLM) | 0.864 [0.79, 0.94] | 1.00 | 0.75 | 0.89 | 0.88 | 0.80 | 0.75 | 1.00 | 0.80 | 0.99 | 0.80/0.80 | 13.30 |

Full system: router accuracy 0.9836065573770492, evidence recall 0.9411764705882353, accuracy when confidence >= 0.6: 0.9322033898305084, below 0.6: 1.0.

| comparison (accuracy) | difference [95% CI] |
|---|---|
| FULL vs B1 baseline: BM25 + QA | +0.485 [+0.348, +0.636] |
| FULL vs B2 hybrid + reranker + QA | +0.455 [+0.318, +0.591] |
| FULL vs FULL - router | +0.439 [+0.303, +0.576] |
| FULL vs FULL - multi-step | +0.000 [+0.000, +0.000] |
| FULL vs FULL - XBRL look-up | +0.348 [+0.242, +0.470] |
| FULL vs FULL - graph | +0.106 [+0.015, +0.197] |
| FULL vs FULL + reranker | +0.000 [+0.000, +0.000] |
| FULL vs FULL - self-check | -0.015 [-0.045, +0.000] |
| FULL vs FULL + generation (LLM) | +0.061 [+0.015, +0.121] |

Failure analysis: `reports/results/system_per_query.csv` (filter `correct = 0`).

## 7. Resource optimisation (Step 7, requirement G)

| stage | median ms |
|---|---|
| bm25 search | 13.5 |
| query embedding | 58.7 |
| dense search | 24.9 |
| hybrid search | 28.8 |
| rerank 20 passages | 3835.8 |
| extractive QA, 4 passages | 2001.1 |
| NLI self-check, 6 pairs | 3882.0 |
| LLM answer (220 tokens max) | 21817.8 |

| vectors | MB | overlap@10 with exact | hit@10 | ms |
|---|---|---|---|---|
| float32 (exact) | 138.5 | 1.000 | 0.360 | 10.6 |
| float16 | 69.3 | 0.988 | 0.360 | 361.0 |
| int8 (per-dimension scale) | 34.6 | 0.977 | 0.350 | 84.4 |
| binary + float rescoring of top 100 | 4.3 | 0.800 | 0.340 | 77.7 |

| reranking | hit@1 | MRR@10 | ms |
|---|---|---|---|
| no reranker | 0.450 | 0.537 | 0 |
| rerank top 10 | 0.333 | 0.435 | 1955 |
| rerank top 20 | 0.267 | 0.386 | 4148 |
| rerank top 50 | 0.217 | 0.334 | 10042 |

Dynamic int8 quantisation of the reranker: x1.44 faster, same top-1 for 67% of questions, rank correlation 0.963.

Sizes (MB): database 530, bm25_index_file 9, bm25_in_memory 47, embeddings_in_db 69

