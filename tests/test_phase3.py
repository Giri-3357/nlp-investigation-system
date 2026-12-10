"""Phase 3a: tokenizer, BM25, dense index, metadata and filters, retriever, silver evaluation."""
import math
from collections import Counter

import numpy as np
import pytest

from investigator.evaluate.metrics import bootstrap_ci, paired_difference, per_query
from investigator.evaluate.retrieval import evaluate, write_per_query
from investigator.evaluate.silver import candidate_facts, generate, number_keys, value_keys
from investigator.ingest.chunker import Chunker
from investigator.ingest.schema import Document, Section
from investigator.ingest.store import Store
from investigator.retrieve.bm25 import BM25Index, corpus_signature, top_k
from investigator.retrieve.dense import DenseIndex, update_embeddings
from investigator.retrieve.meta import ChunkMeta, CompanyLexicon, find_periods, infer_8k_fiscal, parse_query
from investigator.retrieve.search import Retriever, index_texts
from investigator.retrieve.text import Tokenizer, fold_plural

RISK = ("Export controls on advanced data center products could reduce our revenue and increase the cost and "
        "complexity of our supply chain, and further restrictions could follow in future periods.")


class FakeEncoder:
    """Bag-of-words hashing encoder with the sentence-transformers encode() signature."""

    def __init__(self, dim=128):
        self.dim, self.tok, self.calls = dim, Tokenizer(), 0

    def encode(self, texts, batch_size=32, normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False):
        self.calls += len(texts)
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, t in enumerate(texts):
            for w in self.tok(t):
                out[i, hash(w) % self.dim] += 1.0
        norms = np.linalg.norm(out, axis=1, keepdims=True)
        return out / np.where(norms == 0, 1, norms)


# revenue in millions by (ticker, fiscal year, quarter)
REVENUE = {("NVDA", 2023, "FY"): 26974, ("NVDA", 2024, "FY"): 60922, ("NVDA", 2024, "Q3"): 18120,
           ("AMD", 2023, "FY"): 22680, ("AMD", 2024, "FY"): 25785, ("AMD", 2024, "Q3"): 6819}
COMPANY = {"NVDA": ("NVIDIA CORP", 1045810), "AMD": ("ADVANCED MICRO DEVICES INC", 2488)}
DATES = {("NVDA", 2023): "2023-02-24", ("NVDA", 2024): "2024-02-21", ("AMD", 2023): "2024-01-31",
         ("AMD", 2024): "2025-02-05"}


@pytest.fixture
def corpus(tmp_path):
    store = Store(tmp_path / "corpus.db")
    chunker = Chunker(target_tokens=60, overlap_tokens=0, min_tokens=5)

    def add(doc_id, meta, sections, fiscal=None, facts=None):
        meta = {"doc_id": doc_id, "sha256": doc_id, "path": "", "url": "", **meta}
        doc = Document(doc_id, meta.get("format", "html"), meta, sections, facts=facts or [])
        label = (f"FY{fiscal[0]}" if fiscal and fiscal[1] == "FY" else f"{fiscal[1]} FY{fiscal[0]}") if fiscal else \
            ("" if meta.get("source_type") == "xbrl_companyfacts" else f"filed {meta.get('filing_date')}")
        store.replace_document(doc, chunker.chunk_document(doc, label), fiscal)

    facts = {t: [] for t in COMPANY}
    for (t, fy, fp), rev in REVENUE.items():
        name, cik = COMPANY[t]
        if fp == "FY":
            filed = DATES[(t, fy)]
            acc = f"{t}-{fy}-K"
            add(f"{t}_10-K_{filed}", {"ticker": t, "cik": cik, "company": name, "form": "10-K", "accession": acc,
                                      "filing_date": filed, "period": f"{fy}-01-28"},
                [Section("Part II Item 7", f"Revenue for fiscal {fy} was ${rev:,} million. Our results reflect "
                                           f"demand across all markets during the year."),
                 Section("Part I Item 1A", RISK)], (fy, "FY"))
            release = f"{fy}-02-{int(filed[-2:]) - 10:02d}" if t == "NVDA" else f"{filed[:8]}{int(filed[-2:]) - 3:02d}"
            add(f"{t}_8-K_{release}_ex-99-1", {"ticker": t, "cik": cik, "company": name, "form": "8-K",
                                               "exhibit_type": "EX-99.1", "filing_date": release},
                [Section("EX-99.1", f"{name} today reported record results. Full-year revenue was ${rev / 1000:.1f} "
                                    f"billion. The outlook remains strong.")])
            start, days = f"{fy - 1}-01-30", 364
        else:
            filed = f"{fy - 1}-11-21"
            acc = f"{t}-{fy}-Q3"
            add(f"{t}_10-Q_{filed}", {"ticker": t, "cik": cik, "company": name, "form": "10-Q", "accession": acc,
                                      "filing_date": filed, "period": f"{fy - 1}-10-29"},
                [Section("Part I Item 2", f"Revenue for the third quarter was ${rev:,} million, driven by data center.")],
                (fy, "Q3"))
            start, days = f"{fy - 1}-07-31", 90
        end = str(np.datetime64(start) + np.timedelta64(days, "D"))
        facts[t].append({"cik": cik, "ticker": t, "taxonomy": "us-gaap", "tag": "Revenues", "label": "Revenues",
                         "unit": "USD", "period_start": start, "period_end": end, "val": rev * 1e6, "accn": acc,
                         "fy": fy, "fp": fp, "form": "10-K" if fp == "FY" else "10-Q", "filed": filed, "frame": None})
    for t, rows in facts.items():
        name, cik = COMPANY[t]
        sections = [Section(f"{r['form']} filed {r['filed']} (fiscal {r['fy']} {r['fp']}, accession {r['accn']})",
                            f"{name} reported Revenues of {int(r['val']):,} USD (XBRL Revenues).") for r in rows]
        add(f"{t}_companyfacts", {"ticker": t, "cik": cik, "company": name, "form": "", "format": "json",
                                  "source_type": "xbrl_companyfacts"}, sections, facts=rows)
    # the risk paragraph is a near-duplicate across 10-Ks (Step 2.4 output)
    risk = [r["chunk_id"] for r in store.query("SELECT chunk_id FROM chunks WHERE section = 'Part I Item 1A' ORDER BY chunk_id")]
    with store.conn:
        store.conn.executemany("INSERT INTO duplicates VALUES ('chunk', ?, 1, ?, 1.0, 1)", [(c, risk[0]) for c in risk])
    yield store
    store.close()


def make_retriever(store, dense=True):
    ids, texts = index_texts(store)
    bm25 = BM25Index().build(ids, texts)
    meta = ChunkMeta(store, ids)
    if not dense:
        return Retriever(store, meta, bm25)
    enc = FakeEncoder()
    update_embeddings(store, enc, "fake", ids, texts, log=lambda *_: None)
    return Retriever(store, meta, bm25, DenseIndex.load(store, "fake", ids), enc, {"query_prefix": ""})


# ------------------------------------------------------------------ tokenizer and BM25
def test_tokenizer_canonical_periods_and_numbers():
    t = Tokenizer()
    assert t("What was NVIDIA's total revenue in fiscal 2024?") == ["nvidia", "total", "revenue", "fy2024"]
    assert t("[NVIDIA CORP | 10-Q | Q3 FY2024 | Part I Item 2]") == ["nvidia", "corp", "10-q", "q3", "fy2024",
                                                                     "part", "item", "2"]
    assert t("the fourth quarter of fiscal year 2023: $22,103 million") == ["q4", "fy2023", "22103", "million"]
    assert t("FY24 R&D expenses") == ["fy2024", "r&d", "expense"]
    assert Tokenizer(periods=False, fold_plurals=False)("fiscal 2024 revenues") == ["fiscal", "2024", "revenues"]
    assert [fold_plural(w) for w in ["companies", "expenses", "analysis", "business", "revenues", "sales"]] == \
        ["company", "expense", "analysis", "business", "revenue", "sale"]


def _naive_bm25(docs, query, k1=1.2, b=0.75):
    tok = Tokenizer()
    toks = [tok(d) for d in docs]
    n, avg = len(toks), sum(map(len, toks)) / len(toks)
    out = []
    for d in toks:
        c, s = Counter(d), 0.0
        for t in tok(query):
            df = sum(1 for x in toks if t in x)
            if df:
                s += math.log(1 + (n - df + 0.5) / (df + 0.5)) * c[t] * (k1 + 1) / (c[t] + k1 * (1 - b + b * len(d) / avg))
        out.append(s)
    return np.array(out)


def test_bm25_matches_reference_formula(tmp_path):
    docs = ["nvidia revenue grew in fiscal 2024", "amd revenue fiscal 2024 data center", "intel foundry losses",
            "revenue revenue revenue nvidia nvidia", "short"]
    idx = BM25Index().build([str(i) for i in range(len(docs))], docs)
    for q in ["nvidia revenue fiscal 2024", "intel", "revenue revenue", "unknown words"]:
        for k1, b in [(1.2, 0.75), (0.9, 0.4), (2.0, 1.0)]:
            assert np.allclose(idx.scores(q, k1, b), _naive_bm25(docs, q, k1, b), atol=1e-5)
    idx.signature = "s"
    idx.save(tmp_path / "bm25.npz")
    again = BM25Index.load(tmp_path / "bm25.npz")
    assert np.allclose(again.scores("nvidia revenue"), idx.scores("nvidia revenue")) and again.signature == "s"
    sig = corpus_signature(["a"], ["x"], Tokenizer())
    assert sig != corpus_signature(["a"], ["y"], Tokenizer()) != corpus_signature(["a"], ["x"], Tokenizer(stopwords=False))


def test_top_k():
    s = np.array([0.0, 3.0, 1.0, 2.0])
    assert list(top_k(s, 2)) == [1, 3]
    assert list(top_k(s, 10, mask=np.array([True, False, True, True]))) == [3, 2, 0]
    assert len(top_k(s, 5, mask=np.zeros(4, dtype=bool))) == 0


# ------------------------------------------------------------------ dense
def test_embeddings_are_incremental(corpus):
    ids, texts = index_texts(corpus)
    enc = FakeEncoder()
    first = update_embeddings(corpus, enc, "fake", ids, texts, save_every=4, log=lambda *_: None)
    assert first["embedded"] == len(ids)
    assert update_embeddings(corpus, enc, "fake", ids, texts, log=lambda *_: None)["embedded"] == 0
    texts[0] += " changed"
    assert update_embeddings(corpus, enc, "fake", ids, texts, log=lambda *_: None)["embedded"] == 1
    d = DenseIndex.load(corpus, "fake", ids)
    assert d.coverage() == 1.0 and d.matrix.shape == (len(ids), 128)
    assert np.allclose(np.linalg.norm(d.matrix, axis=1), 1.0, atol=1e-2)       # float16 storage
    assert DenseIndex.load(corpus, "other-model", ids).coverage() == 0.0


# ------------------------------------------------------------------ metadata and query parsing
def test_8k_inherits_fiscal_label_of_next_filing(corpus):
    inferred = infer_8k_fiscal(corpus)
    assert inferred["NVDA_8-K_2024-02-11_ex-99-1"][:2] == (2024, "Q4")
    assert inferred["AMD_8-K_2025-02-02_ex-99-1"][:2] == (2024, "Q4")


def test_chunk_meta_and_period_masks(corpus):
    meta = ChunkMeta(corpus)
    facts = [i for i, c in enumerate(meta.ids) if c.startswith("NVDA_companyfacts")]
    assert {(int(meta.fy[i]), meta.fp[i]) for i in facts} == {(2023, "FY"), (2024, "FY"), (2024, "Q3")}
    q4 = meta.period_mask(["FY2024-Q4"])
    docs_q4 = {meta.doc_id[i] for i in np.flatnonzero(q4)}
    assert "NVDA_10-K_2024-02-21" in docs_q4 and "NVDA_8-K_2024-02-11_ex-99-1" in docs_q4
    assert "NVDA_10-Q_2023-11-21" not in docs_q4
    fy = {meta.doc_id[i] for i in np.flatnonzero(meta.period_mask(["FY2024"]))}
    assert "NVDA_10-K_2024-02-21" in fy and "NVDA_8-K_2024-02-11_ex-99-1" in fy
    assert "NVDA_10-Q_2023-11-21" not in fy and "NVDA_10-K_2023-02-24" not in fy     # a quarter, another year
    asof = {meta.doc_id[i] for i in np.flatnonzero(meta.period_mask(["3M-ending-2023-10-29"]))}
    assert asof == {"NVDA_10-Q_2023-11-21", "AMD_10-Q_2023-11-21"}


def test_query_parsing(corpus):
    lex = CompanyLexicon(corpus)
    assert lex.find("What was NVIDIA's revenue?") == ["NVDA"]
    assert lex.find("Compare Advanced Micro Devices and Nvidia") == ["AMD", "NVDA"]
    assert lex.find("amd vs nvda gross margin") == ["AMD", "NVDA"]
    assert lex.find("Amdocs revenue") == []
    assert find_periods("Compare fiscal 2023 and fiscal 2024") == ["FY2023", "FY2024"]
    assert find_periods("AMD revenue Q3 FY2024") == ["FY2024-Q3"]
    info = parse_query("What are NVIDIA's main risks?", lex)
    assert info.tickers == ["NVDA"] and info.section_hints and not info.periods


# ------------------------------------------------------------------ retriever
def test_bm25_search_with_filters(corpus):
    r = make_retriever(corpus, dense=False)
    q = "What was NVIDIA's revenue in fiscal 2024?"
    out = r.search(q, k=5, method="bm25", period="none")
    assert all(x.chunk_id.startswith("NVDA") for x in out.results)                # company filter
    hard = r.search(q, k=10, method="bm25", period="hard")
    assert hard.results and all(x.period_match for x in hard.results)
    assert "60,922" in hard.results[0].body
    soft = r.search(q, k=10, method="bm25", period="soft")
    assert [x.period_match for x in soft.results[:3]] == [True, True, True]
    assert all("18,120" not in x.body for x in soft.results[:3])                   # the Q3 figure ranks lower
    both = r.search(q, k=10, method="bm25", company="none", period="none")
    assert any(x.chunk_id.startswith("AMD") for x in both.results)


def test_duplicate_collapse(corpus):
    r = make_retriever(corpus, dense=False)
    on = r.search("export controls supply chain restrictions", k=5, method="bm25", company="none", period="none")
    off = r.search("export controls supply chain restrictions", k=5, method="bm25", company="none", period="none",
                   collapse=False)
    risk_on = [x for x in on.results if "Export controls" in x.body]
    risk_off = [x for x in off.results if "Export controls" in x.body]
    assert len(risk_on) == 1 and risk_on[0].duplicates == 3 and len(risk_off) == 4


def test_hybrid_rrf(corpus):
    r = make_retriever(corpus)
    out = r.search("NVIDIA revenue fiscal 2024", k=5, method="hybrid")
    assert out.results and out.results[0].score > 0
    assert out.results[0].score <= 2 / (r.rrf_k + 1) + 1e-9                     # at most rank 1 in both lists
    dense = r.search("NVIDIA revenue fiscal 2024", k=5, method="dense")
    assert dense.results and all(x.chunk_id.startswith("NVDA") for x in dense.results)


# ------------------------------------------------------------------ silver evaluation and metrics
def test_number_keys_and_value_keys():
    keys = number_keys("Revenue was $60.9 billion (60,922 in millions) in fiscal 2024; EPS $11.93; 60,922,000,000 USD")
    assert {"60.9b", "60922", "11.93", "60922000000", "plain:2024"} <= keys
    assert {"60922", "60922000000", "60.9b", "60.92b"} <= value_keys(60922e6, "flow")
    assert value_keys(11.93, "eps") == {"11.93"} and value_keys(0.15, "eps") == set()
    assert "2024" in value_keys(2024e6, "flow") and "plain:2024" not in value_keys(2024e6, "flow")


def test_silver_queries(corpus):
    facts = candidate_facts(corpus)
    assert {(f["ticker"], f["scope"], f["fy"]) for f in facts} >= {("NVDA", "annual", 2024), ("AMD", "quarter", 2024)}
    with corpus.conn:   # a fact from a filing that is not in the corpus (companyfacts go back to 2009)
        corpus.conn.execute("INSERT INTO facts (source_doc, cik, ticker, taxonomy, tag, unit, period_start, period_end, "
                            "val, accn, fy, fp, form, filed) VALUES ('NVDA_companyfacts', 1045810, 'NVDA', 'us-gaap', "
                            "'Revenues', 'USD', '2014-01-27', '2015-01-25', 4681507000, 'OLD-2015', 2015, 'FY', '10-K', "
                            "'2015-03-12')")
    assert all(f["fy"] != 2015 for f in candidate_facts(corpus))
    queries = generate(corpus, n_annual=10, n_quarter=10, n_instant=0, log=lambda *_: None)
    assert len(queries) == 6 and len({q["qid"] for q in queries}) == 6
    for q in queries:
        assert str(q["value"]) not in q["query"]
        bodies = [r["body"] for r in corpus.query(
            f"SELECT body FROM chunks WHERE chunk_id IN ({','.join('?' * len(q['relevant']))})", tuple(q["relevant"]))]
        assert all(set(q["value_keys"]) & number_keys(b) for b in bodies)
        assert all(c.startswith(q["ticker"]) for c in q["relevant"])
    nv24 = next(q for q in queries if q["ticker"] == "NVDA" and q["period"] == "FY2024")
    assert {c.split("::")[0] for c in nv24["relevant"]} == {"NVDA_10-K_2024-02-21", "NVDA_8-K_2024-02-11_ex-99-1",
                                                            "NVDA_companyfacts"}


def test_query_prefix_follows_model():
    from investigator.retrieve.load import retrieval_cfg
    assert retrieval_cfg({})["query_prefix"].startswith("Represent this sentence")
    assert retrieval_cfg({"retrieval": {"embedding_model": "sentence-transformers/all-MiniLM-L6-v2"}})["query_prefix"] == ""
    assert retrieval_cfg({"retrieval": {"embedding_model": "x", "query_prefix": "query: "}})["query_prefix"] == "query: "


def test_metrics():
    m = per_query(["a", "b", "c"], {"b", "x"}, ks=(1, 3))
    assert m["first_relevant_rank"] == 2 and m["hit@1"] == 0 and m["hit@3"] == 1 and m["mrr@3"] == 0.5
    assert m["ndcg@3"] == pytest.approx((1 / math.log2(3)) / (1 + 1 / math.log2(3)))
    assert m["recall@3"] == 0.5
    mean, lo, hi = bootstrap_ci([0, 1] * 50)
    assert mean == 0.5 and lo < 0.5 < hi
    assert paired_difference([{"m": 0}] * 10, [{"m": 1}] * 10, metric="m")[0] == 1.0


def test_evaluate_end_to_end(corpus, tmp_path):
    r = make_retriever(corpus)
    queries = generate(corpus, n_annual=10, n_quarter=10, n_instant=0, log=lambda *_: None)
    configs = [{"name": "bm25", "method": "bm25", "company": "none", "period": "none", "collapse": False},
               {"name": "hybrid+filters", "method": "hybrid", "company": "hard", "period": "soft"}]
    res = evaluate(r, queries, configs, log=lambda *_: None)
    assert set(res) == {"bm25", "hybrid+filters"}
    assert res["hybrid+filters"]["summary"]["hit@10"][0] == 1.0
    assert res["hybrid+filters"]["summary"]["mrr@10"][0] >= res["bm25"]["summary"]["mrr@10"][0]
    write_per_query(tmp_path / "per_query.csv", queries, res)
    assert (tmp_path / "per_query.csv").read_text(encoding="utf-8-sig").count("\n") == 1 + 2 * len(queries)
