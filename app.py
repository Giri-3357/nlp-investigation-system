"""Intelligent Multi-Document Investigation System: one tab per requirement of the assignment.

  streamlit run app.py --server.fileWatcherType none

  Ask                        D multi-step retrieval, E evidence kept apart with sources, F self-check
  A  Document processing     formats, classification, duplicates, entities and relations, metadata, incremental addition
  B  Retrieval               router decision; BM25 (from scratch), dense and hybrid on the same query
  C  Transformer tasks       the transformer components; the fine-tuned one against its baselines
  E  Contradictions          detected disagreements and how each difference was explained
  F  Self-check evaluation   the verifier tested on true and deliberately wrong claims
  G  Optimisation            measured trade-offs behind the final configuration
  Evaluation                 test questions, answer and retrieval metrics, baselines, ablations, runtime,
                             failures, hand check of the reference answers
Everything is read from your database (data/processed) and results (reports/results).
"""
import csv
import json
import re
import sqlite3
import sys
import threading
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

# Streamlit answers each click in a new thread, but the engine and its SQLite connection are created once.
# Allow the connection in any thread; a lock makes sure only one question runs at a time.
if not getattr(sqlite3, "_investigator_patched", False):
    _connect = sqlite3.connect

    def _connect_any_thread(*args, **kwargs):
        kwargs.setdefault("check_same_thread", False)
        return _connect(*args, **kwargs)

    sqlite3.connect = _connect_any_thread
    sqlite3._investigator_patched = True

from investigator.answer.engine import AnswerEngine  # noqa: E402
from investigator.answer.sections import TITLES, sections  # noqa: E402
from investigator.config import load_config  # noqa: E402
from investigator.ingest.store import Store  # noqa: E402
from investigator.models import model_cfg  # noqa: E402
from investigator.models.load import load_models  # noqa: E402
from investigator.retrieve.load import open_retriever, retrieval_cfg  # noqa: E402
from investigator.retrieve.router import route  # noqa: E402

RESULTS = ROOT / "reports" / "results"
GOLD_FILE = ROOT / "eval" / "gold_queries.csv"
CHECK_FILE = ROOT / "eval" / "reference_check.csv"
FULL = "FULL (extractive)"
TYPE_NAMES = {"factual": "Reported figure", "comparative": "Comparison", "trend": "Trend", "relational": "Relation",
              "multihop": "Multi-hop", "explanatory": "Open question", "contradiction": "Contradiction",
              "unanswerable": "Not answerable"}
STRATEGY = {"factual": "XBRL look-up of the figure, plus hybrid search for the text",
            "comparative": "one sub-search per company or period, then the results are combined",
            "trend": "one sub-search per year, then the change is computed",
            "relational": "knowledge-graph look-up, plus hybrid search for the evidence",
            "contradiction": "the table of detected contradictions, plus hybrid search",
            "explanatory": "hybrid search (BM25 + dense, fused) with section hints"}
SEARCH_NAMES = {"bm25": "BM25 (lexical, written from scratch)", "dense": "Dense (semantic embeddings)",
                "hybrid": "Hybrid (reciprocal rank fusion of both)"}


# ----------------------------------------------------------------------------- loading
@st.cache_resource(show_spinner="Loading the database, indexes and models (up to a minute the first time) ...")
def get_engine():
    cfg = load_config(None)
    store = Store(cfg["paths"]["database"])
    retriever, notes = open_retriever(cfg, store, log=lambda *_: None)
    m = load_models(cfg, reranker=False, qa=True, nli=True, generator=False, log=lambda *_: None)
    engine = AnswerEngine(store, retriever, m["reranker"], m["qa"], m["nli"], m["generator"],
                          {"generate": False, "rerank": False})
    return {"cfg": cfg, "engine": engine, "retriever": retriever, "store": store, "notes": notes,
            "lock": threading.Lock()}


def sql(res, query, params=()):
    with res["lock"]:
        return pd.DataFrame(res["store"].query(query, params))


def load_json(name):
    p = RESULTS / name
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def load_csv(path):
    return pd.read_csv(path, encoding="utf-8-sig") if Path(path).exists() else None


def load_gold():
    if not GOLD_FILE.exists():
        return []
    with open(GOLD_FILE, newline="", encoding="utf-8-sig") as f:
        return [(r["qid"].strip(), r["type"].strip(), r["question"].strip()) for r in csv.DictReader(f)]


# ----------------------------------------------------------------------------- helpers
def plain(text):
    """Filing text as plain words: '$' would start a formula, '*' and '_' would change the style."""
    return re.sub(r"([$*_`#<>\[\]|~])", r"\\\1", str(text))


def value(v):
    """[value, low, high] -> value."""
    return v[0] if isinstance(v, (list, tuple)) else v


def interval(v):
    return f"{v[1]:.2f} to {v[2]:.2f}" if isinstance(v, (list, tuple)) and len(v) == 3 else ""


def table(d, first):
    """{name: {measure: value}} -> one row per name, one column per measure (nested values left out)."""
    rows = []
    for name, m in (d or {}).items():
        row = {first: name}
        if isinstance(m, dict):
            row.update({k: value(v) for k, v in m.items() if not isinstance(v, dict)})
        else:
            row["value"] = m
        rows.append(row)
    return pd.DataFrame(rows)


def show(df, **kw):
    if df is None or df.empty:
        st.write("none")
    else:
        st.dataframe(df, hide_index=True, **kw)


def missing(script):
    st.info(f"No results yet: run `python scripts/{script}`.")


def role(config):
    if config == FULL:
        return "full system"
    if config.startswith("B1") or config.startswith("B2"):
        return "baseline"
    if config.startswith("FULL -"):
        return "ablation (part removed)"
    return "variant"


# ----------------------------------------------------------------------------- Ask (D, E, F)
def tab_ask(res):
    st.caption("Requirements D (multi-step retrieval), E (evidence kept apart, with sources) and F (self-check).")
    gold = load_gold()
    source = st.radio("Question", ["From the evaluation set", "My own question"], horizontal=True, key="ask_source")
    if source == "My own question" or not gold:
        question = st.text_input("Your question", key="ask_own")
    else:
        labels = [f"{qid} ({TYPE_NAMES.get(t, t)}): {q}" for qid, t, q in gold]
        question = gold[labels.index(st.selectbox("Evaluation question", labels, key="ask_pick"))][2]
    if st.button("Ask", type="primary", key="ask_btn", disabled=not (question or "").strip()):
        with st.spinner("Answering ..."), res["lock"]:
            try:
                st.session_state["answer"] = (question, res["engine"].ask(question.strip()), None)
            except Exception as e:  # keep the app running if one question fails
                st.session_state["answer"] = (question, None, f"{type(e).__name__}: {e}")
    if "answer" not in st.session_state:
        return

    question, a, err = st.session_state["answer"]
    st.subheader(plain(question))
    if err:
        st.error(plain(err))
        return
    st.markdown(plain(a.text))
    c = st.columns(4)
    c[0].metric("Self-check verdict", a.verdict)
    c[1].metric("Sentences supported", f"{a.support_rate:.0%}")
    c[2].metric("Confidence", f"{a.confidence:.2f}")
    c[3].metric("Time", f"{a.seconds:.2f} s")

    st.markdown("#### The answer by kind of evidence (E)")
    for key, items in sections(a).items():
        st.markdown(f"**{TITLES[key]}**")
        if not items:
            st.markdown("- none")
        for it in items:
            refs = " ".join(f"\\[{n}\\]" for n in it["sources"])
            st.markdown(f"- {plain(it['text'])} {refs}")

    st.markdown("#### Sources (E)")
    cites = list(a.citations())
    if not cites:
        st.write("none")
    for n, p in cites:
        with st.expander(plain(f"[{n}] {p.header}")):
            st.markdown(plain(re.sub(r"\s+", " ", p.body)))

    st.markdown("#### Route and retrieval steps (B, D)")
    for s in a.steps:
        st.markdown(f"- {plain(s)}")

    st.markdown("#### Self-check of each claim (F)")
    show(pd.DataFrame([{"claim": c.text, "kind": c.kind, "supported": bool(c.supported), "checks": str(c.checks)}
                       for c in a.claims]))


# ----------------------------------------------------------------------------- A
def graph_edges(res):
    g = res["engine"].graph
    cik_ticker = {f"cik:{c}": t for t, c in g.ticker_cik.items()}
    rows = []
    for (s, p, o), e in g.edges.items():
        ev = sorted(e["evidence"], reverse=True)
        rows.append({"subject": cik_ticker.get(s, e["subject"]), "relation": p, "object": cik_ticker.get(o, e["object"]),
                     "filings": len(e["docs"]), "latest": e["latest"], "evidence": ev[0][2] if ev else ""})
    return pd.DataFrame(rows)


def tab_documents(res):
    st.caption("Requirement A: formats, classification, duplicates, entities and relations, metadata, "
               "incremental addition.")

    st.markdown("#### Document formats and source types")
    show(sql(res, "SELECT format, COALESCE(source_type, '') AS source_type, COUNT(*) AS documents, "
                  "SUM(n_chunks) AS chunks FROM documents GROUP BY 1, 2 ORDER BY 3 DESC"))

    st.markdown("#### Automatic document classification")
    show(sql(res, "SELECT COALESCE(doc_class, '(not classified)') AS predicted_class, COUNT(*) AS documents, "
                  "ROUND(AVG(class_conf), 2) AS mean_confidence FROM documents GROUP BY 1 ORDER BY 2 DESC"))
    r = next((x for x in (load_json("doc_classifier_merged.json"), load_json("doc_classifier.json"),
                          load_json("doc_classifier_fine.json")) if x), None)
    if r:
        show(pd.DataFrame([{"method": k.split("/")[0], "text": k.split("/")[1], "macro-F1": round(v["macro_f1"], 3),
                            "accuracy": round(v["accuracy"], 3)} for k, v in r["runs"].items()]))
        s = r["setup"]
        st.caption(f"Cross-validation with companies kept apart: {s['n_documents']} documents, "
                   f"{s['n_companies']} companies.")
    else:
        missing("05_classify_documents.py")

    st.markdown("#### Duplicate and near-duplicate detection")
    d = load_json("dedup_eval.json")
    if d:
        show(pd.DataFrame([{"level": lv, "items": d[lv]["items"], "duplicate groups": d[lv]["groups"],
                            "items in groups": d[lv]["items_in_groups"],
                            "share": round(d[lv]["share_in_groups"], 3), "exact copies": d[lv]["exact_duplicates"]}
                           for lv in ("doc", "chunk") if lv in d]))
        st.caption(f"MinHash similarity threshold: {d['threshold_doc']} for documents, {d['threshold_chunk']} "
                   "for chunks.")
        show(sql(res, "SELECT d.level, d.group_id, d.item_id, d.canonical_id, ROUND(d.similarity, 3) AS similarity, "
                      "d.exact, c.header FROM duplicates d LEFT JOIN chunks c ON c.chunk_id = d.item_id "
                      "ORDER BY d.level, d.group_id LIMIT 300"))
    else:
        missing("06_find_duplicates.py")

    st.markdown("#### Named entities")
    show(sql(res, "SELECT label, COUNT(*) AS mentions, COUNT(DISTINCT norm) AS distinct_entities "
                  "FROM mentions GROUP BY 1 ORDER BY 2 DESC"))

    st.markdown("#### Relations (knowledge graph)")
    edges = graph_edges(res)
    if edges.empty:
        missing("07_extract_entities.py")
    else:
        kinds = st.multiselect("Relation type", sorted(edges.relation.unique()), key="a_rel")
        v = edges[edges.relation.isin(kinds)] if kinds else edges
        show(v.sort_values("filings", ascending=False))

    st.markdown("#### Metadata")
    docs = sql(res, "SELECT filing_date, ticker, company, form, exhibit_type, fiscal_year, fiscal_period, format, "
                    "doc_class, n_chunks, sha256, url FROM documents ORDER BY filing_date DESC")
    if not docs.empty:
        f1, f2 = st.columns(2)
        tick = f1.multiselect("Company", sorted(docs.ticker.dropna().unique()), key="a_company")
        form = f2.multiselect("Form", sorted(docs.form.dropna().unique()), key="a_form")
        if tick:
            docs = docs[docs.ticker.isin(tick)]
        if form:
            docs = docs[docs.form.isin(form)]
        show(docs, column_config={"url": st.column_config.LinkColumn("SEC link", display_text="open")})

    st.markdown("#### Incremental addition")
    show(sql(res, "SELECT substr(ingested_at, 1, 10) AS ingested_on, pipeline_version, COUNT(*) AS documents "
                  "FROM documents GROUP BY 1, 2 ORDER BY 1"))
    st.caption("`python scripts/03_ingest.py` processes only new or changed files; `python scripts/09_build_indexes.py` "
               "then embeds only chunks that have no vector yet. Nothing else is rebuilt.")


# ----------------------------------------------------------------------------- B
def tab_retrieval(res):
    st.caption("Requirement B: the router picks the approach from the question; BM25 (written from scratch), "
               "dense and hybrid search are run on the same query.")
    query = st.text_input("Query", "What was AMD's net income in fiscal 2023?", key="b_query")
    k = st.slider("Results per approach", 3, 10, 5, key="b_k")
    if not query.strip():
        return

    plan = route(query, res["engine"].lexicon)
    st.markdown("#### Router decision")
    show(pd.DataFrame([{"question type": plan.type, "companies": ", ".join(plan.companies) or "-",
                        "periods": ", ".join(map(str, plan.periods)) or "-", "metric": plan.metric or "-",
                        "relation": plan.relation or "-", "reason": "; ".join(plan.reasons) or "default"}]))
    st.caption(f"Approach used for this type: {STRATEGY.get(plan.type, 'hybrid search')}.")

    st.markdown("#### The three search approaches on this query")
    for col, method in zip(st.columns(3), ("bm25", "dense", "hybrid")):
        with col:
            st.markdown(f"**{SEARCH_NAMES[method]}**")
            try:
                with res["lock"]:
                    out = res["retriever"].search(query, k=k, method=method)
            except Exception as e:
                st.error(plain(f"{type(e).__name__}: {e}"))
                continue
            st.caption(f"{out.ms:.1f} ms")
            for r in out.results:
                st.markdown(f"{r.rank}. {plain(r.header)}")
                st.caption(plain(re.sub(r"\s+", " ", r.body or "")[:200]))


# ----------------------------------------------------------------------------- C
def tab_transformers(res):
    st.caption("Requirement C: transformer tasks; one component fine-tuned and compared with baselines.")
    names = model_cfg(res["cfg"])
    st.markdown("#### Transformer components")
    show(pd.DataFrame([
        {"task": "Semantic similarity (dense retrieval)",
         "model": retrieval_cfg(res["cfg"])["embedding_model"], "shown in": "B, G"},
        {"task": "Natural language inference (self-check, contradiction detection)", "model": names["nli"],
         "shown in": "E, F"},
        {"task": "Extractive question answering", "model": names["qa"], "shown in": "Ask, Evaluation"},
        {"task": "Passage re-ranking", "model": names["reranker"], "shown in": "G"},
        {"task": "Section classification (fine-tuned)", "model": names["classifier_base"], "shown in": "below"},
        {"task": "Answer generation (optional)", "model": names["generator"], "shown in": "Evaluation, G"}]))

    st.markdown("#### Fine-tuned component: which section a passage comes from")
    s = load_json("section_classifier.json")
    if not s:
        missing("12_train_section_classifier.py")
        return
    show(pd.DataFrame([{"model": name, "macro-F1": round(v["macro_f1"], 3), "95% interval": interval(
        [v["macro_f1"], *v["macro_f1_ci95"]]) if "macro_f1_ci95" in v else "", "accuracy": round(v["accuracy"], 3),
        "trainable parameters": v.get("trainable_params"), "training seconds": v.get("seconds")}
        for name, v in s["results"].items()]))
    st.caption(f"{s['train_size']} training and {s['test_size']} test passages. The test companies "
               f"({', '.join(s['test_companies'])}) are not used in training.")
    st.markdown("F1 per section")
    show(pd.DataFrame({name: v["per_class_f1"] for name, v in s["results"].items()}).round(3)
         .reset_index().rename(columns={"index": "section"}))


# ----------------------------------------------------------------------------- E
def tab_contradictions(res):
    st.caption("Requirement E: conflicting statements, and differences explained by period, company, scope, "
               "unit or basis.")
    s = load_json("contradictions.json")
    if s:
        tv = s.get("text_vs_xbrl", {})
        show(pd.DataFrame([
            {"check": "XBRL figures revised in a later filing", "count": s.get("xbrl_restatements", 0)},
            {"check": "of which explained by a stock split", "count": s.get("stock_splits", 0)},
            {"check": "Text figures compared with XBRL", "count": tv.get("compared", 0)},
            {"check": "agree", "count": tv.get("consistent", 0)},
            {"check": "differ: different basis (e.g. non-GAAP)", "count": tv.get("basis_difference", 0)},
            {"check": "differ: different unit", "count": tv.get("unit_difference", 0)},
            {"check": "differ: different company", "count": tv.get("entity_difference", 0)},
            {"check": "differ: different period", "count": tv.get("period_difference", 0)},
            {"check": "differ: part of the company (scope)", "count": tv.get("scope_difference", 0)},
            {"check": "differ: unexplained", "count": tv.get("mismatch", 0)},
            {"check": "Statements that changed between filings (NLI)", "count": s.get("textual", {}).get("found", 0)}]))
    else:
        missing("13_find_contradictions.py")

    df = sql(res, "SELECT kind, label, ticker, metric, period_a, period_b, value_a, value_b, rel_diff, source_a, "
                  "source_b, sentence_a, sentence_b, explanation FROM contradictions")
    if df.empty:
        return
    df[["kind", "label"]] = df[["kind", "label"]].fillna("")
    f1, f2, f3 = st.columns(3)
    kinds = f1.multiselect("Detector", sorted(df.kind.unique()), key="e_kind")
    labels = f2.multiselect("Explanation", sorted(df.label.unique()), key="e_label")
    tickers = f3.multiselect("Company", sorted(df.ticker.dropna().unique()), key="e_company")
    if kinds:
        df = df[df.kind.isin(kinds)]
    if labels:
        df = df[df.label.isin(labels)]
    if tickers:
        df = df[df.ticker.isin(tickers)]
    df = df.reset_index(drop=True)
    st.dataframe(df[["kind", "label", "ticker", "metric", "period_a", "period_b", "value_a", "value_b", "rel_diff"]],
                 column_config={"rel_diff": st.column_config.NumberColumn("difference", format="%.3f")})
    if len(df):
        row = df.iloc[int(st.number_input("Show row", 0, len(df) - 1, 0, key="e_row"))]
        a, b = st.columns(2)
        for col, side in ((a, "a"), (b, "b")):
            col.markdown(f"**Statement {side.upper()}**: {plain(row[f'source_{side}'] or '')}, "
                         f"{plain(row[f'period_{side}'] or '')}")
            if pd.notna(row[f"value_{side}"]):
                col.markdown(f"Value: {row[f'value_{side}']:,.2f}")
            col.caption(plain(row[f"sentence_{side}"] or ""))
        if row.explanation:
            st.markdown(f"Explanation: {plain(row.explanation)}")


# ----------------------------------------------------------------------------- F
def tab_selfcheck():
    st.caption("Requirement F: the verifier, evaluated on its own with claims whose truth is known.")
    s = load_json("selfcheck_eval.json")
    if not s:
        missing("19_eval_selfcheck.py")
        return
    st.markdown(f"{s['claims']} claims built from the filings: {s['true_claims']} true, "
                f"{s['claims'] - s['true_claims']} with one deliberate error.")
    # the system checks with the source header in front of the passage, so that row is the one in use
    v = {}
    for name, m in s["verifiers"].items():
        base = name.replace(" (in use)", "")
        v[base + (" (in use)" if "(in use)" in name and base.endswith("+ source header") else "")] = m
    show(pd.DataFrame([{"verifier": name, "true claims accepted": round(value(m["true_claims_accepted"]), 3),
                        "wrong claims caught (recall)": round(value(m["recall"]), 3),
                        "precision": round(value(m["precision"]), 3), "F1": round(value(m["f1"]), 3),
                        "ms per claim": round(m["ms_per_claim"], 1), "parameters": m.get("parameters")}
                       for name, m in v.items()]))
    st.markdown("Share rejected, by kind of error")
    show(pd.DataFrame({name: m["rejected_by_type"] for name, m in v.items()}).round(3)
         .reset_index().rename(columns={"index": "error"}))


# ----------------------------------------------------------------------------- G
def tab_optimisation():
    st.caption("Requirement G: the measured trade-offs behind the final configuration.")
    x = load_json("experiments.json")
    o = load_json("optimisation.json")
    if not x and not o:
        st.info("No results yet: run `python scripts/16_optimise.py` and `python scripts/18_experiments.py`.")
        return
    x, o = x or {}, o or {}
    parts = [("Chunk size", x.get("chunk_size"), "chunk size"),
             ("Embedding model", (x.get("embedding_model") or {}).get("models"), "model"),
             ("Model size: re-ranker", x.get("model_size"), "re-ranker"),
             ("Context length: extractive QA", (x.get("context_length") or {}).get("qa"), "context"),
             ("Context length and generation latency: generator", (x.get("context_length") or {}).get("generator"),
              "context"),
             ("Exact versus compressed vector index", o.get("vectors"), "vector storage"),
             ("Retrieval depth: re-ranking pool", o.get("rerank_pool"), "setting"),
             ("Time per stage (ms)", o.get("latency_ms"), "stage"),
             ("Memory (MB)", o.get("memory_mb"), "part"),
             ("Storage (MB)", o.get("sizes_mb"), "file"),
             ("Adaptive compute", o.get("adaptive_compute"), "path")]
    for title, d, first in parts:
        if d:
            st.markdown(f"#### {title}")
            show(table(d, first).round(4))
    if o.get("quantised_reranker"):
        st.markdown("#### int8 quantisation of the re-ranker")
        show(pd.DataFrame([o["quantised_reranker"]]).round(4))


# ----------------------------------------------------------------------------- Evaluation
def tab_evaluation():
    st.caption("Evaluation requirements: test questions, answer and retrieval metrics, baselines, ablations, "
               "runtime, failure analysis and the hand check of the reference answers.")
    gold = load_gold()
    if gold:
        st.markdown(f"#### Test questions: {len(gold)}")
        counts = pd.Series([t for _, t, _ in gold]).value_counts()
        show(pd.DataFrame({"type": [TYPE_NAMES.get(t, t) for t in counts.index], "questions": counts.values}))

    e = load_json("system_eval.json")
    if not e:
        missing("15_eval_system.py")
        return
    st.markdown("#### Answer quality, baselines and ablations")
    rows = []
    for name, v in e["configs"].items():
        s = v["summary"]
        rows.append({"configuration": name, "role": role(name), "accuracy": round(value(s["accuracy"]), 3),
                     "95% interval": interval(s["accuracy"]),
                     "faithfulness": None if s.get("faithfulness") is None else round(s["faithfulness"], 3),
                     "evidence recall": None if s.get("evidence_recall") is None else round(s["evidence_recall"], 3),
                     "router accuracy": None if s.get("router_accuracy") is None else round(s["router_accuracy"], 3),
                     "median s": None if s.get("median_seconds") is None else round(s["median_seconds"], 2),
                     "95th percentile s": None if s.get("p95_seconds") is None else round(s["p95_seconds"], 2)})
    show(pd.DataFrame(rows))
    if e.get("paired_vs_full"):
        st.markdown("Full system minus each other configuration, on the same questions (95% interval)")
        show(pd.DataFrame([{"comparison": k, "difference": round(v[0], 3), "95% interval": interval(v)}
                           for k, v in e["paired_vs_full"].items()]))
    st.markdown("Accuracy by question type")
    show(pd.DataFrame([{"configuration": name, **{TYPE_NAMES.get(t, t): (None if a is None else round(a, 3))
                                                 for t, a in v["summary"].get("by_type", {}).items()}}
                       for name, v in e["configs"].items()]))

    r = load_json("retrieval_eval.json")
    if r:
        st.markdown(f"#### Retrieval metrics ({r.get('n_queries', '')} questions)")
        show(pd.DataFrame([{"configuration": name, **{k: round(value(m), 3) for k, m in v["summary"].items()},
                            "median ms": round(v.get("latency", {}).get("median_ms") or 0, 2)}
                           for name, v in r["configs"].items()]))

    pq = load_csv(RESULTS / "system_per_query.csv")
    if pq is not None:
        st.markdown("#### Failure analysis: questions the full system got wrong")
        wrong = pq[(pq.config == FULL) & (pq.correct.astype(int) == 0)]
        show(wrong[[c for c in ("qid", "type", "question", "routed_as", "reason", "answer") if c in wrong.columns]])

    st.markdown("#### Hand check of reference answers against the filings")
    chk = load_csv(CHECK_FILE)
    if chk is None:
        st.info("Put reference_check.csv in the eval folder.")
    else:
        show(chk.verified.value_counts().rename_axis("verdict").reset_index(name="answers"))
        show(chk, column_config={"source": st.column_config.TextColumn(width="medium")})


# ----------------------------------------------------------------------------- page
def main():
    st.set_page_config(page_title="Investigation system", layout="wide")
    st.title("Intelligent Multi-Document Investigation System")
    st.caption("Financial intelligence over SEC filings of 15 semiconductor and hardware companies, "
               "January 2021 to June 2025.")
    res = get_engine()
    for n in res["notes"]:
        st.info(plain(n))
    tabs = st.tabs(["Ask", "A Document processing", "B Retrieval", "C Transformer tasks", "E Contradictions",
                    "F Self-check evaluation", "G Optimisation", "Evaluation"])
    with tabs[0]:
        tab_ask(res)
    with tabs[1]:
        tab_documents(res)
    with tabs[2]:
        tab_retrieval(res)
    with tabs[3]:
        tab_transformers(res)
    with tabs[4]:
        tab_contradictions(res)
    with tabs[5]:
        tab_selfcheck()
    with tabs[6]:
        tab_optimisation()
    with tabs[7]:
        tab_evaluation()


main()
