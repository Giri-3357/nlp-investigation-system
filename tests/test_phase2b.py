"""Phase 2b: entities, linking and relations (Step 2.5).

The first group runs without spaCy (normalisers, linking, relation patterns on hand-made
mentions). The last group needs spaCy and en_core_web_sm and is skipped if they are missing.
"""
import csv
import json

import pytest

from investigator.ingest.chunker import Chunker
from investigator.ingest.schema import Document, Section
from investigator.ingest.store import Store
from investigator.process.entities import (LAW_WORDS, NOT_AN_ORG, AliasTable, build_alias_table, normalize_company,
                                           normalize_period, parse_money, parse_percent)
from investigator.process.labels import score_csv, wilson
from investigator.process.relations import extract_relations, header_period, sentence_spans, value_kind


# ------------------------------------------------------------------ normalisers
@pytest.mark.parametrize("name, expected", [
    ("QUALCOMM INC/DE", "qualcomm"),
    ("Taiwan Semiconductor Manufacturing Co Ltd", "taiwan semiconductor manufacturing"),
    ("Taiwan Semiconductor Manufacturing Company", "taiwan semiconductor manufacturing"),
    ("NVIDIA's", "nvidia"),
    ("Dell Technologies Inc.", "dell technologies"),
    ("The Goldman Sachs Group, Inc.", "goldman sachs"),
    ("AT&T Inc.", "at and t"),
])
def test_normalize_company(name, expected):
    assert normalize_company(name) == expected


@pytest.mark.parametrize("text, expected", [
    ("the fourth quarter of fiscal 2024", "FY2024-Q4"),
    ("second-quarter of fiscal year 2023", "FY2023-Q2"),
    ("Q3 FY25", "FY2025-Q3"),
    ("fiscal year 2023", "FY2023"),
    ("fiscal years 2024 and 2023", "FY2024"),
    ("FY2024", "FY2024"),
    ("three months ended July 30, 2023", "3M-ending-2023-07-30"),
    ("the year ended December 31, 2023", "12M-ending-2023-12-31"),
    ("As of January 28, 2024", "asof-2024-01-28"),
    ("second quarter of 2024", "CY2024-Q2"),
    ("2022", "CY2022"),
    ("a year ago", None),
    ("annually", None),
    ("1934", None),                       # "Securities Exchange Act of 1934" is not a period
    ("fiscal 1985", None),
])
def test_normalize_period(text, expected):
    assert normalize_period(text) == expected


@pytest.mark.parametrize("text, drop", [
    ("Consolidated Financial Statements", True), ("the Condensed Consolidated Financial Statements", True),
    ("Board of Directors", True), ("the Revolving Credit Facility", True), ("Registrant", True), ("ESPP", True),
    ("Microsoft Corporation", False), ("Applied Materials", False), ("Lam Research", False),
])
def test_not_an_org(text, drop):
    assert bool(NOT_AN_ORG.search(text)) is drop


def test_law_words():
    assert LAW_WORDS.search("THE SECURITIES EXCHANGE ACT") and LAW_WORDS.search("the Inflation Reduction Act of 2022")
    assert not LAW_WORDS.search("Activision") and not LAW_WORDS.search("Actions Semiconductor")


def test_parse_numbers():
    assert parse_money("$22.1 billion") == 22.1e9
    assert parse_money("$(1,234) million") == -1.234e9
    assert parse_money("$0.67") == 0.67
    assert parse_money("no number") is None
    assert parse_percent("265%") == pytest.approx(2.65)
    assert parse_percent("76.0 percent") == pytest.approx(0.76)


def test_value_kind():
    assert value_kind("Revenue for fiscal 2024 was ") == "level"
    assert value_kind("Gross margin increased to ") == "level"
    assert value_kind("Revenue was $22.1 billion, up ") == "change"
    assert value_kind("Revenue increased ") == "change"
    assert value_kind("an increase of ") == "change"
    assert value_kind("Revenue grew by ") == "change"


# ------------------------------------------------------------------ linking
def test_alias_table_ambiguity_and_force():
    t = AliasTable()
    t.add("Apple Inc.", 320193)
    t.add("APPLE INC", 999)                 # same name, different company: ambiguous, not linked
    assert t.link("Apple") is None
    t.add("Apple", 320193, force=True)      # a curated alias wins
    assert t.link("Apple Inc") == 320193
    t.add("Lam Research Corp", 707549, name="LAM RESEARCH CORP")
    assert t.link("Lam Research Corporation") == 707549
    assert t.link("Unknown Widgets Ltd") is None


def test_build_alias_table(tmp_path):
    store = Store(tmp_path / "c.db")
    meta = {"doc_id": "QCOM_10-K_x", "sha256": "1", "ticker": "QCOM", "cik": 804328, "company": "QUALCOMM INC/DE"}
    store.replace_document(Document("QCOM_10-K_x", "html", meta, []), [])
    sec = tmp_path / "company_tickers.json"
    sec.write_text(json.dumps({"0": {"cik_str": 1046179, "ticker": "TSM", "title": "TAIWAN SEMICONDUCTOR MANUFACTURING CO LTD"},
                               "1": {"cik_str": 789019, "ticker": "MSFT", "title": "MICROSOFT CORP"}}))
    t = build_alias_table(store, sec, extra_aliases={"MSFT": ["Redmond software giant"]})
    assert t.link("Qualcomm") == 804328               # default alias of a corpus company
    assert t.link("TSMC") == 1046179                  # default alias resolved via the SEC ticker file
    assert t.link("Microsoft Corporation") == 789019  # SEC title after suffix removal
    assert t.link("Redmond software giant") == 789019 # alias from the config
    assert t.ticker_to_cik["QCOM"] == 804328
    t_offline = build_alias_table(store, tmp_path / "missing.json")
    assert t_offline.link("TSMC") is None and t_offline.link("Qualcomm") == 804328
    # delisted companies: canonical name without CIK, or a CIK given in the config
    assert t_offline.canonical("Maxim") == t_offline.canonical("Maxim Integrated Products, Inc.") == "Maxim Integrated Products"
    t_cik = build_alias_table(store, tmp_path / "missing.json", extra_aliases={1124610: ["VMware"]})
    assert t_cik.link("VMware, Inc.") == 1124610 and t_cik.canonical("VMware") is None
    store.close()


# ------------------------------------------------------------------ relations on hand-made mentions
def _mentions(text, spans):
    """spans: [(surface, label, norm, cik)] located in text in order."""
    out, pos = [], 0
    for surface, label, norm, cik in spans:
        i = text.index(surface, pos)
        out.append({"start": i, "end": i + len(surface), "label": label, "text": surface,
                    "norm": None if norm is None else str(norm), "cik": cik})
        pos = i + len(surface)
    return out


NV = ("NVIDIA CORP", 1045810)


def test_sentence_spans_exact_offsets():
    text = "Our customer Dell Inc. bought GPUs.\nRevenue was $5 billion.  We compete with AMD."
    spans = sentence_spans(text)
    assert [t for _, _, t in spans] == ["Our customer Dell Inc. bought GPUs.", "Revenue was $5 billion.",
                                        "We compete with AMD."]
    assert all(text[s:e] == t for s, e, t in spans)


def test_reports_relation():
    text = "Revenue for the fourth quarter of fiscal 2024 was $22.1 billion, up 265% from a year ago. GAAP gross margin was 76.0%."
    ms = _mentions(text, [("Revenue", "METRIC", "revenue", None), ("the fourth quarter of fiscal 2024", "PERIOD", "FY2024-Q4", None),
                          ("$22.1 billion", "MONEY", 22.1e9, None), ("265%", "PERCENT", 2.65, None),
                          ("gross margin", "METRIC", "gross_margin", None), ("76.0%", "PERCENT", 0.76, None)])
    rels = extract_relations(text, ms, *NV, header="[NVIDIA CORP | 8-K | FY2024 | EX-99.1]")
    rev, gm = [r for r in rels if r["predicate"] == "REPORTS"]
    assert (rev["object"], rev["value"], rev["unit"], rev["value_kind"], rev["period"]) == \
        ("revenue", 22.1e9, "USD", "level", "FY2024-Q4")
    assert rev["context_period"] == "FY2024"
    assert (gm["object"], gm["value"], gm["unit"], gm["basis"], gm["period"]) == ("gross_margin", 0.76, "ratio", "GAAP", None)


def test_company_relations_and_filters():
    text = ("Sales to Dell Technologies accounted for 14% of our total revenue. "
            "We compete with AMD and Intel, and the SEC may review our filings. "
            "Taiwan Semiconductor Manufacturing Company manufactures our wafers. "
            "We completed the acquisition of Mellanox Technologies. "
            "The Department of Commerce and NVIDIA announced a partnership.")
    ms = _mentions(text, [("Dell Technologies", "ORG", "Dell Technologies Inc.", 1571996), ("14%", "PERCENT", 0.14, None),
                          ("revenue", "METRIC", "revenue", None), ("AMD", "ORG", "ADVANCED MICRO DEVICES INC", 2488),
                          ("Intel", "ORG", "INTEL CORP", 50863), ("SEC", "ORG", "sec", None),
                          ("Taiwan Semiconductor Manufacturing Company", "ORG", "TSMC", 1046179),
                          ("Mellanox Technologies", "ORG", "mellanox technologies", None),
                          ("The Department of Commerce", "ORG", "department of commerce", None),
                          ("NVIDIA", "ORG", "NVIDIA CORP", 1045810)])
    rels = extract_relations(text, ms, *NV)
    got = {(r["predicate"], r["subject"], r["object"]) for r in rels if r["predicate"] != "REPORTS"}
    assert got == {("CUSTOMER_OF", "Dell Technologies Inc.", "NVIDIA CORP"),
                   ("COMPETES_WITH", "NVIDIA CORP", "ADVANCED MICRO DEVICES INC"),
                   ("COMPETES_WITH", "NVIDIA CORP", "INTEL CORP"),
                   ("SUPPLIER_OF", "TSMC", "NVIDIA CORP"),
                   ("ACQUIRED", "NVIDIA CORP", "mellanox technologies")}
    # the SEC, a government department and the filer itself never become counterparties
    dell = next(r for r in rels if r["predicate"] == "CUSTOMER_OF")
    assert (dell["value"], dell["unit"], dell["object_cik"]) == (0.14, "share_of_revenue", 1045810)


def test_anonymous_customers_are_per_filer():
    text = "Sales to Customer A accounted for 13% of total revenue."
    ms = _mentions(text, [("Customer A", "ORG", "customer a", None), ("13%", "PERCENT", 0.13, None)])
    (r,) = extract_relations(text, ms, *NV)
    assert r["subject"] == "Customer A (NVIDIA CORP)" and r["value"] == 0.13


def test_private_company_canonical_names(tmp_path):
    store = Store(tmp_path / "c.db")
    t = build_alias_table(store)
    assert t.canonical("Samsung") == t.canonical("Samsung Electronics Co., Ltd.") == "Samsung Electronics"
    assert t.canonical("Foxconn") == "Hon Hai Precision Industry"
    assert t.canonical("Unknown Widgets") is None
    store.close()


AMD = ("ADVANCED MICRO DEVICES INC", 2488)
DELL = ("Dell Technologies Inc.", 1571996)


def _acq(text, filer, spans):
    rels = extract_relations(text, _mentions(text, spans), *filer)
    return {(r["predicate"], r["subject"], r["object"]) for r in rels}


def test_acquisitions():
    # completed, the target far into the noun phrase
    assert _acq("On February 14, 2022, we completed the acquisition of all issued and outstanding common stock of Xilinx, Inc.",
                AMD, [("Xilinx, Inc.", "ORG", "Xilinx", None)]) == {("ACQUIRED", AMD[0], "Xilinx")}
    # a third party's acquisition reported in the filer's 10-K
    assert _acq("On November 22, 2023, Broadcom completed its acquisition of VMware.", DELL,
                [("Broadcom", "ORG", "Broadcom Inc.", 1730168), ("VMware", "ORG", "VMware", None)]) == \
        {("ACQUIRED", "Broadcom Inc.", "VMware")}
    # passive voice
    assert _acq("Maxim Integrated Products was acquired by Analog Devices in August 2021.", DELL,
                [("Maxim Integrated Products", "ORG", "Maxim Integrated Products", None),
                 ("Analog Devices", "ORG", "ANALOG DEVICES INC", 6281)]) == \
        {("ACQUIRED", "ANALOG DEVICES INC", "Maxim Integrated Products")}
    # pending, and the seller after "from" is not a target
    assert _acq("In September 2020, we entered into an agreement to acquire Arm Limited from SoftBank.", NV,
                [("Arm Limited", "ORG", "ARM HOLDINGS PLC /UK", 1973239), ("SoftBank", "ORG", "softbank", None)]) == \
        {("AGREED_TO_ACQUIRE", NV[0], "ARM HOLDINGS PLC /UK")}
    # terminated deals and licences are not acquisitions
    assert _acq("In February 2022, we announced the termination of the agreement under which we would have acquired Arm.",
                NV, [("Arm", "ORG", "ARM HOLDINGS PLC /UK", 1973239)]) == set()
    assert _acq("We acquired software licenses from Microsoft for our data centers.", AMD,
                [("Microsoft", "ORG", "MICROSOFT CORP", 789019)]) == set()


def test_business_units_and_cue_windows():
    text = "CCG relies on third-party foundries for wafers."
    assert extract_relations(text, _mentions(text, [("CCG", "ORG", "ccg", None)]), *NV) == []
    text = "Under IDM 2.0 we use external foundries for some wafers."
    assert extract_relations(text, _mentions(text, [("IDM 2.0", "ORG", "idm 2 0", None)]), *NV) == []
    far = ("We work with partners in many industries, and our products are used by enterprises, governments and "
           "consumers in every region, including customers of Microsoft.")
    ms = _mentions(far, [("Microsoft", "ORG", "MICROSOFT CORP", 789019)])
    assert extract_relations(far, ms, *NV) == []
    near = "We announced a partnership with Microsoft to bring AI to enterprises."
    ms = _mentions(near, [("Microsoft", "ORG", "MICROSOFT CORP", 789019)])
    assert [r["predicate"] for r in extract_relations(near, ms, *NV)] == ["PARTNERS_WITH"]


def test_competitive_alone_is_not_competition():
    text = "Our competitive position depends on TSMC capacity."
    ms = _mentions(text, [("TSMC", "ORG", "TSMC", 1046179)])
    assert extract_relations(text, ms, *NV) == []


def test_executive_nearest_person():
    text = ("Jensen Huang, our President and Chief Executive Officer, and Colette Kress, "
            "our Executive Vice President and Chief Financial Officer, signed the report.")
    ms = _mentions(text, [("Jensen Huang", "PERSON", None, None), ("Colette Kress", "PERSON", None, None)])
    rels = extract_relations(text, ms, *NV)
    roles = {(r["subject"], r["qualifier"]) for r in rels}
    assert roles == {("Jensen Huang", "President; Chief Executive Officer"),
                     ("Colette Kress", "Executive Vice President; Chief Financial Officer")}
    text = "President and CEO Lisa Su said demand was strong."
    ms = _mentions(text, [("Lisa Su", "PERSON", None, None)])
    assert [(r["subject"], r["qualifier"]) for r in extract_relations(text, ms, *NV)] == [("Lisa Su", "President; CEO")]


def test_headcount_and_header_period():
    text = "As of January 28, 2024, we had approximately 29,600 employees in 36 countries."
    ms = _mentions(text, [("January 28, 2024", "PERIOD", "asof-2024-01-28", None), ("employees", "METRIC", "headcount", None)])
    (r,) = extract_relations(text, ms, *NV, header="[NVIDIA CORP | 10-Q | Q1 FY2025 | Part I Item 2]")
    assert (r["object"], r["value"], r["unit"], r["period"], r["context_period"]) == \
        ("headcount", 29600.0, "employees", "asof-2024-01-28", "FY2025-Q1")
    assert header_period("[X | 10-K | FY2023 | Item 7]") == "FY2023"
    assert header_period("[X | 8-K | 2023-05-24 | EX-99.1]") is None


# ------------------------------------------------------------------ scoring labels
def test_wilson_interval():
    p, lo, hi = wilson(48, 50)
    assert p == 0.96 and lo == pytest.approx(0.865, abs=1e-3) and hi == pytest.approx(0.989, abs=1e-3)
    assert wilson(0, 0) == (0.0, 0.0, 0.0)
    assert wilson(10, 10)[2] == 1.0


def test_score_csv(tmp_path):
    path = tmp_path / "s.csv"
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["label", "text", "correct (y/n)"])
        w.writerows([["ORG", "a", "y"], ["ORG", "b", "n"], ["PERSON", "c", "Y"], ["PERSON", "d", ""]])
    scores = score_csv(path, "correct (y/n)", "label")
    assert scores["ORG"][:2] == (1, 2) and scores["PERSON"][:2] == (1, 1) and scores["(all)"][:2] == (2, 3)
    # as Excel saves it with German regional settings: ';' separator, Windows code page
    path.write_bytes("label;text;correct (y/n)\r\nORG;Müller AG;y\r\nORG;b;n\r\n".encode("cp1252"))
    assert score_csv(path, "correct (y/n)", "label")["ORG"][:2] == (1, 2)


# ------------------------------------------------------------------ end to end with spaCy
@pytest.fixture(scope="module")
def nlp():
    pytest.importorskip("spacy")
    from investigator.process.entities import load_nlp
    try:
        return load_nlp()
    except OSError:
        pytest.skip("en_core_web_sm is not installed")


PRESS = ("NVIDIA Corporation today reported revenue for the fourth quarter of fiscal 2024 of $22.1 billion, "
         "up 265% from a year ago. GAAP gross margin was 76.0%. "
         "Sales to Dell Technologies Inc. accounted for 14% of our total revenue in fiscal 2024. "
         "We compete with AMD, Intel and Qualcomm in data center and PC markets. "
         "Taiwan Semiconductor Manufacturing Company manufactures our wafers. "
         "We also buy memory from Samsung and SK hynix. "
         "The Consolidated Financial Statements are filed under the Securities Exchange Act of 1934. "
         "Jensen Huang, our President and Chief Executive Officer, said demand was strong.")


def test_end_to_end(tmp_path, nlp):
    from investigator.process.entities import build_metric_matcher
    from investigator.process.extract import entity_report, export_mention_sample, export_relation_sample, extract_corpus
    from investigator.process.relations import build_graph, graph_summary, save_graph

    store = Store(tmp_path / "c.db")
    chunker = Chunker(target_tokens=60, overlap_tokens=0, min_tokens=5)
    for doc_id, cik, company, ticker, text in [
            ("NVDA_8-K_1", 1045810, "NVIDIA CORP", "NVDA", PRESS),
            ("QCOM_10-K_1", 804328, "QUALCOMM INC/DE", "QCOM", "Our largest customer is Apple Inc. We compete with NVIDIA.")]:
        meta = {"doc_id": doc_id, "sha256": doc_id, "ticker": ticker, "cik": cik, "company": company, "form": "8-K"}
        doc = Document(doc_id, "html", meta, [Section("EX-99.1", text)])
        store.replace_document(doc, chunker.chunk_document(doc, "FY2024"))
    sec = tmp_path / "company_tickers.json"
    sec.write_text(json.dumps({"0": {"cik_str": 1046179, "ticker": "TSM", "title": "TAIWAN SEMICONDUCTOR MANUFACTURING CO LTD"},
                               "1": {"cik_str": 2488, "ticker": "AMD", "title": "ADVANCED MICRO DEVICES INC"},
                               "2": {"cik_str": 50863, "ticker": "INTC", "title": "INTEL CORP"},
                               "3": {"cik_str": 1571996, "ticker": "DELL", "title": "Dell Technologies Inc."},
                               "4": {"cik_str": 320193, "ticker": "AAPL", "title": "Apple Inc."}}))
    aliases = build_alias_table(store, sec)
    matcher = build_metric_matcher(nlp, aliases)

    run = extract_corpus(store, nlp, aliases, matcher, save_every=1, log=lambda *_: None)
    assert run["processed"] >= 2
    # incremental: nothing left to do on a second run
    assert extract_corpus(store, nlp, aliases, matcher, log=lambda *_: None)["processed"] == 0

    linked = {r["cik"] for r in store.query("SELECT cik FROM mentions WHERE label = 'ORG' AND cik IS NOT NULL")}
    assert {1045810, 804328, 50863, 1571996, 1046179} <= linked     # Qualcomm linked although spaCy says PERSON
    rel = {(r["subject_cik"], r["predicate"], r["object_cik"]) for r in store.query("SELECT * FROM relations")}
    assert (1571996, "CUSTOMER_OF", 1045810) in rel
    assert (1045810, "COMPETES_WITH", 804328) in rel
    assert (804328, "COMPETES_WITH", 1045810) in rel
    assert (1046179, "SUPPLIER_OF", 1045810) in rel
    names = {(r["subject"], r["predicate"]) for r in store.query("SELECT * FROM relations")}
    assert ("Samsung Electronics", "SUPPLIER_OF") in names and ("SK hynix", "SUPPLIER_OF") in names
    revenue = store.query("SELECT * FROM relations WHERE predicate = 'REPORTS' AND object = 'revenue'")
    assert revenue and revenue[0]["value"] == 22.1e9 and revenue[0]["period"] == "FY2024-Q4"

    assert not store.query("SELECT * FROM mentions WHERE text LIKE '%Financial Statements%' AND label = 'ORG'")
    assert not store.query("SELECT * FROM mentions WHERE norm = 'CY1934'")
    sources = {r["source"] for r in store.query("SELECT DISTINCT source FROM mentions")}
    assert {"model", "model+link", "gazetteer", "rule"} <= sources
    report = entity_report(store)
    assert report["org_link_rate"] > 0.5 and report["relations_by_predicate"]["COMPETES_WITH"] >= 3
    g = build_graph(store)
    summary = graph_summary(g)
    assert summary["edges"] >= 5 and summary["edges_seen_in_2plus_filings"] == 0
    save_graph(g, tmp_path / "kg.graphml")
    assert (tmp_path / "kg.graphml").stat().st_size > 0
    assert export_mention_sample(store, tmp_path / "ner.csv") > 0
    assert export_relation_sample(store, tmp_path / "rel.csv") > 0

    # a re-ingest that changes a chunk triggers re-processing of that chunk only; deleted chunks are cleaned up
    store.conn.execute("UPDATE chunks SET body = body || ' We also compete with Broadcom.' "
                       "WHERE doc_id = 'QCOM_10-K_1'")
    store.conn.execute("DELETE FROM chunks WHERE doc_id = 'NVDA_8-K_1'")
    store.conn.commit()
    again = extract_corpus(store, nlp, aliases, matcher, log=lambda *_: None)
    assert again["processed"] == 1
    assert store.query("SELECT COUNT(*) AS n FROM mentions WHERE chunk_id LIKE 'NVDA%'")[0]["n"] == 0
    store.close()
