"""Final phase: router, XBRL fact book, graph and multi-step retrieval, answer engine with self-check,
contradictions, transformer components (tiny local models) and fine-tuning."""
import numpy as np
import pytest

from investigator import contradict
from investigator.answer.engine import AnswerEngine
from investigator.answer.selfcheck import Claim, check, number_supported, split_claims
from investigator.models.finetune import macro_f1, section_label, split_by_company
from investigator.retrieve.graph import GraphIndex
from investigator.retrieve.meta import ChunkMeta, CompanyLexicon
from investigator.retrieve.multistep import Passage, gather, sufficient, sub_queries
from investigator.retrieve.router import find_metric, route
from investigator.retrieve.xbrl import FactBook, format_value, period_text
from test_phase3 import corpus, make_retriever  # noqa: F401  (pytest fixture)

NV, AMD_CIK = 1045810, 2488


def add_relations(store):
    rows = store.query("SELECT chunk_id, doc_id FROM chunks WHERE section = 'Part II Item 7' ORDER BY chunk_id")
    nv = next(r["chunk_id"] for r in rows if r["doc_id"].startswith("NVDA_10-K_2024"))
    amd = next(r["chunk_id"] for r in rows if r["doc_id"].startswith("AMD_10-K_2025"))
    amd_old = next(r["chunk_id"] for r in rows if r["doc_id"].startswith("AMD_10-K_2024"))
    rel = [
        ("Taiwan Semiconductor Manufacturing Co Ltd", 1046179, "SUPPLIER_OF", "NVIDIA CORP", NV, "FY2024", None, nv,
         "We rely on TSMC to manufacture our wafers."),
        ("Taiwan Semiconductor Manufacturing Co Ltd", 1046179, "SUPPLIER_OF", "ADVANCED MICRO DEVICES INC", AMD_CIK,
         "FY2024", None, amd, "TSMC manufactures our wafers."),
        ("Samsung Electronics", None, "SUPPLIER_OF", "NVIDIA CORP", NV, "FY2024", None, nv, "Samsung supplies memory."),
        ("ADVANCED MICRO DEVICES INC", AMD_CIK, "ACQUIRED", "Xilinx", None, "FY2023", None, amd_old,
         "In February 2022, we completed the acquisition of Xilinx."),
        ("ADVANCED MICRO DEVICES INC", AMD_CIK, "ACQUIRED", "Pensando Systems", None, "FY2023", None, amd_old,
         "In 2022 we also acquired Pensando."),
        ("Lisa Su", None, "EXECUTIVE_OF", "ADVANCED MICRO DEVICES INC", AMD_CIK, "FY2024",
         "President; Chief Executive Officer", amd, "Lisa Su, our President and Chief Executive Officer."),
        ("Jean Hu", None, "EXECUTIVE_OF", "ADVANCED MICRO DEVICES INC", AMD_CIK, "FY2024",
         "Chief Financial Officer", amd, "Jean Hu, our Chief Financial Officer."),
        ("NVIDIA CORP", NV, "COMPETES_WITH", "ADVANCED MICRO DEVICES INC", AMD_CIK, "FY2024", None, nv,
         "We compete with AMD."),
    ]
    with store.conn:
        store.conn.executemany(
            "INSERT INTO relations (subject, subject_cik, predicate, object, object_cik, context_period, qualifier, "
            "chunk_id, sentence, method) VALUES (?,?,?,?,?,?,?,?,?, 'test')", rel)


@pytest.fixture
def engine(corpus):  # noqa: F811
    add_relations(corpus)
    return AnswerEngine(corpus, make_retriever(corpus), options={"generate": False})


# ------------------------------------------------------------------ router and facts
@pytest.mark.parametrize("question, kind", [
    ("What was NVIDIA's total revenue in fiscal 2024?", "factual"),
    ("How much cash and cash equivalents did AMD have at the end of fiscal 2023?", "factual"),
    ("Which company had higher revenue in fiscal 2024, NVIDIA or AMD?", "comparative"),
    ("How did NVIDIA's revenue change from fiscal 2023 to fiscal 2024?", "trend"),
    ("Which company did AMD acquire in 2022?", "relational"),
    ("Who is the CEO of AMD?", "relational"),
    ("Which foundry supplies both NVIDIA and AMD?", "relational"),
    ("Did any company restate a previously reported revenue figure?", "contradiction"),
    ("What risks do export controls pose to NVIDIA?", "explanatory"),
    ("What happened to NVIDIA's planned acquisition of Arm?", "explanatory"),
    ("What factors drove AMD's data center revenue growth?", "explanatory"),
])
def test_router(corpus, question, kind):  # noqa: F811
    assert route(question, CompanyLexicon(corpus)).type == kind


def test_metric_words():
    assert find_metric("What were Apple's net sales?") == "revenue"
    assert find_metric("diluted earnings per share in Q3") == "eps_diluted"
    assert find_metric("How much did they spend on research and development?") == "rd_expense"
    assert find_metric("Who is the CEO?") is None


def test_fact_book_and_q4_derivation(corpus):  # noqa: F811
    fb = FactBook(corpus)
    assert fb.get("NVDA", "revenue", "FY2024")["val"] == 60922e6
    assert fb.get("AMD", "revenue", "FY2024-Q3")["val"] == 6819e6
    assert fb.covers("NVDA", "FY2024") and not fb.covers("NVDA", "FY2030")
    with corpus.conn:
        for q, v in (("Q1", 7192), ("Q2", 13507)):
            corpus.conn.execute("INSERT INTO facts (source_doc, cik, ticker, taxonomy, tag, unit, period_start, "
                                "period_end, val, accn, fy, fp, form, filed) VALUES ('NVDA_companyfacts', ?, 'NVDA', "
                                "'us-gaap', 'Revenues', 'USD', '2023-01-30', '2023-04-30', ?, ?, 2024, ?, '10-Q', "
                                "'2023-05-26')", (NV, v * 1e6, f"NVDA-2024-{q}", q))
            corpus.conn.execute("INSERT INTO documents (doc_id, sha256, format, ticker, cik, company, form, accession, "
                                "filing_date) VALUES (?, 'x', 'html', 'NVDA', ?, 'NVIDIA CORP', '10-Q', ?, '2023-05-26')",
                                (f"NVDA_10-Q_{q}", NV, f"NVDA-2024-{q}"))
    q4 = FactBook(corpus).get("NVDA", "revenue", "FY2024-Q4")
    assert q4["derived"] and q4["val"] == pytest.approx((60922 - 7192 - 13507 - 18120) * 1e6)
    assert format_value(60922e6, "revenue") == "$60.9 billion" and format_value(8.68e9, "revenue") == "$8.68 billion"
    assert format_value(11.93, "eps_diluted") == "$11.93" and period_text("FY2024-Q3") == "the third quarter of fiscal 2024"


# ------------------------------------------------------------------ graph and multi-step retrieval
def test_graph_index(corpus):  # noqa: F811
    add_relations(corpus)
    g = GraphIndex(corpus)
    nv, amd = g.node_for_ticker("NVDA"), g.node_for_ticker("AMD")
    suppliers = {e.subject for e in g.neighbours(nv, "SUPPLIER_OF", "in")}
    assert suppliers == {"Taiwan Semiconductor Manufacturing Co Ltd", "Samsung Electronics"}
    common = g.common_neighbours([nv, amd], "SUPPLIER_OF")
    assert len(common) == 1 and common[0][0] == "cik:1046179"
    assert [e.subject for e in g.executives(amd, "ceo")] == ["Lisa Su"]
    assert [e.subject for e in g.executives(amd, "cfo")] == ["Jean Hu"]
    assert g.find_nodes("Which company acquired Xilinx?") == ["name:xilinx"]


def test_multistep_sub_queries_and_retry(corpus):  # noqa: F811
    lex = CompanyLexicon(corpus)
    plan = route("Which company had higher revenue in fiscal 2024, NVIDIA or AMD?", lex)
    subs = sub_queries(plan)
    assert [s[0] for s in subs] == ["NVDA", "AMD"]
    trend = route("How did NVIDIA's revenue change from fiscal 2023 to fiscal 2024?", lex)
    assert [s[0] for s in sub_queries(trend)] == ["FY2023", "FY2024"]
    g = gather(make_retriever(corpus), plan, k=4)
    assert {p.chunk_id.split("_")[0] for p in g.passages} == {"NVDA", "AMD"} and len(g.steps) >= 2
    assert sufficient([Passage("x", "", "Revenue was $5.2 billion.")], "revenue")
    assert not sufficient([Passage("x", "", "Revenue depends on demand.")], "revenue")


# ------------------------------------------------------------------ answers
def test_factual_answer_is_cited_and_verified(engine):
    a = engine.ask("What was NVIDIA's revenue in fiscal 2024?")
    assert not a.abstained and "$60.9 billion" in a.text and a.verdict == "supported"
    (n, passage), = a.citations()
    assert "60,922" in passage.body
    assert a.confidence > 0.5


def test_comparative_and_trend_answers(engine):
    a = engine.ask("Which company had higher revenue in fiscal 2024, NVIDIA or AMD?")
    assert "NVIDIA had the higher revenue" in a.text and "$25.8 billion" in a.text
    t = engine.ask("How did NVIDIA's revenue change from fiscal 2023 to fiscal 2024?")
    assert "increased from $27.0 billion" in t.text and "+125.9%" in t.text


def test_relational_answers(engine):
    assert "Xilinx" in engine.ask("Which company did AMD acquire in 2022?").text
    assert "Lisa Su" in engine.ask("Who is the CEO of AMD?").text
    assert "Jean Hu" in engine.ask("Who is AMD's chief financial officer?").text
    assert "Taiwan Semiconductor" in engine.ask("Which foundry supplies both NVIDIA and AMD?").text
    chained = engine.ask("Who is the CEO of the company that acquired Xilinx?")
    assert "Lisa Su" in chained.text and any("hop 1" in s for s in chained.steps)


def test_abstentions(engine):
    for q in ["What was NVIDIA's revenue in fiscal 2030?", "What was Samsung's net income in fiscal 2023?",
              "Who will be AMD's CEO in 2030?"]:
        assert engine.ask(q).abstained, q


def test_segment_question_needs_segment_evidence(engine):
    a = engine.ask("What was NVIDIA's revenue from selling cars in fiscal 2024?")
    assert a.abstained and any("segment check" in x for x in a.steps)


def test_explanatory_from_search(engine):
    a = engine.ask("What does NVIDIA say about export controls on data center products?")
    assert not a.abstained and "Export controls" in a.text and a.citations()


def test_ablation_options(corpus):  # noqa: F811
    add_relations(corpus)
    plain = AnswerEngine(corpus, make_retriever(corpus), options={"generate": False, "structured": False,
                                                                 "graph": False, "router": False})
    a = plain.ask("What was NVIDIA's revenue in fiscal 2024?")
    assert a.plan.type == "explanatory" and not any("XBRL" in s for s in a.steps)


# ------------------------------------------------------------------ self-check
def test_number_matching():
    assert number_supported("revenue of $60.9 billion", ["Revenue | 60,922"])[0]
    # 10-K tables glue the $ to the figure and give the unit in the heading ("in millions")
    assert number_supported("revenue of $60.9 billion", ["Revenue | $60,922 | $26,974 | $26,914"])[0]
    assert number_supported("a loss of -$2.48 billion", ["Operating income (loss) | $(2,480)"])[0]
    assert number_supported("diluted EPS of $11.93", ["Diluted | $11.93"])[0]
    assert not number_supported("revenue of $61.5 billion", ["Revenue | 60,922"])[0]
    assert number_supported("margin of 72.7%", ["gross margin was 72.7%"])[0]
    assert number_supported("in fiscal 2024, 3 filings", ["nothing"])[0]          # years and counts ignored


class StubNLI:
    def probabilities(self, pairs):
        return [{"entailment": 0.9 if h.split()[0].lower() in p.lower() else 0.1, "contradiction": 0.05,
                 "neutral": 0.05} for p, h in pairs]


class ShortPremiseNLI:
    """Like real NLI models: entailment only when the premise is short and states the claim's key word."""
    def probabilities(self, pairs):
        return [{"entailment": 0.95 if len(p) < 400 and "export" in p.lower() else 0.02, "contradiction": 0.01,
                 "neutral": 0.97} for p, h in pairs]


def test_quotes_and_windows():
    from investigator.answer.selfcheck import quoted, windows
    filler = " ".join(f"Sentence {i} talks about unrelated accounting matters." for i in range(30))
    body = filler + " New export controls restrict sales of our data center products to China. " + filler
    passages = [Passage("a", "[NVIDIA | 10-K | FY2024 | Item 1A]", body)]
    quote = Claim("New export controls restrict sales of our data center products to China.", [1], "text")
    para = Claim("Export rules limit what NVIDIA can sell in China.", [1], "generated")
    verdict, _ = check([quote, para], passages, ShortPremiseNLI())
    assert quote.checks["support"].startswith("quoted") and quote.supported
    assert para.supported, "the window around the export sentence must be used, not the whole passage"
    assert quoted("New export controls restrict sales", body) and not quoted("short", body)
    assert "export controls" in windows(body, para.text)[0]


def test_check_with_nli():
    passages = [Passage("a", "[X]", "Revenue grew because of data center demand.")]
    claims = split_claims("Revenue grew on data center demand [1]. Profits collapsed [1]. Something [3].")
    verdict, rate = check(claims, passages, StubNLI())
    assert [c.supported for c in claims] == [True, False, False] and verdict == "partial"
    assert check([Claim("Search found nothing.", [], "system")], [])[0] == "supported"


# ------------------------------------------------------------------ contradictions
def test_stock_split_label():
    assert contradict.stock_split("eps_diluted", 1.74, 0.174) == 10
    assert contradict.stock_split("eps_diluted", 2.84, 0.71) == 4
    assert contradict.stock_split("eps_diluted", 1.74, 1.60) is None
    assert contradict.stock_split("revenue", 100.0, 10.0) is None


def test_restatement_and_text_vs_xbrl(corpus):  # noqa: F811
    with corpus.conn:   # the FY2024 10-K repeats FY2023 revenue with a revised value
        corpus.conn.execute("INSERT INTO facts (source_doc, cik, ticker, taxonomy, tag, unit, period_start, period_end, "
                            "val, accn, fy, fp, form, filed) SELECT source_doc, cik, ticker, taxonomy, tag, unit, "
                            "period_start, period_end, 27500000000, 'NVDA-2024-K', 2024, 'FY', '10-K', '2024-02-21' "
                            "FROM facts WHERE ticker = 'NVDA' AND accn = 'NVDA-2023-K'")
        chunk = corpus.query("SELECT chunk_id FROM chunks WHERE doc_id LIKE 'NVDA_10-K_2024%' LIMIT 1")[0]["chunk_id"]
        corpus.conn.executemany(
            "INSERT INTO relations (subject, subject_cik, predicate, object, value, unit, value_kind, period, "
            "context_period, chunk_id, sentence, method) VALUES ('NVIDIA CORP', ?, 'REPORTS', 'revenue', ?, 'USD', "
            "'level', 'FY2024', 'FY2024', ?, 'x', 'test')", [(NV, 60.9e9, chunk), (NV, 62.5e9, chunk)])
    r = contradict.xbrl_restatements(corpus)
    assert len(r) == 1 and r[0]["value_a"] == 26974e6 and r[0]["value_b"] == 27.5e9 and r[0]["label"] == "restatement"
    items, stats = contradict.text_vs_xbrl(corpus, FactBook(corpus))
    assert stats["revenue"] == {"consistent": 1, "mismatch": 1} and items[0]["value_a"] == 62.5e9
    contradict.save(corpus, r + items)
    assert len(contradict.lookup(corpus, ["NVDA"], "revenue")) == 2
    assert contradict.lookup(corpus, ["NVDA"], kinds=["xbrl_restatement"])[0]["kind"] == "xbrl_restatement"


def test_textual_contradictions(corpus):  # noqa: F811
    from investigator.ingest.chunker import Chunker
    from investigator.ingest.schema import Document, Section
    chunker = Chunker(target_tokens=80, overlap_tokens=0, min_tokens=5)
    base = "Our gaming business serves enthusiasts worldwide through partners and retail channels in many regions."
    for doc_id, fy, word in (("AMD_10-K_x1", 2023, "increase"), ("AMD_10-K_x2", 2024, "decrease")):
        meta = {"doc_id": doc_id, "sha256": doc_id, "ticker": "AMD", "cik": AMD_CIK, "company": "AMD", "form": "10-K",
                "filing_date": f"{fy}-02-01", "path": "", "url": ""}
        doc = Document(doc_id, "html", meta, [Section("Part II Item 7", f"{base} We expect gaming revenue to {word} "
                                                      f"in the coming fiscal year as demand changes.")])
        corpus.replace_document(doc, chunker.chunk_document(doc, f"FY{fy}"), (fy, "FY"))
    r = make_retriever(corpus)

    class OppositeNLI:
        def probabilities(self, pairs):
            return [{"contradiction": 0.95 if ("increase" in a) != ("increase" in b) else 0.0,
                     "entailment": 0.02, "neutral": 0.03} for a, b in pairs]
    meta = ChunkMeta(corpus, r.meta.ids)
    found = contradict.textual_contradictions(corpus, r.dense, meta, OppositeNLI(), per_company=50,
                                              sim_range=(0.5, 0.999), log=lambda *_: None)
    pair = [f for f in found if {"AMD_10-K_x1", "AMD_10-K_x2"} == {f["source_a"], f["source_b"]}]
    assert pair and pair[0]["label"] == "change_over_time" and "increase" in pair[0]["sentence_a"] + pair[0]["sentence_b"]


# ------------------------------------------------------------------ fine-tuning data
def test_section_labels_and_split():
    assert section_label("10-K", "Part I Item 1A") == "risk_factors"
    assert section_label("10-K", "Part II Item 7A") == "market_risk"
    assert section_label("10-Q", "Part I Item 2") == "mdna" and section_label("10-Q", "Part II Item 1A") == "risk_factors"
    assert section_label("10-K", "Part IV Item 15") is None
    ex = [{"text": f"t{i}", "label": "a" if i % 2 else "b", "ticker": f"T{i % 5}"} for i in range(100)]
    train, test, companies = split_by_company(ex, test_share=0.4)
    assert not {e["ticker"] for e in train} & {e["ticker"] for e in test} and len(companies) == 2
    assert macro_f1(["a", "b", "a"], ["a", "a", "a"], ["a", "b"])[0] == pytest.approx((0.8 + 0) / 2)


# ------------------------------------------------------------------ transformer components on tiny models
@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    pytest.importorskip("torch")
    from tiny_models import build_all
    return build_all(tmp_path_factory.mktemp("tiny"))


def test_tiny_models(tiny):
    from investigator.models.finetune import fine_tune, linear_probe
    from investigator.models.llm import Generator
    from investigator.models.pairs import NLI, Reranker
    from investigator.models.qa import ExtractiveQA
    assert Reranker(tiny["reranker"]).scores("revenue", ["revenue was 60.9 billion", "risk"]).shape == (2,)
    probs = NLI(tiny["nli"]).probabilities([("revenue increased", "revenue decreased")])
    assert set(probs[0]) == {"entailment", "contradiction", "neutral"} and sum(probs[0].values()) == pytest.approx(1)
    spans = ExtractiveQA(tiny["qa"], max_length=48, stride=16).answer("what was revenue?",
                                                                      ["revenue was 60.9 billion . " * 12, "risk"])
    assert spans and all(s.text for s in spans)
    assert isinstance(Generator(tiny["generator"], max_new_tokens=4).generate("system", "question"), str)
    train = [{"text": f"risk export {i}", "label": "risk_factors"} for i in range(8)] + \
            [{"text": f"revenue increased {i}", "label": "mdna"} for i in range(8)]
    for mode in ("full", "lora"):
        pred, info = fine_tune(tiny["classifier_base"], train, train[:4], ["mdna", "risk_factors"], mode=mode, epochs=1,
                               batch_size=8, max_length=32, log=lambda *_: None)
        assert len(pred) == 4 and info["trainable_params"] <= info["total_params"]
    assert len(linear_probe(tiny["classifier_base"], train, train[:3], max_length=32)[0]) == 3


def test_engine_with_tiny_models(corpus, tiny):  # noqa: F811
    from investigator.models.llm import Generator
    from investigator.models.pairs import NLI, Reranker
    from investigator.models.qa import ExtractiveQA
    add_relations(corpus)
    eng = AnswerEngine(corpus, make_retriever(corpus), reranker=Reranker(tiny["reranker"]), qa=ExtractiveQA(tiny["qa"]),
                       nli=NLI(tiny["nli"]), llm=Generator(tiny["generator"], max_new_tokens=6))
    a = eng.ask("What was NVIDIA's revenue in fiscal 2024?")
    assert "$60.9 billion" in a.text and a.mode == "generated -> draft"        # gibberish rejected by the self-check
    b = eng.ask("What does NVIDIA say about export controls?")
    assert b.text and (b.abstained or b.citations())
