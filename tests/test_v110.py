"""Version 1.1.0: design-choice experiments (G), the self-check test (F), answer sections and
explained differences (E)."""
from types import SimpleNamespace

from investigator.answer.selfcheck import Claim, check
from investigator.answer.sections import as_text, sections
from investigator.contradict import explain_difference
from investigator.evaluate.experiments import chunk_variant, found_within_budget, split_in_two, words_to_answer
from investigator.evaluate.verifier import (ERROR_TYPES, build_claims, change_figure, figure_phrase, money,
                                            period_text, prose_sentence, score)


# ---------------------------------------------------------------- G: chunk sizes
def _rows():
    body = "Revenue was $60.9 billion. Gross margin rose to 72.7%. Data Center grew strongly. Costs fell."
    return [{"doc_id": "d1", "section": "Item 7", "kind": "text", "ticker": "NVDA", "body": body + f" Part {i}."}
            for i in range(5)] + [{"doc_id": "d2", "section": "Item 7", "kind": "text", "ticker": "AMD", "body": "Other."}]


def test_split_in_two_cuts_at_a_sentence_and_keeps_the_text():
    a, b = split_in_two("One two three. Four five six. Seven eight nine. Ten eleven twelve.")
    assert a.endswith(".") and b[0].isupper()
    assert (a + " " + b).split() == "One two three. Four five six. Seven eight nine. Ten eleven twelve.".split()
    assert split_in_two("A single sentence") == ["A single sentence"]


def test_chunk_variants_cover_the_same_text():
    rows = _rows()
    words = sum(len(r["body"].split()) for r in rows)
    for factor, expect in ((1, 6), (2, 4), (4, 3), (0.5, 11)):
        units = chunk_variant(rows, factor)
        assert len(units) == expect, factor
        assert sum(len(t.split()) for _, t in units) == words
    # merging never crosses documents
    assert all("Revenue" not in x for _, x in chunk_variant(rows, 4) if "Other." in x)


def test_reading_budget():
    lengths = [300, 300, 300]
    assert found_within_budget([0, 1, 2], {2}, lengths, 1000) == 1.0
    assert found_within_budget([0, 1, 2], {2}, lengths, 500) == 0.0
    assert words_to_answer([0, 1, 2], {1}, lengths) == 600
    assert words_to_answer([0, 1], {2}, lengths) is None


# ---------------------------------------------------------------- F: test claims
def _query():
    return {"qid": "S001", "tag": "Revenues", "value": 60_922_000_000, "ticker": "NVDA", "period": "FY2024",
            "value_keys": ["60922", "60.9b"], "relevant": {"c1"}}


PASSAGE = ("[NVIDIA CORP | 10-K | FY2024 | Part II Item 7]", "Revenue for fiscal year 2024 was $60.9 billion, up 126% from a year ago, "
                                         "driven by Data Center demand.\nRevenue | $ 60,922 | $ 26,974 | 126 %")


def test_prose_sentence_skips_table_rows():
    assert prose_sentence(PASSAGE[1], ["60922", "60.9b"]).startswith("Revenue for fiscal year 2024")
    assert prose_sentence("Revenue | $ 60,922 | $ 26,974 | 1 | 2 | 3 | 4 | 5", ["60922"]) is None


def test_build_claims_makes_one_true_and_five_broken():
    claims, _ = build_claims([_query()], {"c1": PASSAGE}, {"NVDA": "NVIDIA", "AMD": "AMD"}, n=5)
    assert [c.error for c in claims] == ["none"] + ERROR_TYPES
    true = claims[0].text
    assert true == "NVIDIA's revenue was $60.9 billion in fiscal 2024."
    assert "fiscal 2023" in claims[3].text and "AMD's" in claims[2].text and "was not" in claims[4].text
    assert money(1.234, "EarningsPerShareDiluted") == "$1.23" and period_text("FY2024-Q2") == \
        "the second quarter of fiscal 2024"
    assert claims[1].text == "NVIDIA's revenue was $48.7 billion in fiscal 2024." or "$76.1 billion" in claims[1].text


def test_figure_is_written_as_the_filing_prints_it():
    assert figure_phrase("Revenue for fiscal 2022 was $6,522 million, up 5%.", ["6522", "6.52b"]) == "$6,522 million"
    assert change_figure("$6,522 million", 1.25) == "$8,152 million" or change_figure("$6,522 million", 1.25) == \
        "$8,153 million"
    assert change_figure("$60.9 billion", 0.8) == "$48.7 billion"


def test_self_check_rejects_a_wrong_number_and_accepts_the_true_claim():
    claims, _ = build_claims([_query()], {"c1": PASSAGE}, {"NVDA": "NVIDIA", "AMD": "AMD"}, n=5)
    verdicts = {}
    for tc in claims:
        c = Claim(tc.text, [1], "generated")
        check([c], [SimpleNamespace(header=tc.header, body=tc.body)], nli=None)
        verdicts[tc.error] = c.supported
    assert verdicts["none"] is True
    assert verdicts["wrong_number"] is False


def test_score():
    s = score([("none", False), ("none", True), ("wrong_number", True), ("negated", False)])
    assert s["true_claims_accepted"] == 0.5 and s["recall"] == 0.5 and s["precision"] == 0.5
    assert s["rejected_by_type"]["wrong_number"] == 1.0


# ---------------------------------------------------------------- E: sections and explained differences
def _answer(**kw):
    claims = [Claim("NVIDIA reported revenue of $60.9 billion for fiscal 2024.", [1], "structured", supported=True),
              Claim("NVIDIA's revenue increased from $27.0 billion in fiscal 2023 to $60.9 billion in fiscal 2024, "
                    "a change of +125.9%.", [1, 2], "structured", supported=True, computed=[125.9]),
              Claim("Revenue was driven by lower tax rates.", [3], "generated", supported=False),
              Claim("No passage mentions China revenue.", [], "system", supported=True)]
    base = dict(claims=claims, contradictions=[{"explanation": "Revenue for FY2023 was revised in a later 10-K."}],
                steps=["route: trend", "insufficient (no figure near 'revenue'): retried with synonyms"],
                abstained=False, text="...", confidence=0.62, support_rate=0.75, verdict="partial", mode="extractive",
                plan=SimpleNamespace(type="trend"))
    base.update(kw)
    return SimpleNamespace(**base)


def test_sections_keep_the_five_kinds_apart():
    s = sections(_answer())
    assert [i["text"] for i in s["supported_facts"]] == [
        "NVIDIA reported revenue of $60.9 billion for fiscal 2024.",
        "NVIDIA's revenue was $27.0 billion in fiscal 2023.", "NVIDIA's revenue was $60.9 billion in fiscal 2024."]
    assert s["supported_facts"][1]["sources"] == [1] and s["supported_facts"][2]["sources"] == [2]
    assert s["inferences"][0]["text"].startswith("NVIDIA's revenue increased") and "125.9%" in s["inferences"][0]["text"]
    assert s["conflicting_evidence"][0]["text"].startswith("Revenue for FY2023 was revised")
    missing = " ".join(i["text"] for i in s["missing_information"])
    assert "Could not be verified" in missing and "No passage mentions China" in missing
    assert "insufficient" not in missing                 # the retry worked: it is reported under uncertainty
    unc = " ".join(i["text"] for i in s["uncertainty"])
    assert "0.62 (medium)" in unc and "disagree" in unc and "second, broader search" in unc
    assert any("Inferences:" in line for line in as_text(_answer()))


def test_declined_answer_explains_what_is_missing():
    s = sections(_answer(abstained=True, claims=[], contradictions=[], text="The corpus ends in June 2025."))
    assert s["missing_information"][0]["text"] == "The system declined: The corpus ends in June 2025."
    assert s["supported_facts"] == [] and s["inferences"] == []


def test_explain_difference():
    e = explain_difference
    assert e("Non-GAAP gross margin was 75%", 0.75, 0.727, "FY2024", basis="non-GAAP") == "basis_difference"
    assert e("Revenue was $60,922 thousand", 60_922_000, 60_922_000_000, "FY2024") == "unit_difference"
    assert e("Revenue from Apple was $5 billion", 5e9, 60e9, "FY2024", other_names=["Apple"]) == "entity_difference"
    assert e("Fourth quarter revenue was $22.1 billion", 22.1e9, 60.9e9, "FY2024") == "period_difference"
    assert e("Data Center revenue was $47.5 billion", 47.5e9, 60.9e9, "FY2024") == "scope_difference"
    assert e("Revenue was $59.0 billion", 59.0e9, 60.9e9, "FY2024") == "mismatch"
    # a quarter figure compared with a quarter is not explained by the period
    assert e("Revenue for the quarter was $9.0 billion", 9.0e9, 9.5e9, "FY2024-Q2") == "mismatch"


# ---------------------------------------------------------------- F: the source lead-in for NLI premises
def test_source_context_names_company_form_and_period():
    from investigator.answer.selfcheck import source_context
    assert source_context("[NVIDIA CORP | 10-K | FY2024 | Part II Item 7]") == "In Nvidia Corp's 10-K for fiscal 2024:"
    assert source_context("[ADVANCED MICRO DEVICES INC | 10-Q | Q3 FY2024 | Part I Item 2]") == \
        "In Advanced Micro Devices Inc's 10-Q for the third quarter of fiscal 2024:"
    assert source_context("[HP INC | 8-K EX-99.1 | Q1 FY2023]").startswith("In HP Inc's 8-K EX-99.1")
    assert source_context("") == ""


def test_check_with_context_puts_the_source_in_the_premise():
    class FakeNLI:
        def __init__(self):
            self.pairs = []

        def probabilities(self, pairs):
            self.pairs += pairs
            return [{"entailment": 0.9, "contradiction": 0.05, "neutral": 0.05} for _ in pairs]

    nli = FakeNLI()
    c = Claim("NVIDIA's revenue was $60.9 billion in fiscal 2024.", [1], "generated")
    check([c], [SimpleNamespace(header=PASSAGE[0], body=PASSAGE[1])], nli=nli, context=True)
    assert c.supported and all(p.startswith("In Nvidia Corp's 10-K for fiscal 2024:") for p, _ in nli.pairs)
    nli2 = FakeNLI()
    check([Claim(c.text, [1], "generated")], [SimpleNamespace(header=PASSAGE[0], body=PASSAGE[1])], nli=nli2)
    assert not any(p.startswith("In Nvidia") for p, _ in nli2.pairs)          # default unchanged


def test_evaluation_keeps_engine_settings_it_does_not_set():
    """15_eval_system.py replaced the engine's settings with its own list and lost nli_context (KeyError)."""
    from investigator.evaluate import system

    class FakeEngine:
        opt = {"nli_context": True, "custom": 1}

        def ask(self, question):
            assert self.opt["nli_context"] is True and self.opt["custom"] == 1
            raise StopIteration          # enough: the settings were right when the question was asked

    engine = FakeEngine()
    gold = [{"qid": "F01", "question": "q", "answer_spec": "x"}]
    expected = SimpleNamespace(available=True)
    original = system.resolve
    system.resolve = lambda spec, factbook, store: expected
    try:
        system.run(engine, gold, None, None, [("FULL", {"generate": False})], log=lambda *_: None)
    except StopIteration:
        pass
    finally:
        system.resolve = original
    assert engine.opt["nli_context"] is True and engine.opt["custom"] == 1
