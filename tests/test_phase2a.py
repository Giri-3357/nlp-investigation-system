"""Phase 2a: document classification (Step 2.3) and duplicate detection (Step 2.4)."""
import random

import numpy as np
import pytest

from investigator.ingest.chunker import Chunker
from investigator.ingest.schema import Document, Section
from investigator.ingest.store import Store
from investigator.process.classify import keyword_rule, label_for, mask_form_words, run_classification
from investigator.process.dedup import (MinHasher, candidate_probability, estimated_jaccard, exact_jaccard,
                                        find_duplicates, near_duplicate_groups, perturb, planted_evaluation)

VOCAB = {
    "annual_report": "fiscal year annual results business overview risk factors competition employees properties "
                     "legal proceedings market for common equity selected financial data stockholders segments",
    "quarterly_report": "three months ended six months ended quarter interim condensed unaudited sequential "
                        "quarter-over-quarter compared with the prior quarter period-end balances",
    "press_release": "today announced results record quarterly revenue chief executive officer said outlook "
                     "conference call webcast guidance expects investors contact",
    "supplementary_exhibit": "commentary chief financial officer slides reconciliation non-gaap measures "
                             "supplemental information appendix schedule segment detail",
}
COVER = {"annual_report": "FORM 10-K ANNUAL REPORT", "quarterly_report": "FORM 10-Q QUARTERLY REPORT",
         "press_release": "PRESS RELEASE FOR IMMEDIATE RELEASE", "supplementary_exhibit": "Exhibit 99.2"}
FORMS = {"annual_report": ("10-K", ""), "quarterly_report": ("10-Q", ""),
         "press_release": ("8-K", "EX-99.1"), "supplementary_exhibit": ("8-K", "EX-99.2")}
SHARED_RISK = ("Export controls on advanced data center products could reduce our revenue and increase the cost "
               "and complexity of our supply chain, and further restrictions could follow in future periods "
               "as governments review the security implications of accelerated computing hardware.")


def _text(rng, label, company, cover=True):
    words = VOCAB[label].split()
    filler = "the company and its products markets customers revenue growth demand data center".split()
    sentences = []
    for _ in range(25):
        n = rng.randint(10, 16)
        sentences.append(" ".join(rng.choice(words if rng.random() < 0.5 else filler) for _ in range(n)).capitalize() + ".")
    body = f"{company} " + " ".join(sentences)
    return (COVER[label] + "\n" + body) if cover else body


@pytest.fixture
def corpus(tmp_path):
    """4 companies x 4 document types x 4 years, one sustainability PDF, and planted duplicates."""
    rng = random.Random(7)
    store = Store(tmp_path / "corpus.db")
    chunker = Chunker(target_tokens=80, overlap_tokens=10, min_tokens=10)

    def add(doc_id, meta, text, risk=None):
        meta = {"doc_id": doc_id, "sha256": doc_id, "path": "", "url": "", **meta}
        sections = [Section("Item 1", text)] + ([Section("Item 1A", risk)] if risk else [])
        doc = Document(doc_id, meta.get("format", "html"), meta, sections)
        store.replace_document(doc, chunker.chunk_document(doc, "FY"))

    for ticker in ("AAA", "BBB", "CCC", "DDD"):
        for label, (form, exhibit) in FORMS.items():
            for year in (2021, 2022, 2023, 2024):
                text = _text(rng, label, ticker)
                risk = SHARED_RISK if label == "annual_report" else None   # same risk section every year
                add(f"{ticker}_{form}_{year}_{label}", {"form": form, "exhibit_type": exhibit, "ticker": ticker,
                    "source_type": "edgar_exhibit" if exhibit else "edgar_filing", "filing_date": f"{year}-02-01"},
                    text, risk)
    exact_copy = _text(random.Random(99), "annual_report", "AAA")
    add("AAA_10-K_2025_original", {"form": "10-K", "ticker": "AAA", "source_type": "edgar_filing",
                                   "filing_date": "2025-02-01"}, exact_copy, SHARED_RISK)
    add("AAA_10-KA_2025_copy", {"form": "10-K/A", "ticker": "AAA", "source_type": "edgar_filing",
                                "filing_date": "2025-04-01"}, exact_copy, SHARED_RISK)
    add("AAA_pdf_sustainability", {"form": "REPORT", "ticker": "AAA", "source_type": "manual", "format": "pdf",
                                   "title": "AAA Sustainability Report 2024", "filing_date": "2024-06-01"},
        "Our Scope 1 and Scope 2 emissions fell as we bought renewable electricity. " * 20)
    add("AAA_companyfacts", {"form": "XBRL", "ticker": "AAA", "source_type": "xbrl_companyfacts", "format": "json"},
        "AAA reported Revenues of 1,000 USD for the 12 months from 2023-01-01 to 2023-12-31.")
    yield store
    store.close()


# ------------------------------------------------------------------------ classification
def test_labels_from_metadata():
    assert label_for({"form": "10-K/A"}) == "annual_report"
    assert label_for({"form": "10-Q"}) == "quarterly_report"
    assert label_for({"form": "8-K", "exhibit_type": "EX-99.1"}) == "press_release"
    assert label_for({"form": "8-K", "exhibit_type": "EX-99.01"}) == "press_release"
    assert label_for({"form": "8-K", "exhibit_type": "EX-99.2"}) == "supplementary_exhibit"
    assert label_for({"source_type": "manual", "title": "NVIDIA Sustainability Report"}) == "sustainability_report"
    assert label_for({"source_type": "xbrl_companyfacts", "format": "json"}) is None


def test_cover_words_are_masked():
    masked = mask_form_words("FORM 10-K Annual Report ... see Exhibit 99.1 and the press release")
    for word in ("10-K", "Annual Report", "Exhibit 99.1", "press release"):
        assert word.lower() not in masked.lower()


def test_keyword_rule():
    assert keyword_rule("UNITED STATES ... FORM 10-Q QUARTERLY REPORT") == "quarterly_report"
    assert keyword_rule("FORM 10-K ANNUAL REPORT PURSUANT TO SECTION 13") == "annual_report"
    assert keyword_rule("Acme Reports Record Fourth Quarter Results") == "press_release"


def test_classification_end_to_end(corpus):
    model, results, predictions = run_classification(corpus, min_class_count=5, n_splits=4, log=lambda *_: None)
    assert set(results["runs"]) == {f"{m}/{t}" for m in ("majority", "keywords", "tfidf_lr")
                                    for t in ("full_text", "masked_cover_words")}
    tfidf = results["runs"]["tfidf_lr/full_text"]
    assert tfidf["macro_f1_fold_mean"] > 0.9
    assert results["runs"]["majority/full_text"]["macro_f1_fold_mean"] < 0.3
    assert results["runs"]["tfidf_lr/masked_cover_words"]["macro_f1_fold_mean"] > 0.8   # content, not just covers
    # the sustainability PDF is a class too small to train on: it is predicted as an out-of-scope test
    oos = {p["doc_id"]: p for p in results["out_of_scope_predictions"]}
    assert "AAA_pdf_sustainability" in oos
    labelled = corpus.query("SELECT COUNT(*) AS n FROM documents WHERE doc_class IS NOT NULL")[0]["n"]
    assert labelled == len(predictions) == 67                     # every document except the XBRL facts


# ------------------------------------------------------------------------------- MinHash
def test_minhash_estimates_jaccard():
    rng = random.Random(1)
    h = MinHasher()
    words = [f"w{i}" for i in range(400)]
    errors = []
    for _ in range(40):
        a = " ".join(rng.choice(words) for _ in range(150))
        b_words = a.split()
        for i in rng.sample(range(len(b_words)), rng.randint(0, 60)):
            b_words[i] = rng.choice(words)
        b = " ".join(b_words)
        errors.append(abs(estimated_jaccard(h.signature(a), h.signature(b)) - exact_jaccard(h.shingles(a), h.shingles(b))))
    assert np.mean(errors) < 0.05                                 # standard error with 128 hashes is about 0.04


def test_lsh_curve_matches_guide():
    assert round(candidate_probability(0.8), 3) == 0.947
    assert round(candidate_probability(0.5), 3) == 0.061


def test_groups_and_large_buckets():
    h = MinHasher()
    base = "a b c d e f g h i j k l m n o p q r s t u v w x y z " * 3
    sigs = np.array([h.signature(base)] * 300 + [h.signature("completely different words here " * 10)])
    groups = near_duplicate_groups(sigs)
    assert len(groups) == 1 and len(groups[0]) == 300             # 300 copies, one comparison each


def test_perturbations_keep_order_of_similarity():
    rng = random.Random(3)
    h = MinHasher()
    text = " ".join(f"Sentence {i} talks about revenue growth and data center demand in detail." for i in range(12))
    sims = {k: exact_jaccard(h.shingles(text), h.shingles(perturb(text, k, rng)))
            for k in ("identical", "delete_one_sentence", "drop_30pct_sentences")}
    assert sims["identical"] == 1.0 > sims["delete_one_sentence"] > sims["drop_30pct_sentences"]


# ---------------------------------------------------------------- corpus-level detection
def test_document_level_exact_copy(corpus):
    stats, items, sigs, groups = find_duplicates(corpus, "doc", log=None)
    rows = {r["item_id"]: r for r in corpus.query("SELECT * FROM duplicates WHERE level = 'doc'")}
    assert rows["AAA_10-KA_2025_copy"]["canonical_id"] == "AAA_10-K_2025_original"   # earliest filing is canonical
    assert rows["AAA_10-KA_2025_copy"]["exact"] == 1
    assert stats["exact_duplicates"] >= 1


def test_chunk_level_shared_paragraph_and_cache(corpus):
    stats, items, sigs, groups = find_duplicates(corpus, "chunk", log=None)
    ids = {r["item_id"] for r in corpus.query("SELECT item_id FROM duplicates WHERE level = 'chunk'")}
    shared = [r["chunk_id"] for r in corpus.query("SELECT chunk_id FROM chunks WHERE body LIKE ?",
                                                    ("%Export controls on advanced data center products%",))]
    assert len(shared) >= 18 and all(c in ids for c in shared)    # the yearly risk paragraph is grouped
    again, *_ = find_duplicates(corpus, "chunk", log=None)
    assert again["new_signatures"] == 0                           # cached signatures are reused


def test_planted_evaluation_runs(corpus):
    stats, items, sigs, groups = find_duplicates(corpus, "chunk", log=None)
    ev = planted_evaluation(items, n_samples=40, min_words=20)
    assert ev["identical"]["recall"] == 1.0
    assert ev["change_numbers"]["recall"] > 0.8
    assert ev["random_pairs_different_documents"]["false_positive_rate"] < 0.1


# ------------------------------------------------------------------- 0.3.1 additions
def test_merged_label_scheme():
    assert label_for({"form": "8-K", "exhibit_type": "EX-99.2"}, "merged") == "earnings_release"
    assert label_for({"form": "8-K", "exhibit_type": "EX-99.1"}, "merged") == "earnings_release"
    assert label_for({"form": "10-Q"}, "merged") == "quarterly_report"


def test_fine_scheme_keeps_exhibit_classes_and_reports_masking(corpus):
    _, results, _ = run_classification(corpus, min_class_count=5, n_splits=4, scheme="fine", log=lambda *_: None)
    assert "supplementary_exhibit" in results["setup"]["trained_classes"]
    assert results["setup"]["masking"]["documents_with_cover_words"] > 0.9   # the ablation really removes words
    _, merged, _ = run_classification(corpus, min_class_count=5, n_splits=4, scheme="merged", log=lambda *_: None)
    assert merged["setup"]["trained_classes"] == ["annual_report", "earnings_release", "quarterly_report"]


def test_estimate_error_is_measured_on_planted_pairs(corpus):
    _, items, _, _ = find_duplicates(corpus, "chunk", log=None)
    ev = planted_evaluation(items, n_samples=40, min_words=20)
    assert 0 < ev["estimate_error_mean_abs"] < 0.06 and "estimate_error_p95_abs" in ev
