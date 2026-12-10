"""Step 2.3: document-type classification from the text alone.

Why classify when EDGAR already says "10-K"? Because hand-collected PDFs, and any file
added later, arrive without trustworthy metadata. The classifier must recognise a
document from its words. EDGAR's form types give us the training labels for free.

Evaluation design (what to defend):
  * Split by company (GroupKFold over tickers): the test fold only contains companies the
    model never saw, so it cannot win by memorising company-specific wording.
  * Two baselines: majority class, and hand-written keyword rules.
  * Ablation "masked": cover-page giveaways ("FORM 10-K", "quarterly report", "press
    release", "Exhibit 99.1" ...) are removed, to test whether the model learned the
    content of each document type or only the label printed on its cover.
  * Classes with too few documents are not trained on. Their documents are predicted at
    the end, and predictions below a confidence threshold become "uncertain".
"""
import json
import re
from collections import Counter

import numpy as np
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline

from ..acquire.edgar import base_form

PRESS_RELEASE_EXHIBIT = re.compile(r"^EX-99(\.0?1)?$", re.I)
FORM_WORDS = re.compile(
    r"\b(?:form\s*)?(?:10-?k(?:/a)?|10-?q(?:/a)?|8-?k(?:/a)?|20-?f)\b"
    r"|\bannual report\b|\bquarterly report\b|\bpress release\b|\bfor immediate release\b"
    r"|\bexhibit\s*99(?:\.\d+)?\b|\bsustainability report\b|\bcorporate responsibility report\b",
    re.I)


# ----------------------------------------------------------------------------- labels
# "fine" follows EDGAR's filing slots. "merged" follows content: EX-99.2 exhibits (CFO
# commentary, supplementary tables) are filed by only a few companies and read like the
# press release they accompany, so both become "earnings_release".
LABEL_SCHEMES = ("merged", "fine")


def label_for(row, scheme="fine"):
    """Gold label from metadata, or None for documents that are not classified (XBRL JSON)."""
    label = _fine_label(row)
    if scheme == "merged" and label in ("press_release", "supplementary_exhibit"):
        return "earnings_release"
    return label


def _fine_label(row):
    if row.get("source_type") == "xbrl_companyfacts" or row.get("format") == "json":
        return None
    form = base_form(row.get("form") or "")
    if form == "10-K":
        return "annual_report"
    if form == "10-Q":
        return "quarterly_report"
    if form == "8-K":
        return "press_release" if PRESS_RELEASE_EXHIBIT.match(row.get("exhibit_type") or "") else "supplementary_exhibit"
    if row.get("source_type") == "manual":
        title = (row.get("title") or "").lower()
        return "sustainability_report" if ("sustainab" in title or "responsib" in title or "esg" in title) else "other_report"
    return None


def mask_form_words(text):
    return FORM_WORDS.sub(" ", text)


# -------------------------------------------------------------------------- baselines
def keyword_rule(text):
    """Hand-written rules a person might try first. Order matters: 10-Q before 10-K."""
    t = text[:6000].lower()
    if re.search(r"form\s*10-?q\b|quarterly report", t):
        return "quarterly_report"
    if re.search(r"form\s*10-?k\b|annual report pursuant", t):
        return "annual_report"
    if re.search(r"sustainab|corporate responsibility|scope [123] emissions", t):
        return "sustainability_report"
    if re.search(r"press release|announces|reports? (record )?(first|second|third|fourth)[- ]quarter|"
                 r"(first|second|third|fourth)[- ]quarter (and fiscal (year )?\d{4} )?(financial )?results", t):
        return "press_release"
    return "supplementary_exhibit"


def build_model(seed=13):
    return make_pipeline(
        TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=2, max_features=200_000),
        LogisticRegression(max_iter=3000, class_weight="balanced", random_state=seed),
    )


# ------------------------------------------------------------------------- evaluation
def cross_validate(texts, labels, groups, method, n_splits=5, seed=13):
    """Out-of-fold predictions with company-grouped folds. method: 'tfidf_lr' | 'keywords' | 'majority'."""
    y = np.array(labels, dtype=object)
    preds = np.empty(len(y), dtype=object)
    fold_scores = []
    classes = sorted(set(labels))
    folds = GroupKFold(n_splits=min(n_splits, len(set(groups))))
    for train, test in folds.split(texts, y, groups):
        if method == "keywords":
            p = np.array([keyword_rule(texts[i]) for i in test], dtype=object)
            if "earnings_release" in classes:     # merged scheme: the rule's exhibit labels merge too
                p = np.array(["earnings_release" if x in ("press_release", "supplementary_exhibit") else x
                              for x in p], dtype=object)
        else:
            model = build_model(seed) if method == "tfidf_lr" else DummyClassifier(strategy="most_frequent")
            model.fit([texts[i] for i in train], y[train])
            p = model.predict([texts[i] for i in test])
        preds[test] = p
        fold_scores.append(f1_score(y[test], p, labels=classes, average="macro", zero_division=0))
    return preds, fold_scores


def summarise(labels, preds, fold_scores):
    classes = sorted(set(labels))
    p, r, f, n = precision_recall_fscore_support(labels, preds, labels=classes, average=None, zero_division=0)
    return {
        "macro_f1": float(f1_score(labels, preds, labels=classes, average="macro", zero_division=0)),
        "macro_f1_fold_mean": float(np.mean(fold_scores)),
        "macro_f1_fold_sd": float(np.std(fold_scores)),
        "accuracy": float(accuracy_score(labels, preds)),
        "per_class": {c: {"precision": float(p[i]), "recall": float(r[i]), "f1": float(f[i]), "support": int(n[i])}
                      for i, c in enumerate(classes)},
        "confusion_matrix": {"labels": classes,
                             "matrix": confusion_matrix(labels, preds, labels=classes).tolist()},
    }


def run_classification(store, max_words=2000, min_class_count=10, n_splits=5, threshold=0.6, seed=13,
                       scheme="merged", log=print):
    """Evaluate baselines and the TF-IDF model, then label every document in the database."""
    rows = {r["doc_id"]: r for r in store.query("SELECT * FROM documents")}
    texts_by_id = store.document_texts(max_words=max_words)

    gold = {d: label_for(rows[d], scheme) for d in texts_by_id}
    counts = Counter(l for l in gold.values() if l)
    trainable = {c for c, n in counts.items() if n >= min_class_count}
    ids = sorted(d for d, l in gold.items() if l in trainable)
    texts = [texts_by_id[d] for d in ids]
    labels = [gold[d] for d in ids]
    groups = [rows[d]["ticker"] for d in ids]
    if len(trainable) < 2 or len(set(groups)) < 2:
        raise ValueError(f"Need at least 2 classes with >= {min_class_count} documents and 2 companies; "
                         f"found classes {dict(counts)} and companies {sorted(set(groups))}.")
    log(f"Documents: {len(texts_by_id)} classifiable; classes (count): {dict(counts)}")
    log(f"Trained and evaluated on: {sorted(trainable)} ({len(ids)} documents, {len(set(groups))} companies)")
    skipped = sorted(set(counts) - trainable)
    if skipped:
        log(f"Too few documents to train on (< {min_class_count}): {skipped}; predicted as out-of-scope tests")

    # Sanity check for the ablation: how much text does masking actually remove?
    hits = [len(FORM_WORDS.findall(t)) for t in texts]
    masking = {"documents_with_cover_words": sum(h > 0 for h in hits) / len(hits),
               "mean_matches_per_document": float(np.mean(hits))}
    log(f"Masking removes cover words from {masking['documents_with_cover_words']:.0%} of documents "
        f"({masking['mean_matches_per_document']:.1f} matches per document on average)")

    results = {"setup": {"scheme": scheme, "masking": masking,
                         "max_words": max_words, "n_splits": n_splits, "min_class_count": min_class_count,
                         "class_counts": dict(counts), "trained_classes": sorted(trainable),
                         "n_documents": len(ids), "n_companies": len(set(groups))},
               "runs": {}}
    for mode in ("full_text", "masked_cover_words"):
        mode_texts = texts if mode == "full_text" else [mask_form_words(t) for t in texts]
        for method in ("majority", "keywords", "tfidf_lr"):
            preds, scores = cross_validate(mode_texts, labels, groups, method, n_splits, seed)
            results["runs"][f"{method}/{mode}"] = summarise(labels, list(preds), scores)

    # Final model on all trainable documents (full text: the cover page is legitimate evidence).
    model = build_model(seed)
    model.fit(texts, labels)
    all_ids = sorted(texts_by_id)
    proba = model.predict_proba([texts_by_id[d] for d in all_ids])
    classes = list(model.classes_)
    predictions = []
    for d, pr in zip(all_ids, proba):
        best = int(np.argmax(pr))
        label = classes[best] if pr[best] >= threshold else "uncertain"
        predictions.append({"doc_id": d, "predicted": label, "confidence": float(pr[best]),
                            "best_guess": classes[best], "gold": gold.get(d)})
    with store.conn:
        store.conn.executemany("UPDATE documents SET doc_class = ?, class_conf = ? WHERE doc_id = ?",
                               [(p["predicted"], p["confidence"], p["doc_id"]) for p in predictions])
    results["out_of_scope_predictions"] = [p for p in predictions if p["gold"] not in trainable]
    results["n_uncertain"] = sum(p["predicted"] == "uncertain" for p in predictions)
    return model, results, predictions


def save_results(results, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(results, indent=2), encoding="utf-8")
