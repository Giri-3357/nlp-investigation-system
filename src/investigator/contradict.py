"""Step 5 (requirement E): contradictions between documents, and whether they are real.

Three detectors, from most to least certain:

1. XBRL restatements. The same metric for the same period, reported with different values
   in two filings (a later 10-K revises last year's figure). Certain: both values are filed.
   Per-share figures that fall to exactly 1/N are labelled stock_split: they are explained,
   not contradictory (NVIDIA, Broadcom and Lam Research split 10-for-1 in 2024).
2. Text versus XBRL. A figure extracted from text (REPORTS, Step 2.5) that disagrees with the
   XBRL value for the same company, metric and period. Each disagreement is explained if it can be
   (explain_difference): a different basis (non-GAAP), scope (a segment, product line, region or
   customer), reporting period (a quarter or year-to-date figure against the full year), unit
   (thousands against millions) or entity (the sentence is about another company). What remains is
   labelled mismatch: unexplained, either an extraction error or a genuine inconsistency. The
   agreement rate is also an automatic precision estimate for the REPORTS extraction.
3. Textual. Similar passages of the same company in different filings (embedding similarity
   0.80-0.97: same topic, not a copy) are compared sentence by sentence with an NLI model.
   A pair judged contradictory is labelled:
     change_over_time   different periods: the statement was updated (expected, informative)
     conflict           same period, different documents (e.g. 10-K vs earnings release)

Results go to the `contradictions` table; answers check it before stating a figure.
"""
import math
import random
import re
from collections import defaultdict

import numpy as np

from .process.relations import sentence_spans
from .retrieve.numbers import NumberIndex
from .retrieve.xbrl import METRIC_TAGS, format_value

POLARITY = re.compile(r"\b(increas\w*|decreas\w*|higher|lower|grew|declin\w*|expect\w*|not|no|never|will|may|"
                      r"improv\w*|worsen\w*|exceed\w*|below|above|more|less)\b|\d", re.I)
WORD = re.compile(r"[a-z]{3,}")
SEGMENT = re.compile(r"\b(segments?|divisions?|business units?|reportable|data ?cent(?:er|re)|gaming|client|server|automotive|"
                     r"embedded|networking|wireless|handsets?|iPhone|iPad|Mac|wearables|services|visualization|"
                     r"infrastructure software|semiconductor solutions|graphics|foundry|DCAI|CCG|NEX|IFS|QCT|QTL|PCs?|"
                     r"enterprise|consumer|cloud|storage|DRAM|NAND|mobile|IoT|product lines?|regions?|Americas|China|"
                     r"Taiwan|Europe|Japan|international|customers?)\b", re.I)
PART_PERIOD = re.compile(r"\b(quarter|three months|six months|nine months|first half|second half|Q[1-4]|month)\b", re.I)
EXPLAINED = {
    "basis_difference": "a different basis (non-GAAP), not a contradiction",
    "unit_difference": "the same figure in a different unit (thousands against millions), not a contradiction",
    "entity_difference": "the sentence is about another company, not the filer",
    "period_difference": "the text covers part of the year (a quarter or year-to-date), XBRL the full fiscal year",
    "scope_difference": "the text covers part of the company (a segment, product line, region or customer), "
                        "XBRL the whole company",
    "mismatch": "unexplained: an extraction error or a genuine inconsistency",
}


def explain_difference(sentence, value, fact_value, period, basis=None, other_names=()):
    """Why a text figure differs from the XBRL figure for the same company, metric and period (a label)."""
    sentence = sentence or ""
    if basis == "non-GAAP":
        return "basis_difference"
    if value and fact_value:
        ratio = abs(value / fact_value)
        if any(abs(ratio * s - 1) <= 0.02 for s in (1e3, 1e-3, 1e6, 1e-6)):
            return "unit_difference"
    for name in other_names:
        if re.search(r"\b" + re.escape(name) + r"\b", sentence):
            return "entity_difference"
    smaller = value is not None and fact_value is not None and abs(value) < abs(fact_value)
    if smaller and "-Q" not in (period or "") and PART_PERIOD.search(sentence):
        return "period_difference"
    if smaller and SEGMENT.search(sentence):
        return "scope_difference"
    return "mismatch"


def _sig_tolerance(value, floor=0.006):
    """Relative tolerance allowed by the precision a number was written with ($61 billion -> +-0.8%)."""
    if not value:
        return floor
    s = f"{abs(value):.6g}".replace(".", "").lstrip("0")
    digits = len(s.rstrip("0").split("e")[0]) or 1
    exponent = math.floor(math.log10(abs(value)))
    half_unit = 0.5 * 10 ** (exponent - digits + 1)
    return max(floor, half_unit / abs(value))


SPLIT_RATIOS = (2, 3, 4, 5, 8, 10, 15, 20, 40)


def stock_split(metric, before, after, tolerance=0.02):
    """N if a per-share figure fell to 1/N of its first value (an N-for-1 split), else None."""
    if metric != "eps_diluted" or not before or not after or (before > 0) != (after > 0):
        return None
    ratio = after / before
    return next((k for k in SPLIT_RATIOS if abs(ratio * k - 1) <= tolerance), None)


def xbrl_restatements(store, numbers=None, min_rel=0.005):
    tags = {t: m for m, ts in METRIC_TAGS.items() for t in ts}
    accs = {r["accession"]: r for r in store.query("SELECT accession, doc_id, form, filing_date FROM documents "
                                                   "WHERE accession IS NOT NULL")}
    rows = store.query(f"SELECT ticker, tag, unit, period_start, period_end, val, accn, fy, fp, form, filed FROM facts "
                       f"WHERE taxonomy = 'us-gaap' AND tag IN ({','.join('?' * len(tags))})", tuple(tags))
    groups = defaultdict(list)
    for r in rows:
        if r["accn"] in accs:
            groups[(r["ticker"], r["tag"], r["unit"], r["period_start"], r["period_end"])].append(r)
    numbers = numbers or NumberIndex(store)
    out = []
    for (ticker, tag, unit, start, end), rs in groups.items():
        first = min(rs, key=lambda r: r["filed"] or "")
        last = max(rs, key=lambda r: r["filed"] or "")
        if first["accn"] == last["accn"] or not first["val"]:
            continue
        rel = abs(last["val"] - first["val"]) / abs(first["val"])
        if rel < min_rel:
            continue
        metric = tags[tag]
        span = f"{start} to {end}" if start else f"as of {end}"
        split = stock_split(metric, first["val"], last["val"])
        ca = numbers.best_chunk(ticker, first["val"], metric, first["accn"])
        cb = numbers.best_chunk(ticker, last["val"], metric, last["accn"])
        reason = (f"consistent with a {split}-for-1 stock split (per-share figures are restated after a split)"
                  if split else "a later filing revised the figure (restatement, recast or reclassification)")
        out.append({"kind": "xbrl_restatement", "label": "stock_split" if split else "restatement", "ticker": ticker,
                    "metric": metric,
                    "period_a": f"{span} (FY{first['fy']} {first['fp']})", "period_b": f"{span} (FY{last['fy']} {last['fp']})",
                    "value_a": first["val"], "value_b": last["val"], "rel_diff": rel,
                    "source_a": f"{first['form']} filed {first['filed']}", "source_b": f"{last['form']} filed {last['filed']}",
                    "chunk_a": ca, "chunk_b": cb, "sentence_a": None, "sentence_b": None, "score": 1.0,
                    "explanation": f"{metric} for {span} was {format_value(first['val'], metric)} in the {first['form']} "
                                   f"filed {first['filed']} and {format_value(last['val'], metric)} in the {last['form']} "
                                   f"filed {last['filed']} ({rel:.1%} apart): {reason}."})
    return out


def text_vs_xbrl(store, factbook, aliases=None):
    """(contradictions, stats). Compares REPORTS facts with an explicit or header period to XBRL."""
    from .process.entities import DEFAULT_ALIASES
    aliases = aliases or DEFAULT_ALIASES
    tickers = {r["cik"]: r["ticker"] for r in store.query("SELECT DISTINCT cik, ticker FROM documents WHERE cik IS NOT NULL")}
    others = {t: [n for o, ns in aliases.items() if o != t for n in ns if len(n) >= 3] for t in set(tickers.values())}
    rows = store.query("SELECT subject_cik, object AS metric, value, unit, period, context_period, basis, chunk_id, "
                       "sentence FROM relations WHERE predicate = 'REPORTS' AND value_kind = 'level'")
    stats = defaultdict(lambda: defaultdict(int))
    out = []
    for r in rows:
        ticker, metric = tickers.get(r["subject_cik"]), r["metric"]
        if not ticker or (metric not in METRIC_TAGS and metric != "gross_margin"):
            continue
        period = r["period"] if r["period"] and r["period"].startswith("FY") else r["context_period"]
        if not period or not period.startswith("FY"):
            continue
        fact = factbook.get(ticker, metric, period)
        if not fact or not fact["val"]:
            continue
        if (metric == "gross_margin") != (r["unit"] == "ratio"):
            stats[metric]["unit_mismatch"] += 1
            continue
        rel = abs(r["value"] - fact["val"]) / abs(fact["val"])
        if rel <= _sig_tolerance(r["value"]):
            stats[metric]["consistent"] += 1
            continue
        label = explain_difference(r["sentence"], r["value"], fact["val"], period, r["basis"], others.get(ticker, ()))
        stats[metric][label] += 1
        out.append({"kind": "text_vs_xbrl", "label": label, "ticker": ticker, "metric": metric, "period_a": period,
                    "period_b": period, "value_a": r["value"], "value_b": fact["val"], "rel_diff": rel,
                    "source_a": "text", "source_b": f"XBRL {fact['form']} filed {fact['filed']}",
                    "chunk_a": r["chunk_id"], "chunk_b": None, "sentence_a": r["sentence"], "sentence_b": None,
                    "score": min(1.0, rel), "explanation": f"The text states {format_value(r['value'], metric)} for "
                    f"{metric} ({period}); XBRL reports {format_value(fact['val'], metric)}: {EXPLAINED[label]}."})
    return out, {m: dict(v) for m, v in stats.items()}


def textual_contradictions(store, dense, meta, nli, per_company=300, max_pairs=1500, threshold=0.85, seed=13,
                           sim_range=(0.80, 0.97), log=print):
    """Candidate sentence pairs from similar passages of the same company, judged by NLI in both directions."""
    rng = random.Random(seed)
    text_rows = np.array([k == "text" and not d.endswith("_companyfacts") for k, d in zip(meta.kind, meta.doc_id)])
    pairs = []
    for ticker in sorted(set(meta.ticker)):
        idx = np.flatnonzero((meta.ticker == ticker) & text_rows & dense.present)
        if len(idx) < 2:
            continue
        sample = sorted(rng.sample(list(idx), min(per_company, len(idx))))
        sims = dense.matrix[sample] @ dense.matrix[idx].T
        for row, i in enumerate(sample):
            s = sims[row]
            ok = (s >= sim_range[0]) & (s < sim_range[1]) & (meta.doc_id[idx] != meta.doc_id[i])
            if ok.any():
                j = idx[np.flatnonzero(ok)[np.argmax(s[ok])]]
                pairs.append((int(i), int(j), float(s[np.flatnonzero(idx == j)[0]])))
    log(f"  {len(pairs)} similar passage pairs (same company, different filing, similarity {sim_range[0]}-{sim_range[1]})")
    bodies = {r["chunk_id"]: r["body"] for r in store.query("SELECT chunk_id, body FROM chunks WHERE kind = 'text'")}
    candidates = []
    for i, j, sim in pairs:
        a_sents = [t for _, _, t in sentence_spans(bodies.get(meta.ids[i], "")) if 6 <= len(t.split()) <= 60]
        b_sents = [t for _, _, t in sentence_spans(bodies.get(meta.ids[j], "")) if 6 <= len(t.split()) <= 60]
        scored = []
        for a in a_sents:
            wa = set(WORD.findall(a.lower()))
            for b in b_sents:
                if a == b or not (POLARITY.search(a) and POLARITY.search(b)):
                    continue
                wb = set(WORD.findall(b.lower()))
                jac = len(wa & wb) / max(1, len(wa | wb))
                if 0.25 <= jac < 0.9:
                    scored.append((jac, a, b))
        for jac, a, b in sorted(scored, reverse=True)[:2]:
            candidates.append((i, j, a, b, jac, sim))
    rng.shuffle(candidates)
    candidates = candidates[:max_pairs]
    log(f"  {len(candidates)} sentence pairs checked with NLI (both directions)")
    if not candidates or nli is None:
        return []
    p_ab = nli.probabilities([(a, b) for _, _, a, b, _, _ in candidates])
    p_ba = nli.probabilities([(b, a) for _, _, a, b, _, _ in candidates])
    out = []
    for (i, j, a, b, jac, sim), x, y in zip(candidates, p_ab, p_ba):
        score = max(x["contradiction"], y["contradiction"])
        if score < threshold or max(x["entailment"], y["entailment"]) > 0.3:
            continue
        same = meta.fy[i] == meta.fy[j] and meta.fp[i] == meta.fp[j] and meta.fy[i] > 0
        pa = f"FY{meta.fy[i]} {meta.fp[i]}".strip() if meta.fy[i] else "unknown"
        pb = f"FY{meta.fy[j]} {meta.fp[j]}".strip() if meta.fy[j] else "unknown"
        out.append({"kind": "textual", "label": "conflict" if same else "change_over_time", "ticker": meta.ticker[i],
                    "metric": None, "period_a": pa, "period_b": pb, "value_a": None, "value_b": None, "rel_diff": None,
                    "source_a": meta.doc_id[i], "source_b": meta.doc_id[j], "chunk_a": meta.ids[i], "chunk_b": meta.ids[j],
                    "sentence_a": a, "sentence_b": b, "score": round(score, 3),
                    "explanation": ("Same period, different documents: the statements disagree." if same else
                                    f"The statement changed between {pa} and {pb}.")})
    return sorted(out, key=lambda c: -c["score"])


COLUMNS = ["kind", "label", "ticker", "metric", "period_a", "period_b", "value_a", "value_b", "rel_diff", "source_a",
           "source_b", "chunk_a", "chunk_b", "sentence_a", "sentence_b", "score", "explanation"]


def save(store, items, kinds=None):
    """Replace the stored contradictions (only those of `kinds`, if given)."""
    with store.conn:
        if kinds:
            store.conn.execute(f"DELETE FROM contradictions WHERE kind IN ({','.join('?' * len(kinds))})", tuple(kinds))
        else:
            store.conn.execute("DELETE FROM contradictions")
        store.conn.executemany(f"INSERT INTO contradictions VALUES ({','.join('?' * len(COLUMNS))})",
                               [tuple(c.get(k) for k in COLUMNS) for c in items])


def lookup(store, tickers=None, metric=None, kinds=None, limit=10):
    sql, params = "SELECT * FROM contradictions WHERE 1=1", []
    if tickers:
        sql += f" AND ticker IN ({','.join('?' * len(tickers))})"
        params += list(tickers)
    if metric:
        sql += " AND metric = ?"
        params.append(metric)
    if kinds:
        sql += f" AND kind IN ({','.join('?' * len(kinds))})"
        params += list(kinds)
    sql += " ORDER BY CASE kind WHEN 'xbrl_restatement' THEN 0 WHEN 'textual' THEN 1 ELSE 2 END, rel_diff DESC, score DESC LIMIT ?"
    return store.query(sql, tuple(params) + (limit,))
