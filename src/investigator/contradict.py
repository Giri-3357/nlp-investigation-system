"""Step 5 (requirement E): contradictions between documents, and whether they are real.

Three detectors, from most to least certain:

1. XBRL restatements. The same metric for the same period, reported with different values
   in two filings (a later 10-K revises last year's figure). Certain: both values are filed.
   Per-share figures that fall to exactly 1/N are labelled stock_split: they are explained,
   not contradictory (NVIDIA, Broadcom and Lam Research split 10-for-1 in 2024).
2. Text versus XBRL. A figure extracted from text (REPORTS, Step 2.5) that disagrees with the
   XBRL value for the same company, metric and period. Usually an extraction error, a
   different basis (non-GAAP) or scope (one segment); occasionally a real inconsistency. The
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


def text_vs_xbrl(store, factbook):
    """(contradictions, stats). Compares REPORTS facts with an explicit or header period to XBRL."""
    tickers = {r["cik"]: r["ticker"] for r in store.query("SELECT DISTINCT cik, ticker FROM documents WHERE cik IS NOT NULL")}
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
        label = "basis_difference" if r["basis"] == "non-GAAP" else "mismatch"
        stats[metric][label] += 1
        out.append({"kind": "text_vs_xbrl", "label": label, "ticker": ticker, "metric": metric, "period_a": period,
                    "period_b": period, "value_a": r["value"], "value_b": fact["val"], "rel_diff": rel,
                    "source_a": "text", "source_b": f"XBRL {fact['form']} filed {fact['filed']}",
                    "chunk_a": r["chunk_id"], "chunk_b": None, "sentence_a": r["sentence"], "sentence_b": None,
                    "score": min(1.0, rel), "explanation": f"The text states {format_value(r['value'], metric)} for "
                    f"{metric} ({period}); XBRL reports {format_value(fact['val'], metric)}."})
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


def save(store, items):
    with store.conn:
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
