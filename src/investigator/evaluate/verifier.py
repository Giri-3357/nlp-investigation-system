"""An independent test of the self-check (requirement F; scripts/19_eval_selfcheck.py).

The gold questions measure the self-check only through the answers it lets through. This
test measures the checker itself, on claims whose truth is known by construction:

  1. Facts come from XBRL (what the company filed), each paired with a filing sentence that
     states the figure in prose: the cited passage.
  2. The true claim restates the fact in a sentence of its own ("NVIDIA's revenue was $60.9 billion
     in fiscal 2024."), with the figure printed as the filing prints it, so the test is about meaning,
     not number formats. It is not a quotation, so it has to be judged, not matched.
  3. Each true claim is broken in one controlled way, so the right verdict is known:
       wrong_number   the figure changed by 20-25%
       wrong_company  another company named, same passage
       wrong_period   the fiscal year shifted by one
       negated        "was not"
       added_detail   an unsupported cause appended

The claims are built from the silver facts, not from the gold questions, so the test is
independent of the evaluation set.
"""
import random
import re
from dataclasses import dataclass

from .silver import number_keys

METRIC_PHRASE = {
    "Revenues": "revenue", "RevenueFromContractWithCustomerExcludingAssessedTax": "revenue",
    "NetIncomeLoss": "net income", "GrossProfit": "gross profit", "OperatingIncomeLoss": "operating income",
    "ResearchAndDevelopmentExpense": "research and development expenses",
    "EarningsPerShareDiluted": "diluted earnings per share",
}
METRIC_WORDS = re.compile(r"revenue|sales|income|profit|earnings|research|r&d|per share|eps|margin", re.I)
ADDED = ["driven by record demand in Japan", "mainly because of a one-time licensing gain",
         "helped by lower tax rates in Ireland", "after the sale of its headquarters building"]
ORDINAL = {1: "first", 2: "second", 3: "third", 4: "fourth"}
ERROR_TYPES = ["wrong_number", "wrong_company", "wrong_period", "negated", "added_detail"]


@dataclass
class TestClaim:
    text: str
    error: str          # "none" for a true claim
    header: str
    body: str
    qid: str


def money(value, tag):
    if tag == "EarningsPerShareDiluted":
        return f"${value:.2f}"
    if abs(value) >= 1e9:
        return f"${value / 1e9:.1f} billion"
    return f"${value / 1e6:,.0f} million"


def period_text(period, shift=0):
    """'FY2024' -> 'fiscal 2024'; 'FY2024-Q2' -> 'the second quarter of fiscal 2024' (shift moves the year)."""
    m = re.match(r"FY(\d{4})(?:-Q(\d))?", period)
    year = int(m.group(1)) + shift
    return f"the {ORDINAL[int(m.group(2))]} quarter of fiscal {year}" if m.group(2) else f"fiscal {year}"


FIGURE = re.compile(r"\$?\s?(\d{1,3}(?:,\d{3})+|\d+)(\.\d+)?(\s*(?:thousand|million|billion|trillion))?", re.I)


def figure_phrase(sentence, keys):
    """The figure as the sentence prints it ('$6,522 million'), so the claim and its evidence use one format."""
    for m in FIGURE.finditer(sentence or ""):
        if number_keys(m.group(0)) & set(keys):
            phrase = m.group(0).strip()
            return phrase if phrase.startswith("$") else "$" + phrase
    return None


def change_figure(phrase, factor):
    """The same figure multiplied by `factor`, printed in the same format."""
    m = FIGURE.search(phrase)
    whole, dec, unit = m.group(1), m.group(2) or "", m.group(3) or ""
    value = float(whole.replace(",", "") + dec) * factor
    digits = len(dec) - 1 if dec else 0
    text = f"{value:,.{digits}f}" if "," in whole else f"{value:.{digits}f}"
    return "$" + text + unit


def prose_sentence(body, keys):
    """A sentence of the passage that states the figure in prose (not a table row), or None."""
    for s in re.split(r"(?<=[.!?])\s+|\n+", body):
        n_words = len(s.split())
        if not (8 <= n_words <= 70) or not METRIC_WORDS.search(s):
            continue
        if len(re.findall(r"\d[\d,.]*", s)) > 6:          # a flattened table row
            continue
        if number_keys(s) & set(keys):
            return s.strip()
    return None


def build_claims(queries, chunks, names, n=60, seed=13):
    """True and broken claims. queries: silver queries; chunks: chunk_id -> (header, body);
    names: ticker -> short company name. Returns ([TestClaim], skipped counts)."""
    rng = random.Random(seed)
    claims, skipped = [], {"negative or missing value": 0, "no prose sentence": 0}
    tickers = sorted(names)
    for q in queries:
        if len(claims) >= n * (1 + len(ERROR_TYPES)):
            break
        tag, value = q["tag"], q["value"]
        if tag not in METRIC_PHRASE or not value or value <= 0:
            skipped["negative or missing value"] += 1
            continue
        found, sentence = None, None
        for cid in sorted(q["relevant"]):
            if cid in chunks:
                sentence = prose_sentence(chunks[cid][1], q["value_keys"])
                if sentence:
                    found = chunks[cid]
                    break
        if not found:
            skipped["no prose sentence"] += 1
            continue
        header, body = found
        co, metric, when = names.get(q["ticker"], q["ticker"]), METRIC_PHRASE[tag], period_text(q["period"])
        figure = figure_phrase(sentence, q["value_keys"]) or money(value, tag)
        other = rng.choice([t for t in tickers if t != q["ticker"]] or [q["ticker"]])
        factor = rng.choice([0.8, 1.25])
        variants = {
            "none": f"{co}'s {metric} was {figure} in {when}.",
            "wrong_number": f"{co}'s {metric} was {change_figure(figure, factor)} in {when}.",
            "wrong_company": f"{names.get(other, other)}'s {metric} was {figure} in {when}.",
            "wrong_period": f"{co}'s {metric} was {figure} in {period_text(q['period'], -1)}.",
            "negated": f"{co}'s {metric} was not {figure} in {when}.",
            "added_detail": f"{co}'s {metric} was {figure} in {when}, {rng.choice(ADDED)}.",
        }
        for error, text in variants.items():
            claims.append(TestClaim(text, error, header, body, q["qid"]))
    return claims, skipped


def score(results):
    """results: [(error, rejected: bool)]. 'Positive' = the claim is wrong and should be rejected."""
    tp = sum(1 for e, r in results if e != "none" and r)
    fp = sum(1 for e, r in results if e == "none" and r)
    fn = sum(1 for e, r in results if e != "none" and not r)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    by_type = {}
    for e in ["none"] + ERROR_TYPES:
        xs = [r for t, r in results if t == e]
        if xs:
            by_type[e] = sum(xs) / len(xs)
    return {"precision": precision, "recall": recall, "f1": f1,
            "true_claims_accepted": 1 - by_type.get("none", 0.0),
            "rejected_by_type": by_type}
