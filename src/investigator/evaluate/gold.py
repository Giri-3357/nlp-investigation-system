"""The hand-written evaluation questions (eval/gold_queries.csv) and how answers are scored (Step 8).

68 questions over eight types: factual, comparative, trend, relational, multi-hop, explanatory,
contradiction, unanswerable. Each has an answer specification that can be checked
automatically, so the whole system can be re-scored after every change:

  xbrl:NVDA:revenue:FY2024       the reported figure must appear in the answer (1% tolerance, any format)
  compare:revenue:FY2024:NVDA,AMD the company with the higher value must be named as higher
  change:NVDA:revenue:FY2023:FY2024 the direction of the change must be right
  text:Xilinx|Xilinx, Inc.        one of the names must appear
  keywords:export|China           not abstained, supported, and one keyword appears (open questions)
  contra:xbrl_restatement:revenue  names a company found in the contradiction table (or says none)
  abstain                          the system must decline to answer

Expected figures are read from the XBRL facts at scoring time, so they are the companies'
own reported numbers, not values typed by hand. Static answers (acquisitions, executives)
are public facts for 2021-2025; a wrong one shows up as a failure to inspect, not a silent error.
"""
import csv
import re
from dataclasses import dataclass, field

from .. import contradict
from ..answer.selfcheck import amounts
from ..process.entities import DEFAULT_ALIASES
from ..retrieve.xbrl import KIND, short_name
from .silver import number_keys, value_keys

UP = re.compile(r"\b(increas\w*|grew|grow\w*|rose|up|higher|growth|rais\w*)\b", re.I)
DOWN = re.compile(r"\b(decreas\w*|declin\w*|fell|down|lower|drop\w*|reduc\w*|loss widened)\b", re.I)
MORE = re.compile(r"\b(higher|more|larger|greater|exceed\w*|bigger|ahead)\b", re.I)


@dataclass
class Expected:
    kind: str
    available: bool = True
    value: float = None
    metric: str = None
    names: list = field(default_factory=list)
    direction: str = None
    tickers: list = field(default_factory=list)
    note: str = ""


def load(path):
    with open(path, newline="", encoding="utf-8-sig") as f:
        return [r for r in csv.DictReader(f) if r.get("qid")]


def names_for(ticker):
    return [ticker] + DEFAULT_ALIASES.get(ticker, [])


def resolve(spec, factbook, store):
    kind, _, rest = spec.partition(":")
    if kind == "xbrl":
        t, metric, period = rest.split(":")
        f = factbook.get(t, metric, period)
        return Expected("xbrl", f is not None, f["val"] if f else None, metric,
                        note="" if f else f"no XBRL {metric} for {t} {period}")
    if kind == "compare":
        metric, period, tickers = rest.split(":")
        vals = {t: factbook.get(t, metric, period) for t in tickers.split(",")}
        if not all(vals.values()):
            return Expected("compare", False, note="missing XBRL values")
        winner = max(vals, key=lambda t: vals[t]["val"])
        return Expected("compare", True, metric=metric, names=names_for(winner), tickers=list(vals),
                        note=f"higher: {winner}")
    if kind == "change":
        t, metric, p0, p1 = rest.split(":")
        a, b = factbook.get(t, metric, p0), factbook.get(t, metric, p1)
        if not (a and b):
            return Expected("change", False, note="missing XBRL values")
        return Expected("change", True, metric=metric, direction="up" if b["val"] > a["val"] else "down")
    if kind == "text":
        return Expected("text", True, names=rest.split("|"))
    if kind == "keywords":
        return Expected("keywords", True, names=rest.split("|"))
    if kind == "contra":
        ckind, _, filt = rest.partition(":")
        kinds = None if ckind == "any" else [ckind]
        tick = [filt] if filt.isupper() else None
        metric = None if filt.isupper() else (filt or None)
        items = contradict.lookup(store, tick, metric, kinds, limit=50)
        return Expected("contra", True, tickers=sorted({i["ticker"] for i in items}),
                        note=f"{len(items)} matching contradictions")
    if kind == "abstain":
        return Expected("abstain")
    raise ValueError(f"unknown answer spec {spec}")


def _value_in(text, value, metric):
    for v, k in amounts(text):
        if KIND.get(metric) == "eps":
            if k != "pct" and abs(abs(v) - abs(value)) <= 0.011:
                return True
            continue
        if k == "pct":
            continue
        for s in ((1, 1e3, 1e6) if k == "bare" else (1,)):
            if value and abs(abs(v * s) - abs(value)) / abs(value) <= 0.01:
                return True
    return False


def score(answer, exp):
    """(correct 0/1, reason)."""
    text = answer.text if not answer.abstained else ""
    if exp.kind == "abstain":
        return (1, "abstained") if answer.abstained else (0, "answered a question it should have declined")
    if answer.abstained:
        return 0, "abstained"
    if exp.kind == "xbrl":
        return (1, "figure found") if _value_in(text, exp.value, exp.metric) else (0, "figure missing or wrong")
    if exp.kind == "compare":
        named = [n for n in exp.names if re.search(rf"\b{re.escape(n)}\b", text, re.I)]
        if not named:
            return 0, "higher company not named"
        first = min(re.search(rf"\b{re.escape(n)}\b", text, re.I).start() for n in named)
        m = MORE.search(text, first)
        return (1, "higher company named as higher") if m else (0, "no comparison stated")
    if exp.kind == "change":
        up, down = UP.search(text), DOWN.search(text)
        first = min([m for m in (up, down) if m], key=lambda m: m.start(), default=None)
        if not first:
            return 0, "no direction stated"
        said = "up" if first is up else "down"
        return (1, f"direction {said}") if said == exp.direction else (0, f"said {said}, expected {exp.direction}")
    if exp.kind == "text":
        return (1, "name found") if any(n.lower() in text.lower() for n in exp.names) else (0, "name missing")
    if exp.kind == "keywords":
        if answer.verdict == "unsupported":
            return 0, "unsupported"
        return (1, "on topic") if any(k.lower() in text.lower() for k in exp.names) else (0, "off topic")
    if exp.kind == "contra":
        if not exp.tickers:
            return (1, "correctly found none") if re.search(r"\bno contradictions\b", text, re.I) else (0, "claimed one")
        hit = any(re.search(rf"\b{re.escape(n)}\b", text, re.I) for t in exp.tickers for n in names_for(t))
        return (1, "named a company with a contradiction") if hit else (0, "no matching company named")
    return 0, "unknown"


def evidence_hit(answer, exp):
    """Did the evidence (all passages the engine gathered) contain the expected answer? None if not applicable."""
    bodies = [p.header + " " + p.body for p in answer.passages]
    if exp.kind == "xbrl" and exp.value is not None:
        keys = value_keys(exp.value, "eps" if KIND.get(exp.metric) == "eps" else "flow")
        return any(keys & number_keys(b) for b in bodies) if keys else None
    if exp.kind in ("text", "keywords"):
        return any(n.lower() in b.lower() for b in bodies for n in exp.names)
    if exp.kind == "compare":
        return all(any(short_name(t).lower() in b.lower() for b in bodies) for t in exp.tickers)
    return None


ROUTE_OK = {"factual": {"factual"}, "comparative": {"comparative"}, "trend": {"trend"}, "relational": {"relational"},
            "multihop": {"relational", "explanatory"}, "explanatory": {"explanatory"}, "contradiction": {"contradiction"},
            "unanswerable": None}


def route_correct(gold_type, plan_type):
    ok = ROUTE_OK.get(gold_type)
    return None if ok is None else plan_type in ok
