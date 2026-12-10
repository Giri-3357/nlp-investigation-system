"""Multi-step retrieval (requirement D): one question becomes the searches it needs.

  comparative  "NVIDIA or AMD, higher revenue in fiscal 2024?" -> one search per company
  trend        "How did Intel's net income change from 2022 to 2023?" -> one search per year
  others       one search, reranked

After the first round a sufficiency check looks at what came back: for a figure question,
does each sub-search have a passage with a number next to the metric? If not, the search is
repeated once with the metric's other names ("net sales" for revenue) and without the period
preference. Every step is recorded, so the answer can show how its evidence was found.
"""
import re
from dataclasses import dataclass, field

from ..process.entities import METRICS
from .xbrl import METRIC_NAMES, period_text, short_name

NUMBER_NEAR = r"(?:\$\s?\d|\d[\d,.]*\s*(?:%|percent|million|billion))"


@dataclass
class Passage:
    chunk_id: str
    header: str
    body: str
    score: float = 0.0
    step: str = ""

    def text(self, limit=None):
        return self.body if limit is None else self.body[:limit]


@dataclass
class Gathered:
    passages: list = field(default_factory=list)
    steps: list = field(default_factory=list)


def sub_queries(plan, factbook=None):
    """[(label, query, companies, periods)] for the plan."""
    metric_words = METRIC_NAMES.get(plan.metric, plan.metric or "")
    if plan.type == "comparative" and len(plan.companies) >= 2:
        periods = plan.periods or []
        return [(t, f"{short_name(t)} {metric_words} {period_text(periods[0]) if periods else ''}".strip(), [t],
                 periods[:1]) for t in plan.companies]
    if plan.type == "trend" and plan.companies:
        t = plan.companies[0]
        periods = plan.periods
        if len(periods) < 2 and factbook is not None:
            periods = [f"FY{y}" for y in factbook.latest_years(t, 3)]
        return [(p, f"{short_name(t)} {metric_words} {period_text(p)}", [t], [p]) for p in periods] or \
            [(t, plan.question, [t], [])]
    return [("main", plan.question, plan.companies, plan.periods)]


def _rerank(reranker, query, passages, keep):
    if reranker is None or not passages:
        return passages[:keep]
    scores = reranker.scores(query, [p.header + "\n" + p.body[:1500] for p in passages])
    for p, s in zip(passages, scores):
        p.score = float(s)
    return sorted(passages, key=lambda p: -p.score)[:keep]


def _search(retriever, query, method, period, k):
    out = retriever.search(query, k=k, method=method, company="hard", period=period)
    return [Passage(r.chunk_id, r.header, r.body, r.score) for r in out.results], out.info


def sufficient(passages, metric):
    if not metric:
        return bool(passages)
    words = "|".join(re.escape(f) for f in METRICS.get(metric, []) + [METRIC_NAMES.get(metric, metric)])
    rx = re.compile(rf"(?:{words})[^.]{{0,120}}{NUMBER_NEAR}|{NUMBER_NEAR}[^.]{{0,60}}(?:{words})", re.I)
    return any(rx.search(p.body) for p in passages)


def gather(retriever, plan, reranker=None, factbook=None, k=6, pool=20, method="hybrid", multistep=True):
    """Evidence passages for a plan, with the search steps taken."""
    if retriever.dense is None and method != "bm25":
        method = "bm25"
    g = Gathered()
    subs = sub_queries(plan, factbook) if multistep else [("main", plan.question, plan.companies, plan.periods)]
    per_sub = max(2, k // len(subs)) if len(subs) > 1 else k
    seen = set()
    for label, query, _, _ in subs:
        found, info = _search(retriever, query, method, "soft", pool)
        kept = _rerank(reranker, query, found, per_sub)
        g.steps.append(f"search [{label}] '{query}' -> {len(found)} candidates, kept {len(kept)} "
                       f"({info.describe()})")
        if multistep and plan.metric and plan.type in ("factual", "comparative", "trend") and not sufficient(kept, plan.metric):
            synonyms = " ".join(METRICS.get(plan.metric, [])[:4])
            retry_q = f"{query} {synonyms}"
            found2, _ = _search(retriever, retry_q, method, "none", pool)
            kept = _rerank(reranker, query, found2 + kept, per_sub)
            g.steps.append(f"  insufficient (no figure near '{plan.metric}'): retried with synonyms, no period "
                           f"preference -> kept {len(kept)}")
        for p in kept:
            if p.chunk_id not in seen:
                seen.add(p.chunk_id)
                p.step = label
                g.passages.append(p)
    return g
