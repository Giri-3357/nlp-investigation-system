"""The question-answering engine (Steps 3-6): route, gather evidence, draft, self-check, answer or abstain.

  1. route       question type, companies, periods, metric, relation (retrieve/router.py)
  2. scope check a period outside the corpus, or a financial question about a company that is
                 not in the corpus, is answered with an abstention instead of a guess
  3. evidence    XBRL figure (cited to a passage that states it), knowledge-graph triples with their
                 sentences, multi-step search with reranking, known contradictions
  4. draft       templates from verified structured data; extracted sentences for open questions;
                 or the small LLM over numbered evidence (generation mode). The cross-encoder reranker
                 is off by default: on this corpus it lowered accuracy (trained on web search, not
                 filings) and cost about 4 s per question on a laptop CPU (see the Step 7 results).
  5. self-check  numbers, citations, NLI support (answer/selfcheck.py); unsupported sentences are
                 dropped, a failed generation falls back to the verified draft, nothing left = abstain
  6. confidence  from support rate, evidence strength, structured verification and contradictions
"""
import math
import re
import time
from dataclasses import dataclass, field

from .. import contradict
from ..process.entities import COMPANIES_WITHOUT_TICKER, DEFAULT_ALIASES
from ..retrieve.graph import GraphIndex
from ..retrieve.meta import CompanyLexicon
from ..retrieve.multistep import Passage, gather
from ..retrieve.numbers import NumberIndex
from ..retrieve.router import Plan, mentioned_names, route
from ..retrieve.xbrl import METRIC_NAMES, FactBook, format_value, period_text, short_name
from .selfcheck import Claim, check, split_claims

SYSTEM_PROMPT = ("You answer questions about company filings using ONLY the numbered evidence. Cite every sentence "
                 "with the evidence numbers in square brackets, like [1] or [2][3]. Copy figures exactly as they appear "
                 "in the evidence. If the evidence does not contain the answer, reply exactly: INSUFFICIENT EVIDENCE. "
                 "Answer in at most four sentences.")
PREDICATE_TEXT = {"SUPPLIER_OF": "a supplier of", "CUSTOMER_OF": "a customer of", "COMPETES_WITH": "a competitor of",
                  "PARTNERS_WITH": "a partner of", "ACQUIRED": "acquired", "AGREED_TO_ACQUIRE": "agreed to acquire",
                  "EXECUTIVE_OF": "an executive of"}
ROLE_OF = [("ceo", r"\bceo\b|chief executive"), ("cfo", r"\bcfo\b|chief financial"), ("coo", r"\bcoo\b|chief operating"),
           ("chair", r"\bchair"), ("president", r"\bpresident\b")]
FACTOID = re.compile(r"^\s*(who|whom|which|when|where|how much|how many|what (?:was|were|is|are) (?:the )?"
                     r"(?:name|amount|value|ceo|cfo))\b", re.I)
EXPLAIN_Q = re.compile(r"\b(why|how does|how do|how did|describe|explain|risks?|factors?|strategy|happened)\b", re.I)
RELEVANCE_FLOOR = -6.0     # cross-encoder logit below which a sentence is not about the question
OUTSIDE_NAMES = sorted({v for vs in COMPANIES_WITHOUT_TICKER.values() for v in vs} |
                       {a for t, vs in DEFAULT_ALIASES.items() for a in vs}, key=len, reverse=True)


@dataclass
class Answer:
    question: str
    plan: Plan
    text: str
    passages: list = field(default_factory=list)
    claims: list = field(default_factory=list)
    verdict: str = "unsupported"
    support_rate: float = 0.0
    confidence: float = 0.0
    abstained: bool = False
    mode: str = "extractive"
    steps: list = field(default_factory=list)
    contradictions: list = field(default_factory=list)
    seconds: float = 0.0

    def citations(self):
        used = sorted({n for c in self.claims if c.supported for n in c.citations})
        return [(n, self.passages[n - 1]) for n in used if 0 < n <= len(self.passages)]


class AnswerEngine:
    def __init__(self, store, retriever, reranker=None, qa=None, nli=None, llm=None, options=None):
        self.store, self.retriever = store, retriever
        self.reranker, self.qa, self.nli, self.llm = reranker, qa, nli, llm
        self.opt = {"router": True, "multistep": True, "structured": True, "graph": True, "selfcheck": True,
                    "rerank": False, "generate": llm is not None, "method": "hybrid", "k": 6,
                    "nli_context": True}      # NLI premises start with the passage's source (measured in 19_eval_selfcheck.py)
        self.opt.update(options or {})
        self.lexicon = CompanyLexicon(store)
        self.facts = FactBook(store)
        self.numbers = NumberIndex(store)
        self.graph = GraphIndex(store)
        self.corpus_tickers = set(self.lexicon.names.values())

    # ------------------------------------------------------------ entry point
    def ask(self, question):
        t0 = time.perf_counter()
        plan = route(question, self.lexicon) if self.opt["router"] else Plan(question, "explanatory")
        if not self.opt["router"]:
            p = route(question, self.lexicon)
            plan.companies, plan.periods = p.companies, p.periods
        ans = Answer(question, plan, "", steps=[f"route: {plan.describe()} ({', '.join(plan.reasons)})"])
        reason = self.out_of_scope(plan)
        if reason:
            return self._abstain(ans, reason, t0)
        try:
            claims, passages = self.draft(plan, ans)
        except Exception as e:                         # a component failed: answer from search instead
            ans.steps.append(f"draft failed ({type(e).__name__}: {e}); falling back to search")
            claims, passages = self.from_search(plan, ans)
        ans.passages = passages
        if self.opt["generate"] and self.llm is not None and passages:
            claims = self.generate(plan, ans, claims, passages)
        if not claims:
            return self._abstain(ans, "the evidence found does not answer the question", t0)
        if self.opt["selfcheck"]:
            ans.verdict, ans.support_rate = check(claims, passages, self.nli, context=self.opt.get("nli_context", True))
            kept = [c for c in claims if c.supported]
            dropped = len(claims) - len(kept)
            if dropped:
                ans.steps.append(f"self-check: dropped {dropped} unsupported sentence(s)")
            if not kept:
                ans.claims = claims
                return self._abstain(ans, "no sentence of the draft was supported by its evidence", t0)
            claims = kept
        else:
            for c in claims:
                c.supported = True
            ans.verdict, ans.support_rate = "not checked", 1.0
        ans.claims = claims
        ans.text = " ".join(_cite(c) for c in claims)
        ans.contradictions = self.known_contradictions(plan)
        if ans.contradictions:
            ans.text += " Note: " + ans.contradictions[0]["explanation"]
        ans.confidence = self.confidence(ans)
        ans.seconds = time.perf_counter() - t0
        return ans

    def _abstain(self, ans, reason, t0):
        ans.abstained, ans.verdict, ans.confidence = True, "abstained", 0.0
        ans.text = f"I cannot answer this from the filings in the corpus: {reason}."
        ans.steps.append(f"abstain: {reason}")
        ans.seconds = time.perf_counter() - t0
        return ans

    # ------------------------------------------------------------ scope
    def out_of_scope(self, plan):
        """Refuse periods after the corpus ends, and figure questions about years long before it starts
        (a 10-K reports up to three years, and filings describe earlier events, so older years are allowed
        for other questions)."""
        tickers = plan.companies or sorted(self.corpus_tickers)
        years = [y for t in tickers for y in self.facts.years.get(t, ())]
        if years and plan.periods:
            first, last = min(years), max(years)
            for p in plan.periods:
                year = int(re.search(r"(\d{4})", p).group(1))
                limit = last + (0 if p.startswith("FY") else 1)      # fiscal years end early in the next calendar year
                if year > limit or (plan.metric and year < first - 2):
                    return f"{period_text(p) if p.startswith('FY') else year} is outside the period the corpus covers"
        if plan.metric and not plan.companies:
            names = mentioned_names(plan.question, OUTSIDE_NAMES)
            if names:
                return f"{names[0]} is not one of the companies whose filings are in the corpus"
        return None

    # ------------------------------------------------------------ drafting by question type
    def draft(self, plan, ans):
        if plan.type in ("factual", "comparative", "trend") and self.opt["structured"] and plan.metric \
                and not plan.segment_question:
            claims, passages = self.from_facts(plan, ans)
            if claims:
                return claims, passages
        if plan.type == "relational" and self.opt["graph"]:
            claims, passages = self.from_graph(plan, ans)
            if claims:
                return claims, passages
        if plan.type == "contradiction":
            claims, passages = self.from_contradictions(plan, ans)
            if claims:
                return claims, passages
        return self.from_search(plan, ans)

    def _passage(self, chunk_id, passages):
        for i, p in enumerate(passages, 1):
            if p.chunk_id == chunk_id:
                return i
        row = self.store.query("SELECT header, body FROM chunks WHERE chunk_id = ?", (chunk_id,))
        if not row:
            return None
        passages.append(Passage(chunk_id, row[0]["header"], row[0]["body"], step="cited source"))
        return len(passages)

    def _fact_claim(self, ticker, metric, period, passages):
        f = self.facts.get(ticker, metric, period)
        if not f:
            return None, None
        cite = None
        if metric != "gross_margin" and not f["derived"]:
            chunk = self.numbers.best_chunk(ticker, f["val"], metric, f["accn"])
            cite = self._passage(chunk, passages) if chunk else None
        return f, cite

    def from_facts(self, plan, ans):
        passages, claims = [], []
        metric, name = plan.metric, METRIC_NAMES.get(plan.metric, plan.metric)
        if plan.type == "factual":
            t = plan.companies[0]
            period = plan.periods[0] if plan.periods else (f"FY{self.facts.latest_years(t, 1)[0]}"
                                                           if self.facts.latest_years(t, 1) else None)
            f, cite = self._fact_claim(t, metric, period, passages)
            if not f:
                ans.steps.append(f"XBRL: no {metric} for {t} {period}")
                return [], []
            derived = " (derived from the annual figure minus the first three quarters)" if f["derived"] else ""
            text = f"{short_name(t)} reported {name} of {format_value(f['val'], metric)} for {period_text(period)}{derived}."
            claims.append(Claim(text, [cite] if cite else [], "structured", verified=cite is not None or f["derived"]))
            ans.steps.append(f"XBRL: {t} {metric} {period} = {f['val']:,.2f} ({f['form']} filed {f['filed']}); "
                             f"stated in passage [{cite}]" if cite else f"XBRL: {t} {metric} {period} found; no passage states it")
        elif plan.type == "comparative":
            period = plan.periods[0] if plan.periods else None
            vals = []
            for t in plan.companies:
                p = period or (f"FY{self.facts.latest_years(t, 1)[0]}" if self.facts.latest_years(t, 1) else None)
                f, cite = self._fact_claim(t, metric, p, passages)
                if not f:
                    ans.steps.append(f"XBRL: no {metric} for {t} {p}")
                    return [], []
                vals.append((t, f, cite, p))
                claims.append(Claim(f"{short_name(t)} reported {name} of {format_value(f['val'], metric)} for "
                                    f"{period_text(p)}.", [cite] if cite else [], "structured", verified=cite is not None))
            hi = max(vals, key=lambda v: v[1]["val"])
            others = [v for v in vals if v is not hi]
            claims.append(Claim(f"{short_name(hi[0])} had the higher {name} of the companies compared, "
                                f"{format_value(hi[1]['val'], metric)} versus "
                                f"{', '.join(format_value(v[1]['val'], metric) for v in others)}.",
                                [c for _, _, c, _ in vals if c], "structured", verified=all(c for _, _, c, _ in vals)))
            ans.steps.append("XBRL comparison: " + ", ".join(f"{t}={f['val']:,.0f}" for t, f, _, _ in vals))
        else:   # trend
            t = plan.companies[0]
            periods = plan.periods if len(plan.periods) >= 2 else [f"FY{y}" for y in self.facts.latest_years(t, 2)]
            series = []
            for p in periods[:3]:
                f, cite = self._fact_claim(t, metric, p, passages)
                if f:
                    series.append((p, f, cite))
            if len(series) < 2:
                ans.steps.append(f"XBRL: fewer than two periods of {metric} for {t}")
                return [], []
            (p0, f0, c0), (p1, f1, c1) = series[0], series[-1]
            change = (f1["val"] - f0["val"]) / abs(f0["val"]) if f0["val"] else 0.0
            direction = "increased" if change > 0 else "decreased" if change < 0 else "was unchanged"
            claims.append(Claim(f"{short_name(t)}'s {name} {direction} from {format_value(f0['val'], metric)} in "
                                f"{period_text(p0)} to {format_value(f1['val'], metric)} in {period_text(p1)}, a change of "
                                f"{change * 100:+.1f}%.", [c for c in (c0, c1) if c], "structured",
                                verified=bool(c0 and c1), computed=[round(change * 100, 1)]))
            ans.steps.append(f"XBRL trend: {t} {metric} " + ", ".join(f"{p}={f['val']:,.0f}" for p, f, _ in series))
        # add some narrative context from search (not used as claims, but shown and given to the generator)
        g = gather(self.retriever, plan, self.reranker if self.opt["rerank"] else None, self.facts, k=3,
                   method=self.opt["method"], multistep=self.opt["multistep"])
        ans.steps += g.steps
        for p in g.passages:
            if all(p.chunk_id != q.chunk_id for q in passages):
                passages.append(p)
        return claims, passages

    def from_graph(self, plan, ans):
        q, passages, claims = plan.question, [], []
        # chained question: "... of the company that acquired X" / "acquired X and who is that company's CEO"
        m = re.search(r"(?:the )?compan(?:y|ies) (?:that|which) (acquired|bought|supplies|competes with) ([\w .&-]+?)"
                      r"(?:\?|$|,| and )", q, re.I) or \
            re.search(r"\bwhich compan\w* (acquired|bought) ([\w .&-]+?) and who", q, re.I)
        if m:
            pred = "ACQUIRED" if m.group(1).lower() in ("acquired", "bought") else \
                "SUPPLIER_OF" if m.group(1).lower().startswith("suppl") else "COMPETES_WITH"
            targets = self.graph.find_nodes(m.group(2))
            if targets:
                edges = [e for e in self.graph.neighbours(targets[0], pred, "in")]
                if edges:
                    e = edges[0]
                    k = self._passage(e.evidence[0][0], passages) if e.evidence else None
                    claims.append(Claim(f"{e.subject} {PREDICATE_TEXT[pred]} {e.object}.", [k] if k else [], "graph",
                                        verified=bool(k)))
                    ans.steps.append(f"graph hop 1: {e.subject} --{pred}--> {e.object} ({e.filings} filings)")
                    if re.search(r"\b(ceo|cfo|chief|president|who)\b", q[m.end() - 5:] if m.end() < len(q) else q, re.I) \
                            or plan.relation == "EXECUTIVE_OF":
                        more = self._executive_claims(e.subject_key, e.subject, q, passages, ans)
                        claims += more
                    return claims, passages
        nodes = [self.graph.node_for_ticker(t) for t in plan.companies if self.graph.node_for_ticker(t)]
        others = [n for n in self.graph.find_nodes(q) if n not in nodes]
        if plan.relation == "EXECUTIVE_OF":
            for n, t in zip(nodes, plan.companies):
                claims += self._executive_claims(n, short_name(t), q, passages, ans)
            return claims, passages
        pred = plan.relation
        preds = ["ACQUIRED", "AGREED_TO_ACQUIRE"] if pred == "ACQUIRED" else [pred]
        year = next((int(x[2:6]) for x in plan.periods), None) or \
            (int(y) if (y := re.search(r"\b(20\d\d)\b", q)) else None)
        if len(nodes) >= 2 and re.search(r"\bboth\b|\bin common\b|\band\b", q, re.I):
            common = self.graph.common_neighbours(nodes, pred)
            if common:
                key, edges = common[0]
                name = self.graph.other_end(edges[0], nodes[0])[0]
                cites = [self._passage(e.evidence[0][0], passages) for e in edges if e.evidence]
                claims.append(Claim(f"{name} is {PREDICATE_TEXT[pred]} both "
                                    f"{' and '.join(short_name(t) for t in plan.companies[:2])}.", [c for c in cites if c],
                                    "graph", verified=all(cites)))
                ans.steps.append(f"graph intersection on {pred}: {len(common)} common neighbour(s), top {name}")
                return claims, passages
        if not nodes and others:          # "Which company completed the acquisition of VMware?"
            for p in preds:
                edges = self.graph.neighbours(others[0], p, "in", prefer_year=year)
                if edges:
                    e = edges[0]
                    k = self._passage(e.evidence[0][0], passages) if e.evidence else None
                    claims.append(Claim(f"{e.subject} {PREDICATE_TEXT[p]} {e.object}.", [k] if k else [], "graph",
                                        verified=bool(k)))
                    ans.steps.append(f"graph: in-edges of {e.object} on {p}: top {e.subject} ({e.filings} filings)")
                    return claims, passages
        for n, t in zip(nodes, plan.companies):
            edges = [e for p in preds for e in self.graph.neighbours(n, p, prefer_year=year)]
            if year:
                dated = [e for e in edges if any(str(year) in s for _, s in e.evidence)]
                edges = dated or edges
            if pred == "ACQUIRED":
                edges = [e for e in edges if e.subject_key == n] or edges
            if not edges:
                continue
            # co-mention ranking for "... that A acquired was owned by B" style questions
            second = [x for x in self.lexicon.find(q) if x != t]
            if second and pred == "ACQUIRED":
                counts = self.graph.co_mentions([self.graph.other_end(e, n)[0] for e in edges], second[0])
                edges = sorted(edges, key=lambda e: -counts.get(self.graph.other_end(e, n)[0], 0))
                ans.steps.append(f"graph: ranked {len(edges)} acquisitions of {t} by mentions in {second[0]}'s filings")
            for e in edges[:3]:
                k = self._passage(e.evidence[0][0], passages) if e.evidence else None
                status = " (deal pending at the time)" if e.predicate == "AGREED_TO_ACQUIRE" else ""
                claims.append(Claim(f"{e.subject} {PREDICATE_TEXT[e.predicate]} {e.object}{status}, according to "
                                    f"{e.filings} filing{'s' if e.filings != 1 else ''}.", [k] if k else [], "graph",
                                    verified=bool(k)))
            ans.steps.append(f"graph: {len(edges)} {pred} edge(s) for {t}")
        return claims, passages

    def _executive_claims(self, node, company, q, passages, ans):
        role = next((r for r, rx in ROLE_OF if re.search(rx, q, re.I)), None)
        execs = self.graph.executives(node, role)
        if not execs:
            ans.steps.append(f"graph: no executive of {company} with role {role}")
            return []
        e = execs[0]
        k = self._passage(e.evidence[0][0], passages) if e.evidence else None
        ans.steps.append(f"graph: executive of {company} ({role or 'any role'}): {e.subject} ({e.filings} filings)")
        return [Claim(f"{e.subject} is {company}'s {e.qualifier or 'executive'}.", [k] if k else [], "graph",
                      verified=bool(k))]

    def from_contradictions(self, plan, ans):
        kinds = ["text_vs_xbrl"] if re.search(r"\btext\b|\bxbrl\b", plan.question, re.I) else \
            ["xbrl_restatement"] if re.search(r"restat|revis|previously reported", plan.question, re.I) else None
        items = contradict.lookup(self.store, plan.companies or None, plan.metric, kinds, limit=3)
        passages, claims = [], []
        if not items:
            claims.append(Claim("No contradictions of this kind were detected in the corpus for the companies and "
                                "metric asked about.", [], "system", verified=True))
            ans.steps.append("contradictions: none found")
            return claims, passages
        for it in items:
            cites = [self._passage(c, passages) for c in (it["chunk_a"], it["chunk_b"]) if c]
            text = f"{short_name(it['ticker'])}: {it['explanation']}" if it["kind"] != "textual" else \
                f"{short_name(it['ticker'])}: a statement in {it['period_a']} is contradicted in {it['period_b']} " \
                f"({it['label'].replace('_', ' ')})."
            claims.append(Claim(text, [c for c in cites if c], "structured", verified=True,
                                computed=[round(it["rel_diff"] * 100, 1)] if it["rel_diff"] else []))
        ans.steps.append(f"contradictions: {len(items)} found ({', '.join(i['kind'] for i in items)})")
        return claims, passages

    def from_search(self, plan, ans):
        """Short factual questions (who/which/when/how much): an extracted span from the QA model, which can also
        say "no answer". Open questions (why/how/describe/risks): the most relevant sentences, chosen by the
        cross-encoder, because QA models are trained for short answers."""
        g = gather(self.retriever, plan, self.reranker if self.opt["rerank"] else None, self.facts,
                   k=self.opt["k"], method=self.opt["method"], multistep=self.opt["multistep"])
        ans.steps += g.steps
        passages = g.passages
        if not passages:
            return [], []
        claims = []
        factoid = bool(FACTOID.search(plan.question)) and not EXPLAIN_Q.search(plan.question)
        if factoid and self.qa is not None:
            spans = self.qa.answer(plan.question, [p.body for p in passages[:4]])
            good = [x for x in spans if x.margin > 0][:2]
            ans.steps.append(f"QA: {len(spans)} spans, {len(good)} above the no-answer score")
            for x in good:
                claims.append(Claim(_sentence_around(passages[x.passage].body, x.start, x.end), [x.passage + 1], "text"))
            return claims, passages
        candidates = []
        for i, p in enumerate(passages[:4], 1):
            for sent in re.split(r"(?<=[.!?])\s+", p.body):
                if 6 <= len(sent.split()) <= 80:
                    candidates.append((i, sent.strip()))
        if not candidates:
            return [], passages
        reranker = self.reranker if self.opt["rerank"] else None
        if reranker is not None:
            scores = reranker.scores(plan.question, [c[1] for c in candidates])
        else:
            from .selfcheck import content_words
            q = content_words(plan.question)
            scores = [len(q & content_words(c[1])) / max(1, len(q | content_words(c[1]))) for c in candidates]
        order = sorted(range(len(candidates)), key=lambda j: -scores[j])
        if reranker is not None and scores[order[0]] < RELEVANCE_FLOOR:
            ans.steps.append(f"sentence selection: best relevance {scores[order[0]]:.1f} is below {RELEVANCE_FLOOR}")
            return [], passages
        used = set()
        for j in order:
            i, sent = candidates[j]
            if (i, sent) in used or sum(1 for u in used if u[0] == i) >= 2:
                continue
            used.add((i, sent))
            claims.append(Claim(sent, [i], "text"))
            if len(claims) == 3:
                break
        ans.steps.append(f"sentence selection: {len(claims)} of {len(candidates)} sentences "
                         f"({'cross-encoder' if reranker is not None else 'word overlap'})")
        if plan.segment_question:                 # "revenue from selling cars": the segment must be in the evidence
            m = re.search(r"\b(?:from|of)\s+(.+?)(?:\s+in\s+(?:fiscal|the|q\d)|\?|$)", plan.question, re.I)
            from .selfcheck import content_words
            words = content_words(m.group(1)) - {"selling", "sales", "segment", "business", "division", "products"} if m else set()
            if words and not any(words & content_words(c.text) for c in claims):
                ans.steps.append(f"segment check: no evidence mentions {', '.join(sorted(words))}")
                return [], passages
        return claims, passages

    # ------------------------------------------------------------ generation
    def generate(self, plan, ans, draft_claims, passages):
        evidence = "\n\n".join(f"[{i}] {p.header}\n{_focus(p.body, plan.question)}" for i, p in enumerate(passages[:6], 1))
        facts = "\n".join(f"- {c.text} [{','.join(map(str, c.citations))}]" for c in draft_claims
                          if c.kind == "structured")
        user = f"Evidence:\n{evidence}\n\n" + (f"Verified figures:\n{facts}\n\n" if facts else "") + \
            f"Question: {plan.question}\nAnswer:"
        t0 = time.perf_counter()
        text = self.llm.generate(SYSTEM_PROMPT, user)
        ans.mode = "generated"
        ans.steps.append(f"generate: {len(text)} characters in {time.perf_counter() - t0:.1f}s")
        if "INSUFFICIENT EVIDENCE" in text.upper() or not text.strip():
            ans.steps.append("generator: insufficient evidence; keeping the verified draft")
            return draft_claims
        claims = split_claims(text)
        if not self.opt["selfcheck"]:
            return claims
        verdict, rate = check(claims, passages, self.nli, context=self.opt.get("nli_context", True))
        ans.steps.append(f"self-check of generated answer: {verdict} ({rate:.0%} of sentences supported)")
        if verdict == "supported":
            return claims
        if draft_claims:
            ans.steps.append("generated answer not fully supported: using the verified draft instead")
            ans.mode = "generated -> draft"
            return draft_claims
        return [c for c in claims if c.supported]

    # ------------------------------------------------------------ extras
    def known_contradictions(self, plan):
        if not plan.companies or not plan.metric or plan.type == "contradiction":
            return []
        items = contradict.lookup(self.store, plan.companies, plan.metric, ["xbrl_restatement"], limit=3)
        if plan.periods:
            year = re.search(r"\d{4}", plan.periods[0]).group(0)
            items = [i for i in items if f"FY{year}" in (i["period_a"] or "") + (i["period_b"] or "")]
        return [dict(i) for i in items]

    def confidence(self, ans):
        scores = [p.score for p in ans.passages if p.score]
        strength = 1 / (1 + math.exp(-max(scores))) if scores and self.reranker is not None and self.opt["rerank"] else 0.6
        structured = any(c.kind in ("structured", "graph") and c.verified for c in ans.claims)
        conf = ans.support_rate * (0.5 + 0.5 * (1.0 if structured else strength))
        if ans.contradictions:
            conf -= 0.15
        return round(max(0.0, min(1.0, conf)), 2)


def _cite(claim):
    """'... fiscal 2024 [1].' : citations before the final full stop."""
    marks = "".join(f"[{n}]" for n in claim.citations)
    text = claim.text.rstrip()
    if not marks:
        return text
    if text[-1:] in ".!?":
        return f"{text[:-1]} {marks}{text[-1]}"
    return f"{text} {marks}"


def _sentence_around(text, start, end):
    left = max(text.rfind(". ", 0, start), text.rfind("\n", 0, start))
    right_candidates = [i for i in (text.find(". ", end), text.find("\n", end)) if i != -1]
    right = min(right_candidates) if right_candidates else len(text)
    return text[left + 1:right + 1].strip()


def _best_sentence(question, text):
    from .selfcheck import content_words
    q = content_words(question)
    best, score = None, 0
    for s in re.split(r"(?<=[.!?])\s+", text):
        w = content_words(s)
        if 5 <= len(s.split()) <= 80 and w:
            sc = len(q & w) / len(q | w)
            if sc > score:
                best, score = s.strip(), sc
    return best


def _focus(body, question, limit=1200):
    """The part of a passage most related to the question (generator context is short)."""
    if len(body) <= limit:
        return body
    from .selfcheck import content_words
    q = content_words(question)
    best, best_score = 0, -1
    for start in range(0, len(body) - limit + 1, 200):
        sc = len(q & content_words(body[start:start + limit]))
        if sc > best_score:
            best, best_score = start, sc
    return body[best:best + limit]
