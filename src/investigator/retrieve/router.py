"""The query router (Step 3.4): what kind of question is this, and how should it be answered?

Rules, not a model: there is no labelled training data for question types, and rules are
explainable and testable. Router accuracy is measured on the hand-written questions
(Step 8). Types and strategies:

  factual       one figure: company + metric (+ period)      -> XBRL look-up + hybrid search
  comparative   two or more companies or periods compared    -> one sub-search per company/period
  trend         how a metric changed over time               -> one sub-search per year
  relational    supplier/customer/competitor/acquisition/CEO -> knowledge graph + search
  contradiction disagreeing or restated figures              -> contradiction table + search
  explanatory   why/how/what risks (everything else)         -> hybrid search with section hints + reranking
"""
import re
from dataclasses import dataclass, field

from ..process.entities import METRICS, normalize_company
from .meta import find_periods

EXTRA_METRIC_WORDS = {"sales": "revenue", "net sales": "revenue", "turnover": "revenue", "profit": "net_income",
                      "net profit": "net_income", "earnings": "net_income", "r&d spending": "rd_expense",
                      "r&d expenses": "rd_expense", "eps": "eps_diluted", "diluted eps": "eps_diluted",
                      "cash": "cash", "gross margin": "gross_margin", "operating profit": "operating_income"}
RELATIONS = [
    ("EXECUTIVE_OF", re.compile(r"\b(ceo|cfo|coo|chief \w+ officer|president|executive|chair(?:man|woman)?|"
                                r"founder|who (?:leads|runs|heads))\b", re.I)),
    ("ACQUIRED", re.compile(r"\b(acqui\w*|bought|buy|purchased?|takeover|merg\w*)\b", re.I)),
    ("SUPPLIER_OF", re.compile(r"\b(suppl\w*|foundr\w*|manufactur\w* (?:for|by)|fabricat\w*|vendors?)\b", re.I)),
    ("CUSTOMER_OF", re.compile(r"\b(customers?|clients?|buyers?)\b", re.I)),
    ("COMPETES_WITH", re.compile(r"\b(compet\w*|rivals?)\b", re.I)),
    ("PARTNERS_WITH", re.compile(r"\b(partners?|partnership|collaborat\w*|alliance)\b", re.I)),
]
CONTRADICTION = re.compile(r"\b(contradict\w*|inconsisten\w*|conflict\w*|disagree\w*|restat\w*|discrepan\w*|"
                           r"mismatch\w*)\b", re.I)
COMPARE = re.compile(r"\b(compare[ds]?|comparison|versus|vs\.?|higher|lower|more|less|larger|smaller|bigger|"
                     r"greater|than|which (?:company|one|had|of))\b", re.I)
TREND = re.compile(r"\b(change[ds]?|trend|grow|grew|growth|evolv\w*|over time|declin\w*|increas\w*|decreas\w*|"
                   r"from .* to|since|between)\b", re.I)
EXPLAIN = re.compile(r"\b(why|how does|how do|describe|explain|risks?|factors?|drivers?|drove|impact|strategy)\b", re.I)
ASKS_FOR_ENTITY = re.compile(r"^\s*(who|whom|which|name|list)\b|\bwhat (?:compan|firm|foundr|supplier|customer|"
                             r"competitor|partner)", re.I)
EXPLAIN_STRONG = re.compile(r"\b(what happened|why|describe|explain|risks?|changed? over time)\b", re.I)
SEGMENT = re.compile(r"\b(?:from|of)\s+(?:selling|sales of|the\s+[\w&-]+\s+(?:segment|business|division)|"
                     r"[\w&-]+\s+(?:segment|business|division|products?))\b", re.I)


@dataclass
class Plan:
    question: str
    type: str
    companies: list = field(default_factory=list)
    periods: list = field(default_factory=list)
    metric: str = None
    relation: str = None
    segment_question: bool = False
    reasons: list = field(default_factory=list)

    def describe(self):
        parts = [self.type, f"companies={','.join(self.companies) or '-'}", f"periods={','.join(self.periods) or '-'}"]
        if self.metric:
            parts.append(f"metric={self.metric}")
        if self.relation:
            parts.append(f"relation={self.relation}")
        return "; ".join(parts)


def find_metric(question):
    q = " " + re.sub(r"[^\w&()' -]", " ", question.lower()) + " "
    forms = [(f, m) for m, fs in METRICS.items() for f in fs if m != "headcount"] + list(EXTRA_METRIC_WORDS.items())
    for form, metric in sorted(forms, key=lambda x: -len(x[0])):
        if re.search(r"(?<![\w-])" + re.escape(form) + r"(?![\w-])", q):
            return metric
    return None


def route(question, lexicon):
    companies = lexicon.find(question)
    periods = find_periods(question)
    metric = find_metric(question)
    relation = next((name for name, rx in RELATIONS if rx.search(question)), None)
    plan = Plan(question, "explanatory", companies, periods, metric, relation,
                segment_question=bool(SEGMENT.search(question)))
    if CONTRADICTION.search(question):
        plan.type, plan.reasons = "contradiction", ["contradiction words"]
    elif relation and ASKS_FOR_ENTITY.search(question) and not EXPLAIN_STRONG.search(question):
        plan.type, plan.reasons = "relational", [f"asks for an entity ({relation})"]
    elif metric and (len(companies) >= 2 or (COMPARE.search(question) and len(companies) >= 2)):
        plan.type, plan.reasons = "comparative", ["two companies and a metric"]
    elif metric and (len(periods) >= 2 or (TREND.search(question) and not EXPLAIN.search(question))):
        plan.type, plan.reasons = "trend", ["change over time"]
    elif metric and companies and not EXPLAIN.search(question):
        plan.type, plan.reasons = "factual", ["company and metric"]
    else:
        plan.reasons = ["default"]
    return plan


def mentioned_names(question, names):
    """Which of the given display names occur in the question (normalised, whole words)."""
    q = " " + normalize_company(question) + " "
    return [n for n in names if f" {normalize_company(n)} " in q]
