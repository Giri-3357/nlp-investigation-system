"""Tokenisation for lexical retrieval (Step 3.1).

Decisions, each one testable as an ablation in scripts/11_eval_retrieval.py:
  * Period words are rewritten to one canonical token in documents AND queries, so that
    "fiscal 2024", "fiscal year 2024", "FY24" and the chunk header's "FY2024" all become
    `fy2024`, and "fourth quarter" becomes `q4`. Without this, BM25 cannot match the
    header's period label to how people ask.
  * Numbers lose their thousands separators ("60,922" -> 60922) so a figure is one token.
  * Stop words are removed and plurals are folded ("revenues" -> "revenue"). A full stemmer
    (Porter) also conflates words that differ in meaning here ("operations"/"operating").
"""
import re

STOPWORDS = frozenset("""
a about above after again against all am an and any are as at be because been before being below between
both but by can could did do does doing down during each few for from further had has have having he her
here hers herself him himself his how i if in into is it its itself just me more most my myself no nor not
of off on once only or other our ours ourselves out over own same she should so some such than that the
their theirs them themselves then there these they this those through to too under until up very was we
were what when where which while who whom why will with would you your yours yourself yourselves
""".split())

_ORD = {"first": "q1", "second": "q2", "third": "q3", "fourth": "q4", "1st": "q1", "2nd": "q2", "3rd": "q3",
        "4th": "q4"}
_PERIOD_RULES = [
    (re.compile(r"\bfiscal(?:\s+years?)?\s+'?(\d{4})\b", re.I), lambda m: f" fy{m[1]} "),
    (re.compile(r"\bfiscal(?:\s+years?)?\s+'(\d{2})\b", re.I), lambda m: f" fy20{m[1]} "),
    (re.compile(r"\bFY\s*'?(\d{4})\b", re.I), lambda m: f" fy{m[1]} "),
    (re.compile(r"\bFY\s*'?(\d{2})\b", re.I), lambda m: f" fy20{m[1]} "),
    (re.compile(r"\b(first|second|third|fourth|1st|2nd|3rd|4th)[\s-]+(?:fiscal\s+)?quarter\b", re.I),
     lambda m: f" {_ORD[m[1].lower()]} "),
]
_THOUSANDS = re.compile(r"(?<=\d),(?=\d{3}\b)")
_TOKEN = re.compile(r"[a-z0-9]+(?:[.&'-][a-z0-9]+)*")


def normalise_periods(text):
    for rx, fn in _PERIOD_RULES:
        text = rx.sub(fn, text)
    return text


def fold_plural(token):
    if len(token) <= 3 or not token.isalpha():
        return token
    if token.endswith("ies") and len(token) > 4:
        return token[:-3] + "y"
    if token.endswith(("sses", "xes", "ches", "shes")):
        return token[:-2]
    if token.endswith("s") and not token.endswith(("ss", "us", "is", "ics")):
        return token[:-1]
    return token


class Tokenizer:
    def __init__(self, stopwords=True, fold_plurals=True, periods=True):
        self.stopwords = STOPWORDS if stopwords else frozenset()
        self.fold_plurals, self.periods = fold_plurals, periods

    def __call__(self, text):
        if self.periods:
            text = normalise_periods(text)
        text = _THOUSANDS.sub("", text.lower().replace("’", "'"))
        out = []
        for tok in _TOKEN.findall(text):
            tok = tok.strip("'")
            if tok.endswith("'s"):
                tok = tok[:-2]
            if not tok or tok in self.stopwords:
                continue
            out.append(fold_plural(tok) if self.fold_plurals else tok)
        return out

    def config(self):
        return {"stopwords": bool(self.stopwords), "fold_plurals": self.fold_plurals, "periods": self.periods}
