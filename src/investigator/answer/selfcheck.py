"""Self-evaluation of an answer before it is shown (Step 6, requirement F).

Every sentence of an answer is a claim. A claim is checked against the passages it cites:

  numbers  every amount and percentage in the claim must be found in the cited evidence
           (allowing rounding and table units: "$60.9 billion" matches "$60,922" in a table in millions)
  support  a claim copied word for word from a cited passage is supported (a quotation);
           otherwise an NLI model must judge it entailed by the best-matching two-sentence window
           of a cited passage. NLI models are trained on short premises and answer "neutral" for
           whole 300-word passages, so the premise is cut to the relevant sentences (as in SummaC).
           Fallback without the model: 60% of the claim's content words appear in the passage.
  citation every [n] must point to a passage that exists

Claims built from verified structured data (an XBRL figure found in the cited text, or a
knowledge-graph triple with its evidence sentence) are checked on numbers and citations only;
NLI on table rows and template sentences is unreliable.

Verdict: supported (all claims pass), partial, unsupported. The answer engine then drops
unsupported claims, regenerates once, or abstains.
"""
import re
from dataclasses import dataclass, field

from ..retrieve.text import STOPWORDS

CITE = re.compile(r"\[(\d+)\]")
AMOUNT = re.compile(r"(\(?-?\$?\s?(\d{1,3}(?:,\d{3})+|\d+)(\.\d+)?\)?)\s*(%|percent|thousand|million|billion|trillion)?",
                    re.I)
SCALE = {"thousand": 1e3, "million": 1e6, "billion": 1e9, "trillion": 1e12}


@dataclass
class Claim:
    text: str
    citations: list = field(default_factory=list)
    kind: str = "text"                  # text | generated | structured | graph | system
    verified: bool = False
    checks: dict = field(default_factory=dict)
    supported: bool = None
    computed: list = field(default_factory=list)   # values computed from verified figures (e.g. a % change)


def split_claims(answer):
    """Sentences of a generated answer with their [n] citations."""
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"(])", answer.strip())
    out = []
    for p in parts:
        p = p.strip()
        if len(p) < 3:
            continue
        cites = [int(c) for c in CITE.findall(p)]
        out.append(Claim(re.sub(r"\s+([.,;:!?])", r"\1", CITE.sub("", p)).strip(), cites, "generated"))
    return out


def amounts(text):
    """[(value, kind)]: 'pct'; 'unit' (had a scale word: $60.9 billion); 'dollar' ($ but no scale word: a table
    cell such as $60,922, whose unit is in the table heading); 'bare'. Years and small counts are skipped."""
    out = []
    for m in AMOUNT.finditer(text):
        raw, whole, dec, unit = m.group(1), m.group(2), m.group(3) or "", (m.group(4) or "").lower()
        v = float(whole.replace(",", "") + dec)
        if raw.strip().startswith("(") or "-" in raw:
            v = -v
        if unit in ("%", "percent"):
            out.append((v, "pct"))
        elif unit in SCALE:
            out.append((v * SCALE[unit], "unit"))
        elif "$" in raw:
            out.append((v, "dollar"))
        else:
            if not dec and "," not in whole and (len(whole) <= 2 or 1990 <= v <= 2035):
                continue                                  # small counts and years are not amounts
            out.append((v, "bare"))
    return out


def number_supported(claim_text, evidence_texts, tolerance=0.006, computed=()):
    """(ok, unmatched values). An evidence number without a scale word may be in thousands or millions
    (table units). `computed` values (derived by the system from verified figures) are accepted as they are."""
    ev = [a for t in evidence_texts for a in amounts(t)]
    missing = []
    for v, kind in amounts(claim_text):
        if kind == "bare" and abs(v) < 100:
            continue
        if any(abs(abs(v) - abs(c)) <= 0.051 for c in computed):
            continue
        ok = False
        for e, ekind in ev:
            if (kind == "pct") != (ekind == "pct"):
                continue
            scales = (1, 1e3, 1e6) if ekind in ("bare", "dollar") else (1,)
            for s in scales:
                ref = e * s
                if ref and abs(abs(v) - abs(ref)) / abs(ref) <= tolerance:
                    ok = True
                    break
            if ok:
                break
        if not ok:
            missing.append(v)
    return not missing, missing


def _norm(text):
    return re.sub(r"\s+", " ", CITE.sub("", text)).strip().lower().rstrip(".")


def quoted(claim, passage, min_chars=20):
    """Is the claim a word-for-word quotation of the passage?"""
    c = _norm(claim)
    return len(c) >= min_chars and c in _norm(passage)


def windows(passage, claim, n=2, size=2):
    """The `n` windows of `size` consecutive sentences of a passage that share most words with the claim."""
    sents = [x.strip() for x in re.split(r"(?<=[.!?])\s+|\n+", passage) if x.strip()]
    if len(sents) <= size:
        return [" ".join(sents)] if sents else []
    cw = content_words(claim)
    wins = [" ".join(sents[i:i + size]) for i in range(len(sents) - size + 1)]
    return sorted(wins, key=lambda w: -len(cw & content_words(w)))[:n]


ORDINAL = {"1": "first", "2": "second", "3": "third", "4": "fourth"}


def source_context(header):
    """A short lead-in naming the source of a passage, from its citation header:
    '[NVIDIA CORP | 10-K | FY2024 | Part II Item 7]' -> "In Nvidia Corp's 10-K for fiscal 2024:".
    A filing sentence such as "Revenue for fiscal 2024 was $60.9 billion" does not name the company;
    without this lead-in an NLI model cannot tell that it supports "NVIDIA's revenue was ..."."""
    parts = [p.strip() for p in (header or "").strip().strip("[]").split("|")]
    if not parts or not parts[0]:
        return ""
    company = " ".join(w.title() if len(w) > 3 or w in ("INC", "CO") else w for w in parts[0].split())
    form = parts[1] if len(parts) > 1 else ""
    period = parts[2] if len(parts) > 2 else ""
    m = re.match(r"(?:Q([1-4]) )?FY(\d{4})$", period)
    if m:
        period = f"the {ORDINAL[m.group(1)]} quarter of fiscal {m.group(2)}" if m.group(1) else f"fiscal {m.group(2)}"
    elif not re.search(r"\d{4}", period):
        period = ""
    return f"In {company}'s {form}" + (f" for {period}" if period else "") + ":"


def content_words(text):
    return {w for w in re.findall(r"[a-z0-9][a-z0-9&.-]*", text.lower()) if w not in STOPWORDS and len(w) > 2}


def lexical_support(claim, passage, threshold=0.6):
    words = content_words(claim)
    return bool(words) and len(words & content_words(passage)) / len(words) >= threshold


def check(claims, passages, nli=None, entail=0.5, context=False):
    """Fill claim.checks / claim.supported; returns (verdict, support_rate).
    context=True puts the passage's source (company, form, period) in front of each NLI premise."""
    texts = {i + 1: p.header + "\n" + p.body for i, p in enumerate(passages)}
    todo = []
    for c in claims:
        if c.kind == "system":
            c.supported, c.checks = True, {"note": "statement about the search itself"}
            continue
        bad = [n for n in c.citations if n not in texts]
        cited = [texts[n] for n in c.citations if n in texts] or list(texts.values())
        num_ok, missing = number_supported(c.text, cited, computed=c.computed)
        c.checks = {"citations_valid": not bad, "numbers_found": num_ok, "missing_numbers": missing[:3]}
        if bad or not num_ok:
            c.supported = False
            continue
        if c.kind in ("structured", "graph") and c.verified:
            c.supported = True
            c.checks["support"] = "verified structured source"
            continue
        if any(quoted(c.text, t) for t in cited):
            c.supported = True
            c.checks["support"] = "quoted word for word from the cited passage"
            continue
        if nli is None:
            c.supported = any(lexical_support(c.text, t) for t in cited)
            c.checks["support"] = "lexical overlap (no NLI model)"
            continue
        todo.append((c, cited))
    if todo:
        pairs, owners = [], []
        for c, cited in todo:
            for t in cited[:3]:
                if context:
                    header, _, body = t.partition("\n")
                    lead = source_context(header)
                    premises = [(lead + " " + w).strip() for w in windows(body, c.text)]
                else:
                    premises = windows(t, c.text)
                for w in premises:
                    pairs.append((w, c.text))
                    owners.append(c)
        probs = nli.probabilities(pairs)
        best = {}
        for c, p in zip(owners, probs):
            if id(c) not in best or p["entailment"] > best[id(c)]["entailment"]:
                best[id(c)] = p
        for c, _ in todo:
            p = best[id(c)]
            c.supported = p["entailment"] >= entail and p["contradiction"] < 0.5
            c.checks["nli_entailment"] = round(p["entailment"], 3)
            c.checks["nli_contradiction"] = round(p["contradiction"], 3)
    n = [c for c in claims if c.kind != "system"]
    rate = sum(1 for c in n if c.supported) / len(n) if n else (1.0 if claims else 0.0)
    verdict = "supported" if rate == 1.0 and claims else ("partial" if rate > 0 else "unsupported")
    return verdict, rate
