"""The five parts of an answer that requirement E asks to keep apart.

  supported facts       claims the self-check accepted, each with its sources
  inferences            conclusions the system drew from verified facts: computed changes,
                        comparisons, "both" from two relations, derived quarters
  conflicting evidence  filings that disagree on what was asked, with how the disagreement is explained
  missing information   what could not be found or verified: claims dropped by the self-check, searches
                        that found nothing, the reason for declining
  uncertainty           how sure the system is and why (confidence, support rate, notes)

The engine already records all of this on the Answer (claims with their checks, computed values,
contradictions, steps, verdict); this module only sorts it for display, so nothing is lost or invented.
"""
import re

INFERENCE = re.compile(r"\b(higher|lower|more than|less than|increased|decreased|rose|fell|grew|declined|"
                       r"both|change[sd]?|compared|derived)\b", re.I)
TREND = re.compile(r"^(?P<who>.+?)'s (?P<what>.+?) (?:increased|decreased|was unchanged) from (?P<a>.+?) in "
                   r"(?P<pa>.+?) to (?P<b>.+?) in (?P<pb>.+?), a change of")
MISSING_STEP = re.compile(r"insufficient|no evidence|not found|none found|no figure|nothing found|no relation|"
                          r"after the corpus|outside the corpus|no passage|abstain|declin", re.I)


def _level(confidence):
    return "high" if confidence >= 0.7 else ("medium" if confidence >= 0.4 else "low")


def sections(answer):
    """{'supported_facts', 'inferences', 'conflicting_evidence', 'missing_information', 'uncertainty'}:
    lists of {'text', 'sources'} (sources = citation numbers)."""
    out = {k: [] for k in ("supported_facts", "inferences", "conflicting_evidence", "missing_information",
                           "uncertainty")}
    is_contradiction = getattr(getattr(answer, "plan", None), "type", "") == "contradiction"
    for c in answer.claims:
        item = {"text": c.text, "sources": list(c.citations)}
        if c.kind == "system":
            out["missing_information"].append(item)
        elif not c.supported:
            out["missing_information"].append({"text": f"Could not be verified, so left out: {c.text}",
                                               "sources": list(c.citations)})
        elif is_contradiction:
            out["conflicting_evidence"].append(item)
        elif c.computed or (c.kind != "text" and INFERENCE.search(c.text)):   # a quoted filing sentence is a fact
            m = TREND.match(c.text)
            if m and len(c.citations) >= 2:              # the two reported figures are facts; the change is inferred
                out["supported_facts"] += [
                    {"text": f"{m['who']}'s {m['what']} was {m['a']} in {m['pa']}.", "sources": [c.citations[0]]},
                    {"text": f"{m['who']}'s {m['what']} was {m['b']} in {m['pb']}.", "sources": [c.citations[1]]}]
            extra = f" (computed: {', '.join(f'{v:g}%' for v in c.computed)})" if c.computed else ""
            out["inferences"].append({"text": c.text + extra, "sources": list(c.citations)})
        else:
            out["supported_facts"].append(item)
    for k in getattr(answer, "contradictions", None) or []:
        text = k.get("explanation") or f"{k.get('ticker')} {k.get('metric')}: {k.get('value_a')} vs {k.get('value_b')}"
        out["conflicting_evidence"].append({"text": text, "sources": []})
    for s in answer.steps:
        s = s.strip()
        if MISSING_STEP.search(s) and not re.search(r"retried", s, re.I):   # a retry that worked is uncertainty
            out["missing_information"].append({"text": s, "sources": []})
    if answer.abstained:
        out["missing_information"].insert(0, {"text": "The system declined: " + answer.text, "sources": []})

    notes = [f"Confidence {answer.confidence:.2f} ({_level(answer.confidence)}); "
             f"{answer.support_rate:.0%} of sentences passed the self-check (verdict: {answer.verdict})."]
    if out["conflicting_evidence"] and not is_contradiction:
        notes.append("The filings disagree on this figure, which lowers the confidence.")
    if any(re.search(r"retried|relaxed|synonym", s, re.I) for s in answer.steps):
        notes.append("The first search was not enough; the answer comes from a second, broader search.")
    if any(re.search(r"period=soft|soft period|no period", s, re.I) for s in answer.steps):
        notes.append("The period was matched loosely, so a passage from a nearby period may have been used.")
    if answer.mode == "generated":
        notes.append("Worded by the language model; every sentence was still checked against its sources.")
    out["uncertainty"] = [{"text": n, "sources": []} for n in notes]
    for key, items in out.items():                      # the same note can come from several search steps
        seen, unique = set(), []
        for it in items:
            if it["text"] not in seen:
                seen.add(it["text"])
                unique.append(it)
        out[key] = unique
    return out


TITLES = {"supported_facts": "Supported facts", "inferences": "Inferences", "conflicting_evidence": "Conflicting evidence",
          "missing_information": "Missing information", "uncertainty": "Uncertainty"}


def as_text(answer, width=None):
    """The five sections as plain text lines (for the command line)."""
    lines = []
    for key, items in sections(answer).items():
        lines.append(f"  {TITLES[key]}:")
        if not items:
            lines.append("    - none")
        for it in items:
            src = " " + "".join(f"[{n}]" for n in it["sources"]) if it["sources"] else ""
            lines.append(f"    - {it['text']}{src}")
    return lines
