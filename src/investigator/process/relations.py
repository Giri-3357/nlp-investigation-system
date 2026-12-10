"""Step 2.5 (part 2): relation extraction with sentence-level patterns, and a knowledge graph.

Relations are typed triples with their evidence sentence and chunk id:

  REPORTS(filer, metric, value, unit, period, basis)   "Revenue for fiscal 2024 was $60.9 billion"
  CUSTOMER_OF(org, filer)       "Dell accounted for 14% of our revenue"
  SUPPLIER_OF(org, filer)       "TSMC manufactures our GPUs" / "we rely on foundries such as ..."
  COMPETES_WITH(filer, org)     "we compete with AMD and Intel"
  ACQUIRED(acquirer, org)       "we completed the acquisition of Mellanox"; AGREED_TO_ACQUIRE if pending
  PARTNERS_WITH(filer, org)     "our partnership with Microsoft"
  EXECUTIVE_OF(person, filer)   "Jensen Huang, our President and Chief Executive Officer"

Why patterns and not a trained model here: they are precise, explainable and need no
labelled data. Their weakness is recall (paraphrases are missed); the precision of each
pattern is measured on a hand-labelled sample (scripts/08_score_labels.py), and a trained
relation classifier can be compared against these patterns as a baseline in Step 4.
"""
import re

from ..ingest.chunker import _BOUNDARY, ABBREVIATIONS
from .entities import normalize_company

CHANGE_OF = re.compile(r"\b(increase|decrease|decline|growth|change|rise|drop|reduction)\s+of\s*(?:approximately\s+)?$", re.I)
LEVEL_END = re.compile(r"\b(to|was|were|is|are|at|of|totaled|totalled|reached|approximately|about)\s*$", re.I)
CHANGE_END = re.compile(r"\b(by|up|down|increased|decreased|grew|rose|fell|declined)\s*(?:approximately\s+)?$", re.I)
NON_COMPANY = re.compile(r"\b(government|department|commission|agency|administration|bureau|ministry|congress|senate|"
                         r"court|board|committee|council|university|institute|association|nasdaq|nyse|sec|fasb|"
                         r"gaap|irs|treasury|federal|reserve|act|item|form|note|part|exhibit|annual report|"
                         r"proxy|bis|ofac|european union|world health|ec|ftc|doj|mofcom|samr|kftc|authority|"
                         r"regulators?|customs|tax|republic)\b", re.I)
# Unknown acronyms are usually business units or programmes: CCG, CSG, ISG, DCAI, "IDM 2.0"
SEGMENT_LIKE = re.compile(r"[A-Z]{2,5}(?:[\s-]?\d+(?:\.\d+)?)?")
# Acquisitions: the acquired company must follow the cue closely ("the acquisition of Xilinx").
ACQ_CUE = re.compile(r"\b(acquisitions? of|acquired|acquire|acquiring|merger with|merged with)\b", re.I)
ACQ_PENDING = re.compile(r"\b(agreement to acquire|agreed to acquire|pending|proposed|intends? to acquire|"
                         r"plans? to acquire|expected to (?:close|be completed)|subject to (?:regulatory|customary))\b", re.I)
ACQ_FAILED = re.compile(r"\b(terminat\w*|abandon\w*|did not (?:complete|close)|not consummated|unable to complete)\b", re.I)
ACQ_BLOCK = re.compile(r"\b(from|with|to|for|through|licen[cs]es?|rights|customers|talent|employees)\b", re.I)
FIRST_PERSON = re.compile(r"\b(we|our|us|the company)\b", re.I)

# Other company relations: (predicate, cue, direction, window). window=None: anywhere in the sentence
# (precise cues); otherwise the company must be within that many characters of the cue.
COMPANY_PATTERNS = [   # order = priority when a sentence matches several
    ("CUSTOMER_OF", re.compile(r"\bcustomers?\b.*\b(accounted for|% of (?:our )?(?:total )?(?:net )?(?:revenue|sales))"
                               r"|\b(accounted for|represented)\b.*%.*\b(revenue|sales)\b", re.I), "org->filer", None),
    ("SUPPLIER_OF", re.compile(r"\b(suppliers?|foundr(?:y|ies)|contract manufacturers?|manufactur\w* (?:by|for)|"
                               r"wafers?|sole source|single source)\b"
                               r"|\b(?:purchas|buy|bought|sourc|procur)\w*\b[^.;]{0,60}\bfrom\b", re.I), "org->filer", 120),
    ("COMPETES_WITH", re.compile(r"\b(compet(?:e|es|ing)\s+(?:with|against)|competitors?\b|competition\s+from)", re.I),
     "filer->org", None),
    ("PARTNERS_WITH", re.compile(r"\b(partners?|partnership|collaborat\w*|alliance|joint venture)\b", re.I),
     "filer->org", 120),
]
ROLE = re.compile(r"\b(chief executive officer|ceo|chief financial officer|cfo|chief operating officer|coo|"
                  r"chief technology officer|cto|president|chair(?:man|woman|person)?|executive vice president|"
                  r"senior vice president|general counsel|chief accounting officer|chief legal officer)\b", re.I)
HEADCOUNT = re.compile(r"\b(?:approximately|about|nearly|over|more than)?\s*(\d{1,3}(?:,\d{3})+|\d{3,})\s+"
                       r"(?:full-time\s+|regular\s+)?employees\b", re.I)
ANONYMOUS = re.compile(r"^(?:customer|distributor|partner|supplier|direct customer|indirect customer)\s+[A-Z0-9]{1,2}$", re.I)
HEADER_PERIOD = re.compile(r"\|\s*((?:Q[1-4] )?FY\d{4})\s*\|")


def sentence_spans(text):
    """[(start, end, sentence)] with exact offsets into text (same boundary rules as the chunker)."""
    spans, start = [], 0
    for m in list(_BOUNDARY.finditer(text)) + [None]:
        end = m.start() if m else len(text)
        piece = text[start:end]
        if piece.strip():
            last_word = piece.split()[-1].rstrip(".").lower()
            if m and (last_word in ABBREVIATIONS or re.fullmatch(r"[a-z]", last_word)):
                continue                                   # "Inc. Something": not a boundary
            lead = len(piece) - len(piece.lstrip())
            spans.append((start + lead, end, text[start + lead:end].rstrip()))
        start = m.end() if m else len(text)
    return spans


def header_period(header):
    m = HEADER_PERIOD.search(header or "")
    if not m:
        return None
    p = m.group(1)
    return f"{p.split()[1]}-{p.split()[0]}" if " " in p else p      # "Q1 FY2026" -> FY2026-Q1


def extract_relations(text, mentions, filer_name, filer_cik, header=""):
    """All relations found in one chunk. mentions: output of entities.extract_mentions."""
    relations = []
    context = header_period(header)
    for s, e, sent in sentence_spans(text):
        inside = [m for m in mentions if m["start"] >= s and m["end"] <= e]
        relations += _reports(sent, s, inside, filer_name, filer_cik, context)
        relations += _company_relations(sent, s, inside, filer_name, filer_cik, context)
        relations += _executives(sent, s, inside, filer_name, filer_cik, context)
    return relations


def value_kind(before):
    """Is the number after this text a level ("was $5.2 billion") or a change ("up 12%")?"""
    tail = before[-60:]
    if CHANGE_OF.search(tail):
        return "change"
    if LEVEL_END.search(tail):
        return "level"
    if CHANGE_END.search(tail):
        return "change"
    return "level"


def _base(subject, subject_cik, predicate, obj, obj_cik, sentence, method, context, **kw):
    row = {"subject": subject, "subject_cik": subject_cik, "predicate": predicate, "object": obj,
           "object_cik": obj_cik, "value": None, "unit": None, "value_kind": None, "period": None,
           "context_period": context, "basis": None, "qualifier": None, "sentence": sentence[:1000],
           "method": method}
    row.update(kw)
    return row


def _reports(sent, offset, inside, filer, filer_cik, context):
    out = []
    metrics = [m for m in inside if m["label"] == "METRIC"]
    values = [m for m in inside if m["label"] in ("MONEY", "PERCENT") and m["norm"] not in (None, "None")]
    periods = [m for m in inside if m["label"] == "PERIOD" and m["norm"]]
    basis = "non-GAAP" if re.search(r"non-gaap", sent, re.I) else ("GAAP" if re.search(r"\bgaap\b", sent, re.I) else None)
    used = set()
    for metric in metrics:
        if metric["norm"] == "headcount":
            continue
        after = [v for v in values if v["start"] >= metric["end"] and v["start"] - metric["end"] <= 120
                 and id(v) not in used]
        if not after:
            continue
        v = min(after, key=lambda x: x["start"])
        used.add(id(v))
        kind = value_kind(sent[: v["start"] - offset])
        unit = "USD" if v["label"] == "MONEY" else "ratio"
        period = min(periods, key=lambda p: abs(p["start"] - metric["start"]))["norm"] if periods else None
        out.append(_base(filer, filer_cik, "REPORTS", metric["norm"], None, sent, "pattern:reports", context,
                         value=float(v["norm"]), unit=unit, value_kind=kind, period=period, basis=basis))
    for m in HEADCOUNT.finditer(sent):
        period = periods[0]["norm"] if periods else None
        out.append(_base(filer, filer_cik, "REPORTS", "headcount", None, sent, "pattern:headcount", context,
                         value=float(m.group(1).replace(",", "")), unit="employees", value_kind="level",
                         period=period, basis=None))
    return out


def is_company_candidate(org, filer_cik, filer_key):
    if org.get("cik"):
        return org["cik"] != filer_cik
    name = org["text"]
    if org.get("source", "model") == "model" and SEGMENT_LIKE.fullmatch(name):
        return False
    return (len(name) > 2 and not NON_COMPANY.search(name) and any(c.isupper() for c in name)
            and normalize_company(name) != filer_key)


def _name(org, filer):
    if ANONYMOUS.match(org["text"]):          # "Customer A" of NVIDIA is not "Customer A" of AMD
        return f"{org['text']} ({filer})"
    return org["norm"] or org["text"]


def _acquisitions(sent, offset, orgs, filer, filer_cik, context):
    """Who acquired whom. The acquirer is the filer when the sentence speaks in the first person or
    names no other company before the cue; otherwise the closest company before the cue
    ("Broadcom completed its acquisition of VMware" in a Dell filing is not a Dell acquisition).
    Terminated deals are skipped; pending ones become AGREED_TO_ACQUIRE."""
    if ACQ_FAILED.search(sent):
        return []
    predicate = "AGREED_TO_ACQUIRE" if ACQ_PENDING.search(sent) else "ACQUIRED"
    out, seen = [], set()
    for cue in ACQ_CUE.finditer(sent):
        c0, c1 = cue.start() + offset, cue.end() + offset
        passive = re.match(r"\s+by\b", sent[cue.end():])
        if passive:                                         # "Maxim was acquired by Analog Devices"
            after = [o for o in orgs if o["start"] >= c1 and o["start"] - c1 <= 40]
            before = [o for o in orgs if o["end"] <= c0 and c0 - o["end"] <= 80]
            if not after or not before:
                continue
            acquirer, target = min(after, key=lambda o: o["start"]), max(before, key=lambda o: o["end"])
            subject, subject_cik = _name(acquirer, filer), acquirer.get("cik")
        else:
            after = [o for o in orgs if o["start"] >= c1 and o["start"] - c1 <= 80
                     and not ACQ_BLOCK.search(sent[cue.end():o["start"] - offset])]
            if not after:
                continue
            target = min(after, key=lambda o: o["start"])
            pre = sent[:cue.start()]
            before = [o for o in orgs if o["end"] <= c0]
            if FIRST_PERSON.search(pre) or not before:
                subject, subject_cik = filer, filer_cik
            else:
                acquirer = max(before, key=lambda o: o["end"])
                subject, subject_cik = _name(acquirer, filer), acquirer.get("cik")
        obj = _name(target, filer)
        key = (subject, obj)
        if obj == subject or key in seen:
            continue
        seen.add(key)
        out.append(_base(subject, subject_cik, predicate, obj, target.get("cik"), sent,
                         f"pattern:{predicate.lower()}", context))
    return out


def _company_relations(sent, offset, inside, filer, filer_cik, context):
    filer_key = normalize_company(filer or "")
    orgs = [m for m in inside if m["label"] == "ORG" and is_company_candidate(m, filer_cik, filer_key)]
    if not orgs:
        return []
    acquisitions = _acquisitions(sent, offset, orgs, filer, filer_cik, context)
    if acquisitions:
        return acquisitions
    for predicate, rx, direction, window in COMPANY_PATTERNS:
        cues = list(rx.finditer(sent))
        if not cues:
            continue
        near = orgs if window is None else [
            o for o in orgs if any(o["start"] - offset - c.end() <= window and c.start() - (o["end"] - offset) <= window
                                   for c in cues)]
        if not near:
            continue
        share = None
        if predicate == "CUSTOMER_OF":
            pct = [m for m in inside if m["label"] == "PERCENT" and m["norm"] not in (None, "None")]
            share = float(pct[0]["norm"]) if len(pct) == 1 else None    # ambiguous with several numbers
        out, seen = [], set()
        for org in near:
            name, cik = _name(org, filer), org.get("cik")
            key = cik or name.lower()
            if key in seen:
                continue
            seen.add(key)
            extra = {"value": share, "unit": "share_of_revenue"} if share is not None and len(near) == 1 else {}
            if direction == "filer->org":
                out.append(_base(filer, filer_cik, predicate, name, cik, sent, f"pattern:{predicate.lower()}",
                                 context, **extra))
            else:
                out.append(_base(name, cik, predicate, filer, filer_cik, sent, f"pattern:{predicate.lower()}",
                                 context, **extra))
        return out
    return []


def _executives(sent, offset, inside, filer, filer_cik, context):
    """Each role is attached to the closest person BEFORE it ("Jensen Huang, our President and CEO"),
    or else the person right after it ("President and CEO Jensen Huang said")."""
    people = [m for m in inside if m["label"] == "PERSON" and len(m["text"].split()) >= 2]
    if not people:
        return []
    roles = {}
    for role in ROLE.finditer(sent):
        r0, r1 = role.start() + offset, role.end() + offset
        before = [p for p in people if p["end"] <= r0 and r0 - p["end"] <= 80]
        after = [p for p in people if p["start"] >= r1 and p["start"] - r1 <= 40]
        person = max(before, key=lambda p: p["end"]) if before else (min(after, key=lambda p: p["start"]) if after else None)
        if person:
            found = roles.setdefault(person["text"], [])
            if role.group(0) not in found:
                found.append(role.group(0))
    return [_base(name, None, "EXECUTIVE_OF", filer, filer_cik, sent, "pattern:executive", context,
                  qualifier="; ".join(r)) for name, r in roles.items()]


# ------------------------------------------------------------------ knowledge graph
def build_graph(store):
    """networkx MultiDiGraph with one edge per distinct (subject, predicate, object).

    Nodes are companies (by CIK when linked, otherwise by normalised name) and people. Edge
    attributes keep the evidence: number of sentences, the filings they come from and the
    reporting periods, so Step 3 can answer "who were NVIDIA's major customers in FY2023?".
    REPORTS facts are not edges; they stay in the relations table as a metric store.
    """
    import networkx as nx

    def node(name, cik):
        return f"cik:{cik}" if cik else f"name:{normalize_company(name)}"

    g = nx.MultiDiGraph()
    rows = store.query("SELECT r.subject, r.subject_cik, r.predicate, r.object, r.object_cik, r.context_period, "
                       "r.chunk_id, c.doc_id FROM relations r JOIN chunks c ON c.chunk_id = r.chunk_id "
                       "WHERE r.predicate != 'REPORTS'")
    for r in rows:
        s, o = node(r["subject"], r["subject_cik"]), node(r["object"], r["object_cik"])
        for n, name, cik in ((s, r["subject"], r["subject_cik"]), (o, r["object"], r["object_cik"])):
            if n not in g:
                g.add_node(n, name=name, cik=cik, kind="person" if r["predicate"] == "EXECUTIVE_OF" and n == s
                           else "company")
        if not g.has_edge(s, o, key=r["predicate"]):
            g.add_edge(s, o, key=r["predicate"], predicate=r["predicate"], sentences=0, docs=set(), periods=set(),
                       chunks=[])
        e = g.edges[s, o, r["predicate"]]
        e["sentences"] += 1
        e["docs"].add(r["doc_id"])
        if r["context_period"]:
            e["periods"].add(r["context_period"])
        if len(e["chunks"]) < 5:
            e["chunks"].append(r["chunk_id"])
    return g


def graph_summary(g, top=12):
    edges = sorted(((g.nodes[s]["name"], d["predicate"], g.nodes[o]["name"], len(d["docs"]), d["sentences"])
                    for s, o, d in g.edges(data=True)), key=lambda x: (-x[3], -x[4]))
    degree = sorted(((g.nodes[n]["name"], g.degree(n)) for n in g.nodes), key=lambda x: -x[1])[:top]
    by_predicate = {}
    for _, _, d in g.edges(data=True):
        by_predicate[d["predicate"]] = by_predicate.get(d["predicate"], 0) + 1
    multi_doc = sum(1 for _, _, d in g.edges(data=True) if len(d["docs"]) >= 2)
    return {"nodes": g.number_of_nodes(), "edges": g.number_of_edges(), "edges_by_predicate": by_predicate,
            "edges_seen_in_2plus_filings": multi_doc, "top_nodes_by_degree": degree,
            "top_triples": [{"subject": a, "predicate": b, "object": c, "filings": d, "sentences": e}
                            for a, b, c, d, e in edges[:top]]}


def save_graph(g, path):
    """GraphML for Gephi or networkx (sets become sorted, ';'-joined strings)."""
    import networkx as nx

    h = nx.MultiDiGraph()
    for n, d in g.nodes(data=True):
        h.add_node(n, name=d["name"] or "", cik=str(d["cik"] or ""), kind=d["kind"])
    for s, o, k, d in g.edges(keys=True, data=True):
        h.add_edge(s, o, key=k, predicate=d["predicate"], sentences=d["sentences"], filings=len(d["docs"]),
                   periods=";".join(sorted(d["periods"])), chunks=";".join(d["chunks"]))
    path.parent.mkdir(parents=True, exist_ok=True)
    nx.write_graphml(h, path)
