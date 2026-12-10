"""Graph retrieval over the knowledge graph from Step 2.5 (Step 3.4, requirement B/D).

Answers relation questions directly from the extracted triples, with their evidence
sentences, and supports the multi-hop patterns of requirement D:

  neighbours     "Who supplies NVIDIA?"                   one hop
  intersection   "Which foundry supplies both NVIDIA and AMD?"   common neighbours of two companies
  chained        "Who is the CEO of the company that acquired Xilinx?"  resolve, then ask again
  co-mention     "Which company that Broadcom acquired was majority-owned by Dell?"
                 one hop, then rank the candidates by how often the second company's filings name them
"""
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field

from ..process.entities import COMPANIES_WITHOUT_TICKER, DEFAULT_ALIASES, normalize_company

ROLE_WORDS = {"ceo": r"chief executive officer|\bceo\b", "cfo": r"chief financial officer|\bcfo\b",
              "coo": r"chief operating officer|\bcoo\b", "president": r"president",
              "chair": r"chair"}


@dataclass
class Edge:
    subject: str
    predicate: str
    object: str
    subject_key: str
    object_key: str
    filings: int
    sentences: int
    periods: list
    evidence: list = field(default_factory=list)      # [(chunk_id, sentence)]
    qualifier: str = ""


class GraphIndex:
    def __init__(self, store):
        self.store = store
        rows = store.query("SELECT r.subject, r.subject_cik, r.predicate, r.object, r.object_cik, r.qualifier, "
                           "r.context_period, r.chunk_id, r.sentence, c.doc_id, d.filing_date FROM relations r "
                           "JOIN chunks c ON c.chunk_id = r.chunk_id JOIN documents d ON d.doc_id = c.doc_id "
                           "WHERE r.predicate != 'REPORTS'")
        self.edges = {}
        for r in rows:
            s, o = self.key(r["subject"], r["subject_cik"]), self.key(r["object"], r["object_cik"])
            e = self.edges.setdefault((s, r["predicate"], o), {"subject": r["subject"], "object": r["object"],
                                                                "docs": set(), "periods": set(), "evidence": [],
                                                                "qualifiers": Counter(), "latest": ""})
            e["docs"].add(r["doc_id"])
            if r["context_period"]:
                e["periods"].add(r["context_period"])
            e["evidence"].append((r["filing_date"] or "", r["chunk_id"], r["sentence"]))
            if r["qualifier"]:
                e["qualifiers"][r["qualifier"]] += 1
            e["latest"] = max(e["latest"], r["filing_date"] or "")
        self.out, self.inc = defaultdict(list), defaultdict(list)
        for (s, p, o) in self.edges:
            self.out[s].append((p, o))
            self.inc[o].append((p, s))
        self.names = {}                                   # normalised name -> node key
        for (s, _, o), e in self.edges.items():
            self.names.setdefault(normalize_company(e["subject"]), s)
            self.names.setdefault(normalize_company(e["object"]), o)
        ticker_cik = {r["ticker"]: r["cik"] for r in store.query("SELECT DISTINCT ticker, cik FROM documents "
                                                                 "WHERE cik IS NOT NULL")}
        for t, aliases in DEFAULT_ALIASES.items():
            if t in ticker_cik:
                for a in aliases + [t]:
                    self.names[normalize_company(a)] = f"cik:{ticker_cik[t]}"
        for canonical, variants in COMPANIES_WITHOUT_TICKER.items():
            for v in variants:
                if normalize_company(canonical) in self.names:
                    self.names[normalize_company(v)] = self.names[normalize_company(canonical)]
        self.names = {k: v for k, v in self.names.items() if len(k) >= 2}
        self.max_words = max((len(k.split()) for k in self.names), default=1)
        self.ticker_cik = ticker_cik

    @staticmethod
    def key(name, cik):
        return f"cik:{cik}" if cik else f"name:{normalize_company(name or '')}"

    def node_for_ticker(self, ticker):
        cik = self.ticker_cik.get(ticker)
        return f"cik:{cik}" if cik else None

    def find_nodes(self, text):
        """Graph nodes named in a text, in order of appearance (longest names first)."""
        words, found, i = normalize_company(text).split(), [], 0
        while i < len(words):
            for n in range(min(self.max_words, len(words) - i), 0, -1):
                node = self.names.get(" ".join(words[i:i + n]))
                if node:
                    if node not in found:
                        found.append(node)
                    i += n
                    break
            else:
                i += 1
        return found

    def edge(self, s, p, o, n_evidence=3, prefer_year=None):
        """The edge with its best evidence: sentences naming the preferred year first, then the newest filings."""
        e = self.edges[(s, p, o)]
        ev = sorted(e["evidence"], key=lambda x: x[0], reverse=True)
        if prefer_year:
            ev = sorted(ev, key=lambda x: str(prefer_year) not in x[2])
        seen, evidence = set(), []
        for _, chunk_id, sentence in ev:
            if sentence not in seen:
                seen.add(sentence)
                evidence.append((chunk_id, sentence))
            if len(evidence) == n_evidence:
                break
        q = e["qualifiers"].most_common(1)
        return Edge(e["subject"], p, e["object"], s, o, len(e["docs"]), len(e["evidence"]), sorted(e["periods"]),
                    evidence, q[0][0] if q else "")

    def neighbours(self, node, predicate=None, direction="both", **kw):
        out = []
        if direction in ("both", "out"):
            out += [self.edge(node, p, o, **kw) for p, o in self.out.get(node, []) if predicate in (None, p)]
        if direction in ("both", "in"):
            out += [self.edge(s, p, node, **kw) for p, s in self.inc.get(node, []) if predicate in (None, p)]
        return sorted(out, key=lambda e: (-e.filings, -e.sentences))

    def other_end(self, edge, node):
        return (edge.object, edge.object_key) if edge.subject_key == node else (edge.subject, edge.subject_key)

    def common_neighbours(self, nodes, predicate):
        """Entities linked by the predicate to every one of the nodes (e.g. a supplier of both)."""
        sets = []
        for n in nodes:
            sets.append({self.other_end(e, n)[1]: e for e in self.neighbours(n, predicate)})
        common = set(sets[0]).intersection(*sets[1:]) if sets else set()
        return [(k, [s[k] for s in sets]) for k in sorted(common, key=lambda k: -sum(s[k].filings for s in sets))]

    def co_mentions(self, candidates, ticker):
        """How often the filings of a company mention each candidate name (for co-mention ranking)."""
        counts = {}
        for name in candidates:
            norm = normalize_company(name)
            counts[name] = self.store.query(
                "SELECT COUNT(*) AS n FROM mentions m JOIN chunks c ON c.chunk_id = m.chunk_id "
                "JOIN documents d ON d.doc_id = c.doc_id WHERE d.ticker = ? AND m.label = 'ORG' "
                "AND (lower(m.norm) = ? OR lower(m.text) = ?)", (ticker, norm, name.lower()))[0]["n"]
        return counts

    def executives(self, node, role=None, year=None):
        """People with an EXECUTIVE_OF edge to the company, filtered by role words, most recent first."""
        out = []
        for e in self.neighbours(node, "EXECUTIVE_OF", "in"):
            if role and not re.search(ROLE_WORDS.get(role, role), e.qualifier or "", re.I):
                quals = " ".join(self.edges[(e.subject_key, "EXECUTIVE_OF", node)]["qualifiers"])
                if not re.search(ROLE_WORDS.get(role, role), quals, re.I):
                    continue
            latest = self.edges[(e.subject_key, "EXECUTIVE_OF", node)]["latest"]
            if year and not any(p.startswith(f"FY{year}") or p == f"FY{year}" for p in e.periods):
                continue
            out.append((latest, e))
        return [e for _, e in sorted(out, key=lambda x: (x[0], x[1].filings), reverse=True)]
