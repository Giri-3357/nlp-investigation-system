"""Which chunks state a given figure? (used to cite XBRL figures and to locate contradictions)."""
from collections import defaultdict

from ..evaluate.silver import number_keys, value_keys
from .xbrl import KIND


class NumberIndex:
    """Per company: normalised number -> chunk ids, built on first use (about a second per company)."""

    def __init__(self, store):
        self.store, self.index = store, {}
        self.doc_accession = {r["doc_id"]: r["accession"] for r in store.query("SELECT doc_id, accession FROM documents")}

    def _build(self, ticker):
        idx = defaultdict(set)
        for r in self.store.query("SELECT c.chunk_id, c.body FROM chunks c JOIN documents d ON d.doc_id = c.doc_id "
                                  "WHERE d.ticker = ?", (ticker,)):
            for k in number_keys(r["body"]):
                idx[k].add(r["chunk_id"])
        self.index[ticker] = idx

    def chunks_with(self, ticker, value, metric=None):
        if metric == "gross_margin":
            return set()
        if ticker not in self.index:
            self._build(ticker)
        keys = value_keys(value, "eps" if KIND.get(metric) == "eps" else "flow")
        return set().union(*(self.index[ticker].get(k, set()) for k in keys)) if keys else set()

    def best_chunk(self, ticker, value, metric=None, accession=None):
        """Prefer a text or table chunk of the filing that reported the figure, then any filing, then XBRL facts."""
        found = self.chunks_with(ticker, value, metric)
        if not found:
            return None

        def rank(cid):
            doc = cid.split("::")[0]
            return (0 if accession and self.doc_accession.get(doc) == accession else 1,
                    1 if doc.endswith("_companyfacts") else 0, cid)
        return min(found, key=rank)
