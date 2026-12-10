"""Step 2.5 (part 1): named entities, METRIC and PERIOD spans, and entity linking to SEC CIKs.

Pipeline per text chunk:
  1. spaCy's statistical NER (en_core_web_sm, NER component only: same entities as the full
     pipeline, about 2.5x faster) finds ORG, PERSON, GPE, PRODUCT, DATE, MONEY, PERCENT ...
  2. A phrase matcher adds METRIC spans (revenue, gross margin, diluted EPS ...), each mapped
     to a canonical metric id. Rules are precise for this closed vocabulary.
  3. DATE spans that describe a reporting period are normalised and relabelled PERIOD:
     "the fourth quarter of fiscal 2024" -> FY2024-Q4, "three months ended July 30, 2023" ->
     3M-ending-2023-07-30. A regex also catches forms spaCy misses ("FY24", "Q3 FY2025").
  4. Entity linking: ORG/PERSON/PRODUCT spans are looked up in an alias table built from the
     SEC ticker file and the corpus companies. A match becomes ORG with the company's CIK;
     this also corrects model errors (en_core_web_sm tags "Qualcomm" as PERSON).
  5. A case-sensitive gazetteer of curated company names adds ORG mentions the model misses
     entirely (en_core_web_sm finds no entity in "NVIDIA Corporation today reported ...").
  6. MONEY and PERCENT spans get numeric values.

Every mention records its source (model, model+link, gazetteer, rule), so precision can be
measured per source on the labelled sample.
"""
import json
import re
from datetime import datetime

ENTITY_VERSION = "2"   # bump to re-process all chunks after a change in this file
SPACY_MODEL = "en_core_web_sm"
KEEP_LABELS = {"ORG", "PERSON", "GPE", "PRODUCT", "MONEY", "PERCENT", "LAW"}
LINKABLE = {"ORG", "PERSON", "PRODUCT"}

# Canonical metric id -> surface forms (lower case). Kept close to XBRL concepts for Step 6.
METRICS = {
    "revenue": ["revenue", "revenues", "net revenue", "net revenues", "net sales", "total revenue",
                "total revenues", "total net revenue", "total net sales"],
    "gross_margin": ["gross margin", "gross margin percentage", "gross margins"],
    "gross_profit": ["gross profit"],
    "operating_income": ["operating income", "income from operations", "operating profit", "operating income (loss)",
                         "operating loss"],
    "operating_expenses": ["operating expenses", "total operating expenses"],
    "net_income": ["net income", "net earnings", "net income (loss)", "net loss"],
    "eps_diluted": ["diluted earnings per share", "earnings per diluted share", "diluted eps",
                    "diluted net income per share", "net income per diluted share", "earnings per share"],
    "rd_expense": ["research and development expenses", "research and development expense",
                   "research and development", "r&d expenses", "r&d"],
    "free_cash_flow": ["free cash flow"],
    "operating_cash_flow": ["cash flow from operating activities", "cash from operating activities",
                            "net cash provided by operating activities", "operating cash flow"],
    "capex": ["capital expenditures", "capital expenditure", "purchases of property and equipment"],
    "inventory": ["inventory", "inventories"],
    "cash": ["cash and cash equivalents"],
    "headcount": ["headcount", "number of employees", "full-time employees"],   # not every "employees"
    "scope1_emissions": ["scope 1 emissions", "scope 1 ghg emissions"],
    "scope2_emissions": ["scope 2 emissions", "scope 2 ghg emissions"],
    "scope3_emissions": ["scope 3 emissions", "scope 3 ghg emissions"],
}

# Short names the SEC titles do not contain ("Micron" for MICRON TECHNOLOGY INC), by ticker.
# Corpus companies first; then large customers, suppliers and partners that appear in the filings
# (resolved through the SEC ticker file, so they only link when that file is available).
DEFAULT_ALIASES = {
    "NVDA": ["NVIDIA", "Nvidia"], "AMD": ["AMD", "Advanced Micro Devices"], "INTC": ["Intel"],
    "MU": ["Micron", "Micron Technology"], "QCOM": ["Qualcomm"], "AVGO": ["Broadcom"],
    "TXN": ["Texas Instruments", "TI"], "AMAT": ["Applied Materials"], "LRCX": ["Lam Research", "Lam"],
    "KLAC": ["KLA"], "ADI": ["Analog Devices"], "MRVL": ["Marvell", "Marvell Technology"],
    "AAPL": ["Apple"], "DELL": ["Dell", "Dell Technologies"], "HPQ": ["HP", "HP Inc"],
    "TSM": ["TSMC", "Taiwan Semiconductor"], "MSFT": ["Microsoft"], "GOOGL": ["Google", "Alphabet"],
    "AMZN": ["Amazon", "AWS", "Amazon Web Services"], "META": ["Meta", "Meta Platforms", "Facebook"],
    "ORCL": ["Oracle"], "CSCO": ["Cisco"], "IBM": ["IBM"], "ASML": ["ASML"], "ARM": ["Arm", "Arm Holdings"],
    "SMCI": ["Supermicro", "Super Micro"], "HPE": ["Hewlett Packard Enterprise", "HPE"], "TSLA": ["Tesla"],
    "UMC": ["UMC", "United Microelectronics"], "GFS": ["GlobalFoundries", "GLOBALFOUNDRIES"],
    "TER": ["Teradyne"], "STX": ["Seagate"], "WDC": ["Western Digital"], "LNVGY": ["Lenovo"],
}
# Companies with no entry in today's SEC ticker file: private or foreign companies, and companies
# acquired during or before the corpus period (delisted). Variants -> one canonical name, so they
# become one graph node ("Maxim" and "Maxim Integrated Products" were two nodes before).
COMPANIES_WITHOUT_TICKER = {
    # private or not SEC-listed
    "Samsung Electronics": ["Samsung", "Samsung Electronics", "Samsung Electronics Co., Ltd."],
    "SK hynix": ["SK hynix", "SK Hynix", "Hynix", "SK hynix Inc."],
    "Hon Hai Precision Industry": ["Hon Hai", "Foxconn", "Hon Hai Precision Industry", "Hon Hai Precision"],
    "MediaTek": ["MediaTek"], "Huawei": ["Huawei", "Huawei Technologies"],
    "SMIC": ["SMIC", "Semiconductor Manufacturing International Corporation"],
    "Tokyo Electron": ["Tokyo Electron"], "Infineon Technologies": ["Infineon", "Infineon Technologies"],
    "Renesas Electronics": ["Renesas", "Renesas Electronics"], "Wistron": ["Wistron"], "Quanta Computer": ["Quanta"],
    "Kioxia": ["Kioxia"], "Siliconware Precision Industries": ["Siliconware Precision Industries", "SPIL"],
    "Advanced Semiconductor Engineering": ["Advanced Semiconductor Engineering", "ASE Technology"],
    # acquired, no longer listed
    "VMware": ["VMware", "VMware, Inc.", "VMware Inc"], "Xilinx": ["Xilinx", "Xilinx, Inc.", "Xilinx Inc"],
    "Maxim Integrated Products": ["Maxim", "Maxim Integrated", "Maxim Integrated Products",
                                  "Maxim Integrated Products, Inc."],
    "Mellanox Technologies": ["Mellanox", "Mellanox Technologies", "Mellanox Technologies, Ltd."],
    "Linear Technology": ["Linear Technology", "Linear Technology Corporation"],
    "Altera": ["Altera", "Altera Corporation"], "EMC": ["EMC", "EMC Corporation"],
    "Pensando Systems": ["Pensando", "Pensando Systems"], "Nuvia": ["NUVIA", "Nuvia"],
    "Inphi": ["Inphi", "Inphi Corporation"], "Cavium": ["Cavium"], "Habana Labs": ["Habana", "Habana Labs"],
    "Cypress Semiconductor": ["Cypress Semiconductor"],
}
# Names a company uses for itself that are too common as words to match everywhere: they link
# a span the model already tagged as an organisation, but are not in the gazetteer.
LINK_ONLY_ALIASES = {"AMAT": ["Applied"], "HPQ": ["HP Inc."]}
# Spans the small model tags as ORG that are not organisations in this corpus.
NOT_AN_ORG = re.compile(r"\b(financial statements|credit (?:facility|agreement)|revolving|registrant|espp|"
                        r"board of directors|indenture|incentive plan|stock plan|purchase plan|option plan|"
                        r"notes due|senior notes|commercial paper|term loan|annual report|quarterly report|"
                        r"proxy statement|form 10-[kq]|exhibit|balance sheets?|statements? of (?:operations|"
                        r"cash flows|income))\b", re.I)
LAW_WORDS = re.compile(r"\bact\b|\bact of \d{4}", re.I)        # "THE SECURITIES EXCHANGE ACT" is a law
# Words spaCy's small model often tags as ORG/GPE/PERSON/PRODUCT in this domain (e.g. "AI" as GPE).
NOT_ENTITIES = {"ai", "gpu", "gpus", "cpu", "cpus", "dpu", "dpus", "pc", "pcs", "hbm", "dram", "nand", "gaap",
                "non-gaap", "eps", "r&d", "esg", "covid-19", "ebitda", "saas", "ip", "ghg", "item", "us gaap",
                "the company", "company", "our company", "data center", "gaming", "the board", "board"}


# ------------------------------------------------------------------ company names
_SUFFIX = re.compile(r"\s+(inc|incorporated|corp|corporation|co|company|ltd|limited|plc|llc|lp|sa|nv|ag|se|"
                     r"holding|holdings|group)$")


def normalize_company(name):
    """'QUALCOMM INC/DE' -> 'qualcomm'; 'Taiwan Semiconductor Manufacturing Co Ltd' -> 'taiwan semiconductor manufacturing'."""
    s = name.lower().replace("&", " and ").replace("’", "'")
    s = re.sub(r"'s\b", "", s)                    # NVIDIA's -> nvidia
    s = re.sub(r"/[a-z]{2,3}\b", " ", s)          # state suffixes such as /DE
    s = re.sub(r"[^\w\s]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    s = re.sub(r"^the\s+", "", s)
    previous = None
    while previous != s:
        previous = s
        s = _SUFFIX.sub("", s).strip()
    return s


class AliasTable:
    """Normalised company alias -> CIK. Ambiguous aliases (two different CIKs) are not linked."""

    def __init__(self):
        self.alias_to_cik, self.ambiguous = {}, set()
        self.names, self.tickers, self.ticker_to_cik = {}, {}, {}
        self.surface_forms = {}       # exact strings for the gazetteer: alias as written -> CIK
        self.private = {}             # normalised variant -> canonical name (companies without a CIK)
        self.private_surface = {}     # exact variant -> canonical name, for the gazetteer

    def add(self, alias, cik, name=None, ticker=None, force=False):
        key = normalize_company(alias)
        if len(key) < 2 or cik is None:
            return
        cik = int(cik)
        if force:
            self.alias_to_cik[key] = cik
            self.ambiguous.discard(key)
        elif key in self.alias_to_cik and self.alias_to_cik[key] != cik:
            self.ambiguous.add(key)
        else:
            self.alias_to_cik.setdefault(key, cik)
        if name:
            self.names.setdefault(cik, name)
        if ticker:
            self.tickers.setdefault(cik, ticker)
            self.ticker_to_cik.setdefault(ticker.upper(), cik)

    def link(self, text):
        key = normalize_company(text)
        return None if key in self.ambiguous else self.alias_to_cik.get(key)

    def canonical(self, text):
        """Canonical name of a known company without a CIK, else None."""
        return self.private.get(normalize_company(text))

    def __len__(self):
        return len(self.alias_to_cik)


def build_alias_table(store, sec_tickers_path=None, extra_aliases=None):
    """SEC titles (if the ticker file is available), then corpus companies and short aliases, which win.

    extra_aliases: {ticker or CIK: [alias, ...]} from the config, for names you find in the
    "top unlinked" list of scripts/07_extract_entities.py. A number is read as a CIK, so a
    delisted company can be linked too (it is not in today's ticker file).
    """
    table = AliasTable()
    if sec_tickers_path and sec_tickers_path.exists():
        for row in json.loads(sec_tickers_path.read_text(encoding="utf-8")).values():
            table.add(row["title"], row["cik_str"], name=row["title"], ticker=row["ticker"])
    for r in store.query("SELECT DISTINCT ticker, cik, company FROM documents WHERE cik IS NOT NULL"):
        table.add(r["company"], r["cik"], name=r["company"], ticker=r["ticker"], force=True)
        table.ticker_to_cik[r["ticker"].upper()] = int(r["cik"])
    for key, aliases in {**DEFAULT_ALIASES, **(extra_aliases or {})}.items():
        key = str(key).strip()
        cik = int(key) if key.isdigit() else table.ticker_to_cik.get(key.upper())
        for alias in (aliases if cik else []):
            table.add(alias, cik, name=alias if key.isdigit() else None, force=True)
            table.surface_forms[alias] = cik
    for ticker, aliases in LINK_ONLY_ALIASES.items():
        cik = table.ticker_to_cik.get(ticker)
        for alias in (aliases if cik else []):
            table.add(alias, cik, force=True)
    for canonical, variants in COMPANIES_WITHOUT_TICKER.items():
        for v in variants:
            if normalize_company(v) not in table.alias_to_cik:
                table.private[normalize_company(v)] = canonical
                table.private_surface[v] = canonical
    return table


# ------------------------------------------------------------------ periods and numbers
_ORD = {"first": 1, "second": 2, "third": 3, "fourth": 4, "1st": 1, "2nd": 2, "3rd": 3, "4th": 4}
_MONTHS = {"three": 3, "six": 6, "nine": 9, "twelve": 12}


def _year(y):
    y = int(y)
    return y + 2000 if y < 100 else y


def _iso(date_text):
    clean = re.sub(r"\s+", " ", date_text.replace(".", "").replace(",", ", ")).strip()
    for fmt in ("%B %d, %Y", "%b %d, %Y", "%B %d %Y", "%b %d %Y"):
        try:
            return datetime.strptime(clean.replace(", ,", ","), fmt).date().isoformat()
        except ValueError:
            continue
    return date_text


_DATE = (r"((?:January|February|March|April|May|June|July|August|September|October|November|December|"
         r"Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)\.?\s+\d{1,2},?\s+\d{4})")
PERIOD_PATTERNS = [
    (re.compile(r"\b(first|second|third|fourth|1st|2nd|3rd|4th)[\s-]+quarter\s+of\s+fiscal(?:\s+year)?\s+'?(\d{2,4})\b", re.I),
     lambda m: f"FY{_year(m[2])}-Q{_ORD[m[1].lower()]}"),
    (re.compile(r"\bQ([1-4])\s*(?:of\s+)?(?:FY|fiscal(?:\s+year)?)\s*'?(\d{2,4})\b", re.I),
     lambda m: f"FY{_year(m[2])}-Q{m[1]}"),
    (re.compile(r"\b(three|six|nine|twelve)\s+months\s+ended\s+([A-Z][a-z]+\.?\s+\d{1,2},?\s+\d{4})", re.I),
     lambda m: f"{_MONTHS[m[1].lower()]}M-ending-{_iso(m[2])}"),
    (re.compile(r"\b(?:fiscal\s+)?years?\s+ended\s+" + _DATE, re.I), lambda m: f"12M-ending-{_iso(m[1])}"),
    (re.compile(r"\b" + _DATE + r"\b"), lambda m: f"asof-{_iso(m[1])}"),   # a point in time, e.g. a balance date
    (re.compile(r"\bfiscal(?:\s+years?)?\s+'?(\d{2,4})\b", re.I), lambda m: f"FY{_year(m[1])}"),
    (re.compile(r"\bFY\s*'?(\d{2,4})\b", re.I), lambda m: f"FY{_year(m[1])}"),
    (re.compile(r"\b(first|second|third|fourth)[\s-]+quarter\s+(?:of\s+)?((?:19|20)\d{2})\b", re.I),
     lambda m: f"CY{m[2]}-Q{_ORD[m[1].lower()]}"),
    (re.compile(r"\bQ([1-4])\s*'?((?:19|20)?\d{2})\b"), lambda m: f"CY{_year(m[2])}-Q{m[1]}"),
    (re.compile(r"\b((?:19|20)\d{2})\b"), lambda m: f"CY{m[1]}"),
]
# Forms spaCy often leaves out of its DATE spans
EXTRA_PERIOD = re.compile(r"\b(?:Q[1-4]\s*(?:FY|fiscal\s+)?'?\d{2,4}|FY\s*'?\d{2,4}|fiscal\s+(?:year\s+)?\d{4})\b", re.I)


def normalize_period(text, first_year=1990, last_year=2035):
    """Normalised period, or None. Years outside the range are not periods: "Act of 1934"."""
    for rx, fn in PERIOD_PATTERNS:
        m = rx.search(text)
        if m:
            value = fn(m)
            year = re.search(r"(\d{4})", value)
            return value if year and first_year <= int(year.group(1)) <= last_year else None
    return None


_SCALE = {"thousand": 1e3, "million": 1e6, "billion": 1e9, "trillion": 1e12}
_MONEY = re.compile(r"(\(?-?\$?\s?\d[\d,]*(?:\.\d+)?\)?)\s*(thousand|million|billion|trillion)?", re.I)


def parse_money(text):
    m = _MONEY.search(text)
    if not m:
        return None
    raw, word = m.group(1), m.group(2)
    digits = re.sub(r"[^\d.]", "", raw)
    if not digits or digits == ".":
        return None
    value = float(digits) * (_SCALE[word.lower()] if word else 1.0)
    return -value if raw.strip().startswith("(") or "-" in raw else value


def parse_percent(text):
    m = re.search(r"(-?\d+(?:\.\d+)?)\s*(%|percent)", text, re.I)
    return float(m.group(1)) / 100 if m else None


# ------------------------------------------------------------------ spaCy pipeline
def load_nlp(model=SPACY_MODEL):
    import spacy
    try:
        return spacy.load(model, exclude=["tok2vec", "tagger", "parser", "attribute_ruler", "lemmatizer"])
    except OSError as e:
        raise OSError(f"spaCy model '{model}' is not installed. Run:  python -m spacy download {model}") from e


class Matchers:
    """METRIC phrases (case-insensitive) and the company gazetteer (case-sensitive, so "Arm" and
    "Target" match the companies but "arm" and "target" do not)."""

    def __init__(self, nlp, aliases=None):
        from spacy.matcher import PhraseMatcher
        self.metric = PhraseMatcher(nlp.vocab, attr="LOWER")
        for metric, forms in METRICS.items():
            self.metric.add(metric, [nlp.make_doc(f) for f in forms])
        self.company = PhraseMatcher(nlp.vocab, attr="ORTH")
        for surface, cik in (aliases.surface_forms.items() if aliases else []):
            self.company.add(f"CIK{cik}", [nlp.make_doc(surface)])
        for surface, canonical in (aliases.private_surface.items() if aliases else []):
            self.company.add(f"NAME{canonical}", [nlp.make_doc(surface)])


def build_metric_matcher(nlp, aliases=None):
    return Matchers(nlp, aliases)


def extract_mentions(doc, aliases, matchers):
    """[{start, end, label, text, norm, cik, source}] for one spaCy Doc, without overlaps."""
    found = []
    for match_id, s, e in matchers.metric(doc):
        span = doc[s:e]
        found.append({"start": span.start_char, "end": span.end_char, "label": "METRIC", "text": span.text,
                      "norm": doc.vocab.strings[match_id], "cik": None, "source": "rule", "priority": 2})
    for match_id, s, e in matchers.company(doc):
        span, key = doc[s:e], doc.vocab.strings[match_id]
        cik = int(key[3:]) if key.startswith("CIK") else None
        norm = (aliases.names.get(cik) or span.text) if cik else key[4:]
        found.append({"start": span.start_char, "end": span.end_char, "label": "ORG", "text": span.text,
                      "norm": norm, "cik": cik, "source": "gazetteer", "priority": 0})
    for ent in doc.ents:
        text, label, norm, cik, source = ent.text.strip(), ent.label_, None, None, "model"
        if text.lower() in NOT_ENTITIES:
            continue
        if label in ("ORG", "PRODUCT") and LAW_WORDS.search(text):
            label = "LAW"
        elif label in LINKABLE and NOT_AN_ORG.search(text):
            continue
        if label == "DATE":
            norm = normalize_period(text)
            if not norm:
                continue
            label = "PERIOD"
        elif label in LINKABLE:
            cik = aliases.link(text) if aliases else None
            if cik:
                label, norm, source = "ORG", aliases.names.get(cik) or normalize_company(text), "model+link"
            elif aliases and aliases.canonical(text):
                label, norm, source = "ORG", aliases.canonical(text), "model+link"
            elif label == "ORG":
                norm = normalize_company(text)
        elif label == "MONEY":
            norm = parse_money(text)
        elif label == "PERCENT":
            norm = parse_percent(text)
        elif label not in KEEP_LABELS:
            continue
        found.append({"start": ent.start_char, "end": ent.end_char, "label": label, "text": text,
                      "norm": None if norm is None else str(norm), "cik": cik, "source": source, "priority": 1})
    for m in EXTRA_PERIOD.finditer(doc.text):
        norm = normalize_period(m.group(0))
        if norm:
            found.append({"start": m.start(), "end": m.end(), "label": "PERIOD", "text": m.group(0),
                          "norm": norm, "cik": None, "source": "rule", "priority": 0})
    # Resolve overlaps: longer spans first, then METRIC > model entities > gazetteer and regex periods
    found.sort(key=lambda x: (-(x["end"] - x["start"]), -x["priority"], x["start"]))
    kept, taken = [], []
    for f in found:
        if all(f["end"] <= s or f["start"] >= e for s, e in taken):
            kept.append(f)
            taken.append((f["start"], f["end"]))
    for f in kept:
        f.pop("priority", None)
    return sorted(kept, key=lambda x: x["start"])
