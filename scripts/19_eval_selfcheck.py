"""Requirement F: an independent test of the self-check (the verification mechanism itself).

  python scripts/19_eval_selfcheck.py              # about 10-15 minutes on a laptop CPU
  python scripts/19_eval_selfcheck.py --quick      # 30 facts instead of 60
  python scripts/19_eval_selfcheck.py --nli-models cross-encoder/nli-deberta-v3-xsmall

Claims whose truth is known by construction (see src/investigator/evaluate/verifier.py): a true
paraphrase of an XBRL fact, cited to a filing sentence that states it, and five broken versions
(wrong number, wrong company, wrong period, negated, unsupported detail added). Each claim is
checked as a generated sentence would be (numbers, then NLI against its cited passage).

Verifiers compared:
  lexical overlap     no model: 60% of the claim's content words in the passage (the fallback, a baseline)
  each NLI model      the one in use and the other sizes given (model size, requirement G), each twice:
                      on the evidence sentences alone (as in the system), and with the passage's source
                      (company, form, fiscal period, from its citation header) in front of them
  python scripts/19_eval_selfcheck.py --nli-models cross-encoder/nli-distilroberta-base   # the model in use only
Reports: share of true claims accepted, share of each kind of error rejected, precision / recall /
F1 for rejecting wrong claims, which check caught each error, and time per claim.
Writes reports/results/selfcheck_eval.json and selfcheck_claims.csv (every claim and verdict).
"""
import argparse
import copy
import csv
import json
import time
from types import SimpleNamespace


import _bootstrap  # noqa: F401
from investigator.answer.selfcheck import Claim, check
from investigator.config import load_config
from investigator.evaluate.metrics import bootstrap_ci
from investigator.evaluate.silver import generate, short_name
from investigator.evaluate.verifier import ERROR_TYPES, build_claims, score
from investigator.ingest.store import Store
from investigator.models import model_cfg
from investigator.models.pairs import NLI, try_load

OTHER_NLI = ["cross-encoder/nli-deberta-v3-xsmall", "cross-encoder/nli-deberta-v3-base"]


def run(test_claims, nli, context=False):
    """Check every claim on its own (one passage, cited as [1]); returns verdicts and seconds."""
    verdicts = []
    t0 = time.perf_counter()
    for tc in test_claims:
        c = Claim(tc.text, [1], "generated")
        check([c], [SimpleNamespace(header=tc.header, body=tc.body)], nli=nli, context=context)
        caught = None
        if not c.supported:
            caught = "number check" if not c.checks.get("numbers_found", True) else (
                "NLI" if "nli_entailment" in c.checks else "word overlap")
        verdicts.append({"rejected": not c.supported, "caught_by": caught, "checks": copy.deepcopy(c.checks)})
    return verdicts, time.perf_counter() - t0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--facts", type=int, default=None, help="number of true facts (each gives 6 claims)")
    ap.add_argument("--nli-models", default=None, help="comma-separated; default: the model in use plus two other sizes")
    args = ap.parse_args()
    cfg = load_config(args.config)
    store = Store(cfg["paths"]["database"])
    n_facts = args.facts or (30 if args.quick else 60)

    queries = generate(store, n_annual=200, n_quarter=200, n_instant=0, log=lambda *_: None)
    companies = {r["ticker"]: r["company"] for r in store.query("SELECT DISTINCT ticker, company FROM documents")
                 if r["ticker"]}
    names = {t: short_name(t, c) for t, c in companies.items()}
    wanted = sorted({c for q in queries for c in q["relevant"]})
    chunks = {}
    for i in range(0, len(wanted), 500):
        part = wanted[i:i + 500]
        for r in store.query(f"SELECT chunk_id, header, body FROM chunks WHERE chunk_id IN ({','.join('?' * len(part))})",
                             tuple(part)):
            chunks[r["chunk_id"]] = (r["header"], r["body"])
    claims, skipped = build_claims(queries, chunks, names, n=n_facts)
    n_true = sum(1 for c in claims if c.error == "none")
    print(f"{len(claims)} test claims from {n_true} XBRL facts with a prose sentence "
          f"({n_true} true, {len(claims) - n_true} broken in {len(ERROR_TYPES)} ways); skipped facts: {skipped}")
    if not claims:
        print("No test claims could be built (no fact is stated in a prose sentence).")
        return

    in_use = model_cfg(cfg)["nli"]
    models = args.nli_models.split(",") if args.nli_models else [in_use] + [m for m in OTHER_NLI if m != in_use]
    verifiers = [("lexical overlap (no model)", None, None, False)]
    for name in models:
        nli = try_load(NLI, name)
        if nli is not None:
            label = name + (" (in use)" if name == in_use else "")
            verifiers.append((label, nli, nli.model, False))
            verifiers.append((label + " + source header", nli, nli.model, True))

    res = {"claims": len(claims), "true_claims": n_true, "skipped_facts": skipped, "verifiers": {}}
    table = {}
    print(f"\n{'verifier':<52} {'true ok':>8} {'recall':>7} {'prec.':>6} {'F1':>6}  " +
          " ".join(f"{e[:12]:>12}" for e in ERROR_TYPES) + "   ms/claim")
    for label, nli, model, context in verifiers:
        verdicts, secs = run(claims, nli, context)
        s = score([(c.error, v["rejected"]) for c, v in zip(claims, verdicts)])
        wrong = [v["rejected"] for c, v in zip(claims, verdicts) if c.error != "none"]
        right = [not v["rejected"] for c, v in zip(claims, verdicts) if c.error == "none"]
        s["recall_ci"] = list(bootstrap_ci(wrong))
        s["true_claims_accepted_ci"] = list(bootstrap_ci(right))
        s["caught_by"] = {}
        for c, v in zip(claims, verdicts):
            if c.error != "none" and v["rejected"]:
                s["caught_by"].setdefault(c.error, {}).setdefault(v["caught_by"], 0)
                s["caught_by"][c.error][v["caught_by"]] += 1
        s["ms_per_claim"] = secs * 1000 / len(claims)
        s["parameters"] = int(sum(p.numel() for p in model.parameters())) if model is not None else 0
        res["verifiers"][label] = s
        table[label] = verdicts
        print(f"{label:<52} {s['true_claims_accepted']:>8.2f} {s['recall']:>7.2f} {s['precision']:>6.2f} {s['f1']:>6.2f}  " +
              " ".join(f"{s['rejected_by_type'].get(e, 0):>12.2f}" for e in ERROR_TYPES) + f"   {s['ms_per_claim']:>7.1f}")

    results = cfg["root"] / "reports" / "results"
    results.mkdir(parents=True, exist_ok=True)
    (results / "selfcheck_eval.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    with open(results / "selfcheck_claims.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        nli_keys = [k for k in table if "lexical" not in k]
        w.writerow(["fact", "error", "claim", "cited passage"] + [f"rejected: {k}" for k in table] +
                   [f"entailment: {k}" for k in nli_keys])
        for i, c in enumerate(claims):
            w.writerow([c.qid, c.error, c.text, c.header] + [int(table[k][i]["rejected"]) for k in table] +
                       [table[k][i]["checks"].get("nli_entailment", "") for k in nli_keys])
    store.close()
    print(f"\nSaved: {results / 'selfcheck_eval.json'} and selfcheck_claims.csv")
    print("Read it as: 'true ok' = share of true claims accepted; each error column = share of those broken claims "
          "rejected (higher is better).")


if __name__ == "__main__":
    main()
