"""Ask the system a question (the demo for Steps 3-6).

  python scripts/14_ask.py "What was NVIDIA's revenue in fiscal 2024?"
  python scripts/14_ask.py "Who is the CEO of the company that acquired Xilinx?" --explain
  python scripts/14_ask.py --generate "What risks do export controls pose to NVIDIA?"   # with the language model
  python scripts/14_ask.py                     # interactive: type questions, empty line to stop

Shows the answer with citations, the self-check verdict and a confidence score, then the answer
split into supported facts, inferences, conflicting evidence, missing information and
uncertainty (requirement E); --explain also shows how the question was routed and every search step.
"""
import argparse
import re
import textwrap

import _bootstrap  # noqa: F401
from investigator.answer.engine import AnswerEngine
from investigator.answer.sections import as_text
from investigator.config import load_config
from investigator.ingest.store import Store
from investigator.models.load import load_models
from investigator.retrieve.load import open_retriever


def show(a, explain=False):
    print("\n" + textwrap.fill(a.text, 110))
    print(f"\n  verdict: {a.verdict} ({a.support_rate:.0%} of sentences supported)   confidence: {a.confidence:.2f}   "
          f"mode: {a.mode}   {a.seconds:.1f} s")
    print()
    for line in as_text(a):
        print(textwrap.shorten(line, 160) if len(line) > 160 else line)
    print("\n  Sources:")
    for n, p in a.citations():
        print(f"  [{n}] {p.header}\n      {textwrap.shorten(re.sub(r'\s+', ' ', p.body), 200)}")
    if explain:
        print("\n  How it was answered:")
        for s in a.steps:
            print(f"   - {s}")
        for c in a.claims:
            print(f"   * claim ({c.kind}): {c.text[:90]} -> {'supported' if c.supported else 'NOT supported'} {c.checks}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("question", nargs="?")
    ap.add_argument("--config")
    ap.add_argument("--generate", action="store_true", help="write answers with the small language model")
    ap.add_argument("--explain", action="store_true")
    ap.add_argument("--no-models", action="store_true", help="no transformer models (fast, simpler answers)")
    ap.add_argument("--rerank", action="store_true", help="also rerank with the cross-encoder (slower)")
    args = ap.parse_args()
    cfg = load_config(args.config)
    store = Store(cfg["paths"]["database"])
    retriever, notes = open_retriever(cfg, store, log=lambda *_: None)
    for n in notes:
        print(f"[note] {n}")
    m = load_models(cfg, reranker=args.rerank and not args.no_models, qa=not args.no_models,
                    nli=not args.no_models, generator=args.generate)
    engine = AnswerEngine(store, retriever, m["reranker"], m["qa"], m["nli"], m["generator"],
                          {"generate": args.generate and m["generator"] is not None, "rerank": args.rerank})
    if args.question:
        show(engine.ask(args.question), args.explain)
    else:
        while True:
            try:
                q = input("\nQuestion (empty to stop): ").strip()
            except EOFError:
                break
            if not q:
                break
            show(engine.ask(q), args.explain)
    store.close()


if __name__ == "__main__":
    main()
