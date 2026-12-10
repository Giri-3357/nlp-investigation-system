"""Step 0: check Python, packages, config and (optionally) SEC access.

  python scripts/00_check_setup.py            # offline checks
  python scripts/00_check_setup.py --online   # also make one request to the SEC
"""
import argparse
import importlib
import platform
import sys

import _bootstrap  # noqa: F401

REQUIRED = ["requests", "bs4", "lxml", "pdfplumber", "yaml", "pandas", "pytest"]
LATER = [("numpy", 2), ("sklearn", 2), ("spacy", 2), ("networkx", 2), ("scipy", 3), ("torch", 3),
         ("sentence_transformers", 3), ("transformers", 4), ("peft", 4), ("psutil", 7)]                    # (module, phase that needs it)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config")
    ap.add_argument("--online", action="store_true")
    args = ap.parse_args()
    ok = True

    print(f"Python {platform.python_version()} on {platform.system()} {platform.machine()}")
    if sys.version_info < (3, 10):
        print("  [fail] Python 3.10 or newer is required")
        ok = False

    for name in REQUIRED:
        try:
            importlib.import_module(name)
            print(f"  [ok] {name}")
        except ImportError:
            print(f"  [fail] {name} missing: pip install -r requirements.txt")
            ok = False

    for name, phase in LATER:
        try:
            importlib.import_module(name)
            print(f"  [ok] {name}")
        except ImportError:
            print(f"  [warn] {name} missing (needed from Phase {phase}): pip install -r requirements.txt")
    try:
        import spacy
        spacy.load("en_core_web_sm", exclude=["tok2vec", "tagger", "parser", "attribute_ruler", "lemmatizer"])
        print("  [ok] spaCy model en_core_web_sm")
    except ImportError:
        pass
    except OSError:
        print("  [warn] spaCy model missing (needed for Step 2.5): python -m spacy download en_core_web_sm")

    from investigator.config import load_config
    cfg = load_config(args.config)
    ua = cfg["sec"]["user_agent"]
    if "CHANGE ME" in ua or "@" not in ua:
        print("  [fail] set sec.user_agent in configs/default.yaml to 'Your Name your.email@domain'")
        ok = False
    else:
        print(f"  [ok] User-Agent: {ua}")
    for key in ("raw", "processed"):
        cfg["paths"][key].mkdir(parents=True, exist_ok=True)
    print(f"  [ok] data folders under {cfg['root']}")

    if args.online and ok:
        from investigator.acquire.pipeline import make_client
        client = make_client(cfg)
        tickers = client.ticker_map()
        missing = [t for t in cfg["corpus"]["tickers"] if t.upper() not in tickers]
        print(f"  [ok] SEC reachable: {len(tickers)} tickers in the SEC ticker file")
        if missing:
            print(f"  [warn] not in the SEC ticker file: {missing}")

    print("\nAll checks passed." if ok else "\nFix the [fail] lines above, then run this again.")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
