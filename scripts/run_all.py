"""Run every remaining step of the project in order, with one command.

  python scripts/run_all.py              # everything (2-3 hours on a laptop, most of it unattended)
  python scripts/run_all.py --quick      # smaller samples, no language model (about 1 hour)
  python scripts/run_all.py --skip-llm   # everything except the language-model runs
  python scripts/run_all.py --from 4     # start again from step 4 (after a failure or an interruption)

Each step's output is shown and saved in reports/results/logs/. A failed step does not stop
the others; the summary at the end lists what worked. Every step can also be run on its own.
The first run downloads about 2 GB of models from Hugging Face.
"""
import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def steps(quick, skip_llm):
    llm = ["--skip-llm"] if skip_llm or quick else []
    return [
        ("relations refresh (Step 2.5 fixes)", ["07_extract_entities.py", "--relations-only"]),
        ("indexes: BM25 + embeddings (Step 3)", ["09_build_indexes.py"]),
        ("retrieval evaluation (Step 3)", ["11_eval_retrieval.py"] + ([] if quick else ["--ablations", "--grid"])),
        ("section classifier fine-tuning (Step 4)", ["12_train_section_classifier.py"] + (["--quick"] if quick else [])),
        ("contradictions (Step 5)", ["13_find_contradictions.py"]),
        ("question answering evaluation (Steps 6, 8)", ["15_eval_system.py"] + llm + (["--quick"] if quick else [])),
        ("resource optimisation (Step 7)", ["16_optimise.py"] + (["--quick"] if quick or skip_llm else [])),
        ("results report", ["17_make_report.py"]),
    ]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--skip-llm", action="store_true")
    ap.add_argument("--from", dest="start", type=int, default=1)
    ap.add_argument("--config")
    args = ap.parse_args()
    logs = ROOT / "reports" / "results" / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    plan = steps(args.quick, args.skip_llm)
    summary = []
    t_all = time.perf_counter()
    for n, (title, cmd) in enumerate(plan, 1):
        if n < args.start:
            continue
        full = [sys.executable, "-u", str(ROOT / "scripts" / cmd[0])] + cmd[1:]
        if args.config:
            full += ["--config", args.config]
        print(f"\n{'=' * 100}\nSTEP {n}/{len(plan)}: {title}\n  {' '.join(cmd)}\n{'=' * 100}", flush=True)
        t0 = time.perf_counter()
        log_path = logs / f"{n:02d}_{Path(cmd[0]).stem}.log"
        with open(log_path, "w", encoding="utf-8") as log:
            proc = subprocess.Popen(full, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                    encoding="utf-8", errors="replace")
            for line in proc.stdout:
                print(line, end="", flush=True)
                log.write(line)
            proc.wait()
        minutes = (time.perf_counter() - t0) / 60
        ok = proc.returncode == 0
        summary.append((n, title, ok, minutes, log_path.name))
        print(f"\n--> step {n} {'finished' if ok else 'FAILED'} in {minutes:.1f} min (log: {log_path})", flush=True)
    print(f"\n{'=' * 100}\nSUMMARY ({(time.perf_counter() - t_all) / 60:.0f} min)")
    for n, title, ok, minutes, log in summary:
        print(f"  {n}. {'OK    ' if ok else 'FAILED'} {title:<46} {minutes:6.1f} min   logs/{log}")
    failed = [n for n, _, ok, _, _ in summary if not ok]
    if failed:
        print(f"\nSome steps failed. Send the log of step {failed[0]}, or re-run from it: "
              f"python scripts/run_all.py --from {failed[0]}")
    else:
        print("\nAll steps finished. Your results: reports/RESULTS.md")


if __name__ == "__main__":
    main()
