"""Scoring hand-labelled samples: precision with a 95% Wilson confidence interval.

Why Wilson: with 10-50 labels per group, the simple "p +- 1.96 * sqrt(p(1-p)/n)" interval is
badly wrong near 0 or 1 (it can even go below 0 or above 1). The Wilson score interval stays
inside [0, 1] and is reliable for small samples.
"""
import csv
import io
import math
from collections import defaultdict


def wilson(successes, n, z=1.96):
    if n == 0:
        return (0.0, 0.0, 0.0)
    p = successes / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (p, max(0.0, centre - half), min(1.0, centre + half))


def read_sheet(path):
    """Rows of a CSV saved by this project, by VS Code or by Excel (Excel may save in the Windows code page,
    and with ';' as the separator in German or other European regional settings)."""
    raw = path.read_bytes()
    for encoding in ("utf-8-sig", "cp1252"):
        try:
            text = raw.decode(encoding)
            break
        except UnicodeDecodeError:
            continue
    first = text.splitlines()[0] if text else ""
    delimiter = ";" if first.count(";") > first.count(",") else ","
    return list(csv.DictReader(io.StringIO(text, newline=""), delimiter=delimiter))


def score_csv(path, label_column, group_column=None):
    """{group: (correct, labelled, precision, low, high)} over rows whose label column is y or n.

    With a group column, an extra "(all)" entry pools every group.
    """
    counts = defaultdict(lambda: [0, 0])
    for row in read_sheet(path):
        answer = (row.get(label_column) or "").strip().lower()
        if answer not in ("y", "n", "yes", "no"):
            continue
        correct = answer in ("y", "yes")
        groups = ["all"] if not group_column else [row.get(group_column) or "?", "(all)"]
        for g in groups:
            counts[g][0] += correct
            counts[g][1] += 1
    return {g: (c, n, *wilson(c, n)) for g, (c, n) in counts.items()}
