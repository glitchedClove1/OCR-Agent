"""Compare extraction runs on the receipts they have in common (e.g. a --limit 20 run vs a full run).

    python scripts/compare_subset.py results/runs/<full run> results/runs/<n20 run> ...
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

FIELDS = ["total", "subtotal", "tax", "service", "discount", "cash", "change"]


def load(run: Path) -> dict[str, dict]:
    with open(run / "receipts.csv", encoding="utf-8") as f:
        return {r["image_id"]: r for r in csv.DictReader(f)}


def main() -> None:
    runs = [Path(p) for p in sys.argv[1:]]
    data = [load(r) for r in runs]
    common = set.intersection(*(set(d) for d in data))
    print(f"{len(common)} common receipts")
    print(f"{'run':70s} " + " ".join(f"{f[:5]:>6s}" for f in FIELDS) + f" {'itemF1':>7s} {'s/rcpt':>7s} {'s_max':>6s}")
    for run, d in zip(runs, data):
        rows = [d[i] for i in common]
        acc = [sum(r[f"ok_{f}"] == "True" for r in rows) / len(rows) for f in FIELDS]
        tp = sum(int(r["items_tp"]) for r in rows)
        npred = sum(int(r["items_pred"]) for r in rows)
        ngt = sum(int(r["items_gt"]) for r in rows)
        p, rc = (tp / npred if npred else 0), (tp / ngt if ngt else 0)
        f1 = 2 * p * rc / (p + rc) if p + rc else 0
        secs = [float(r["seconds"]) for r in rows]
        print(f"{run.name[:70]:70s} " + " ".join(f"{a:6.0%}" for a in acc) +
              f" {f1:7.2f} {sum(secs) / len(secs):7.1f} {max(secs):6.0f}")


if __name__ == "__main__":
    main()
