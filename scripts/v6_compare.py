"""Compare the short v6 runs by the rule in docs/podonos_submission_plan.md.

A change is kept if the mean equal error rate over hard1's four sources falls by at least 1 point
and the In-the-Wild equal error rate rises by at most 1 point, both against v6_base.

    python scripts/v6_compare.py --runs v6_replay v6_indian v6_copies
"""

import argparse
import csv
import math
from pathlib import Path

import numpy as np
from a12_analysis import eer_pct

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "experiments/ssl_cm"


def read(path: Path) -> list[dict]:
    with open(path) as f:
        return list(csv.DictReader(f, delimiter="\t"))


def eer(rows: list[dict]) -> float:
    z = np.array([float(r["logit"]) for r in rows])
    fake = np.array([r["fake"] == "1" for r in rows])
    return eer_pct(-z[~fake], -z[fake])  # eer_pct expects real clips to score higher


def hard1(run: str) -> dict | None:
    """Equal error rate per source, and their mean; None until every clip is scored."""
    info = {r["file"]: r for r in read(ROOT / "experiments/hard_test/hard1.tsv")}
    path = RUNS / run / "hard1/scores.tsv"
    rows = read(path) if path.exists() else []
    if {r["id"] for r in rows} != set(info) or len(rows) != len(info):
        return None
    assert all(
        math.isfinite(float(r["logit"])) and r["fake"] == info[r["id"]]["fake"] for r in rows
    )
    out = {}
    for s in sorted({r["source"] for r in info.values()}):
        out[s] = eer([r for r in rows if info[r["id"]]["source"] == s])
    out["mean"] = round(float(np.mean(list(out.values()))), 2)
    replayed = [r for r in rows if "replay" in info[r["id"]]["kind"]]
    if replayed:
        out["(echofake replayed)"] = eer(replayed)
    return out


def itw(run: str) -> float | None:
    path = RUNS / run / "itw"
    return eer(read(path / "scores.tsv")) if (path / "results.json").exists() else None


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs", nargs="+", required=True)
    a = ap.parse_args()
    base_h, base_i = hard1("v6_base"), itw("v6_base")
    for run in ["v6_base", *a.runs]:
        h, i = hard1(run), itw(run)
        print(run, "hard1", h, "| In-the-Wild", i)
        if run != "v6_base" and None not in (h, i, base_h, base_i):
            kept = base_h["mean"] - h["mean"] >= 1 and i - base_i <= 1
            print(
                "   change",
                round(h["mean"] - base_h["mean"], 2),
                round(i - base_i, 2),
                "keep" if kept else "drop",
            )


if __name__ == "__main__":
    main()
