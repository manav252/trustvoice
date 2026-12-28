"""Compare the short v6 runs by the rule in docs/podonos_submission_plan.md.

A change is kept if the mean equal error rate over hard1's four sources falls by at least 1 point
and the In-the-Wild equal error rate rises by at most 1 point, both against v6_base.

    python scripts/v6_compare.py --runs v6_replay v6_indian v6_copies
    python scripts/v6_compare.py --v7 --runs v7_echo v7_indictts
    python scripts/v6_compare.py --v8 --runs v7_echo v8_echolow v8_echoclean

``--v7``: the base is v6_indian, and IndicTTS counts only the languages v7 never trains on.
``--v8``: as --v7, and neither clean English nor short clips may get worse by more than 1 point.
"""

import argparse
import csv
import math
import sys
from pathlib import Path

import numpy as np
from a12_analysis import eer_pct

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "research/training"))
RUNS = ROOT / "experiments/ssl_cm"


def read(path: Path) -> list[dict]:
    with open(path) as f:
        return list(csv.DictReader(f, delimiter="\t"))


def eer(rows: list[dict]) -> float:
    z = np.array([float(r["logit"]) for r in rows])
    fake = np.array([r["fake"] == "1" for r in rows])
    return eer_pct(-z[~fake], -z[fake])  # eer_pct expects real clips to score higher


def held_out(r: dict) -> bool:
    """True for every clip but those of IndicTTS languages in v7's training data."""
    from ssl_cm import V7_HELD_OUT

    return r["source"] != "indictts" or r["kind"] in V7_HELD_OUT


def hard1(run: str, v7: bool = False) -> dict | None:
    """Equal error rate per source, and their mean; None until every clip is scored."""
    info = {r["file"]: r for r in read(ROOT / "experiments/hard_test/hard1.tsv")}
    path = RUNS / run / "hard1/scores.tsv"
    rows = read(path) if path.exists() else []
    if {r["id"] for r in rows} != set(info) or len(rows) != len(info):
        return None
    assert all(
        math.isfinite(float(r["logit"])) and r["fake"] == info[r["id"]]["fake"] for r in rows
    )
    if v7:
        rows = [r for r in rows if held_out(info[r["id"]])]
    out = {}
    for s in sorted({r["source"] for r in info.values()}):
        out[s] = eer([r for r in rows if info[r["id"]]["source"] == s])
    out["mean"] = round(float(np.mean(list(out.values()))), 2)
    replayed = [r for r in rows if "replay" in info[r["id"]]["kind"]]
    if replayed:
        out["(echofake replayed)"] = eer(replayed)
    return out


def real_half(run: str) -> tuple[float, float] | None:
    """v8: equal error rates of clean English against the In-the-Wild fakes, and of short clips."""
    z = {}
    for s in ("clean_en", "itw"):
        if not (RUNS / run / s / "results.json").exists():
            return None
        z |= {(s, r["group"], r["id"]): r for r in read(RUNS / run / s / "scores.tsv")}
    clean = [r for k, r in z.items() if k[0] == "clean_en" or r["fake"] == "1"]
    short = [z[(r["set"], *list(r.values())[1:3])] for r in read(RUNS / "short_clips.tsv")]
    return eer(clean), eer(short)


def itw(run: str) -> float | None:
    path = RUNS / run / "itw"
    return eer(read(path / "scores.tsv")) if (path / "results.json").exists() else None


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--v7", action="store_true")
    ap.add_argument("--v8", action="store_true")
    a = ap.parse_args()
    a.v7 |= a.v8
    base = "v6_indian" if a.v7 else "v6_base"
    base_h, base_i = hard1(base, a.v7), itw(base)
    base_r = real_half(base) if a.v8 else None
    for run in [base, *a.runs]:
        h, i = hard1(run, a.v7), itw(run)
        print(run, "hard1", h, "| In-the-Wild", i)
        real = real_half(run) if a.v8 else None
        if a.v8:
            print("   clean English, short clips", real)
            if None in (real, base_r):
                continue
        if run != base and None not in (h, i, base_h, base_i):
            kept = base_h["mean"] - h["mean"] >= 1 and i - base_i <= 1
            if a.v8:
                kept &= all(n - b <= 1 for n, b in zip(real, base_r, strict=True))
            print(
                "   change",
                round(h["mean"] - base_h["mean"], 2),
                round(i - base_i, 2),
                "keep" if kept else "drop",
            )


if __name__ == "__main__":
    main()
