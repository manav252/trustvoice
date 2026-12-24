#!/usr/bin/env python
"""Accuracy of a run on ``hard1`` (scripts/build_hard_test.py) at its own fixed threshold.

Accuracy here is the mean of the shares of real and of fake clips called right, so slices with
different real/fake counts compare; Podonos is 50/50, so there it equals plain accuracy. Writes
``experiments/ssl_cm/<run>/hard1/report.json``.

    python scripts/hard_test_report.py --run v1_fixed --threshold threshold.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--run", required=True)
    ap.add_argument("--threshold", default="threshold_jan.json", help="file in the run's folder")
    a = ap.parse_args()
    run = ROOT / "experiments/ssl_cm" / a.run
    t = json.loads((run / a.threshold).read_text())["threshold_logit"]
    lines = (ROOT / "experiments/hard_test/hard1.tsv").read_text().splitlines()
    head = lines[0].split("\t")
    man = {r[0]: dict(zip(head, r, strict=True)) for r in (ln.split("\t") for ln in lines[1:])}
    z = {}
    for ln in (run / "hard1/scores.tsv").read_text().splitlines()[1:]:
        f, _, _, s = ln.split("\t")
        z[f] = float(s)
    if set(z) != set(man):
        raise SystemExit(f"{len(z)} clips scored, {len(man)} in the manifest")
    keys = list(man)
    s, y = np.array([z[k] for k in keys]), np.array([man[k]["fake"] == "1" for k in keys])

    def stat(m: np.ndarray) -> dict:
        fa, miss = float((s[m & ~y] > t).mean()), float((s[m & y] <= t).mean())
        return {"n_real": int((m & ~y).sum()), "n_fake": int((m & y).sum()),
                "accuracy_pct": round(100 - 50 * (fa + miss), 2),
                "real_called_fake_pct": round(100 * fa, 2),
                "fake_missed_pct": round(100 * miss, 2)}  # fmt: skip

    res = {"threshold_logit": t, "all": stat(np.ones(len(keys), bool))}
    for col in ("source", "length", "track", "codec"):
        for v in sorted({man[k][col] for k in keys}):
            res[f"{col}={v}"] = stat(np.array([man[k][col] == v for k in keys]))
    hindi = np.array([man[k]["kind"].startswith("hindi/") for k in keys])
    res["ML-ITW Hindi"] = stat(hindi)
    replay = np.array([man[k]["kind"].startswith("replay") for k in keys])
    res["EchoFake replayed"] = stat(replay)
    (run / "hard1/report.json").write_text(json.dumps(res, indent=1) + "\n")
    for k, v in res.items():
        print(k, v)


if __name__ == "__main__":
    main()
