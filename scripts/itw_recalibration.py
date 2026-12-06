#!/usr/bin/env python
"""Can a real-world calibration fix the In-the-Wild false alarms? Speaker-disjoint test.

With the ASVspoof 5 calibration, aasist5 calls about 55-59 % of In-the-Wild real voices
"likely synthetic" (``scripts/veto_crosscorpus.py --corpus itw``, ``scripts/itw_app_path.py``).
Here the three-way band is refitted on In-the-Wild itself, on some speakers, and measured on
the others. The calibration is affine, so it cannot change the ranking: refitting only moves the
two thresholds (``synthetic_below``: 5 % quantile of calibration bona fide; ``genuine_above``:
95 % quantile of calibration spoofs, as in ``calibrate_fuse.verdict_band``). The question is
what detection is left once real voices are protected again.

Design:

- scores: aasist5 on the seeded 10 % In-the-Wild subset (official scorer, one 4 s crop per clip,
  ``experiments/baseline/aasist_asvspoof5_pretrained/in_the_wild_subset10/scores.txt``);
- ``--repeats`` random splits of the 54 speakers into a calibration half and a test half
  (seeded); every rate is measured on the test half only; reported as the median and the
  2.5-97.5 percentile range over splits (speaker sampling is the main source of variation);
- frozen: the app's ASVspoof 5 calibration and band, applied unchanged to the same test halves;
- learning curve: the low threshold fitted on the bona fide clips of only ``k`` calibration
  speakers (the spoof side always uses the whole calibration half), to show how much real-world
  genuine speech a recalibration needs.

Nothing here changes the app.
Output: ``experiments/realworld/in_the_wild_recalibration/results.json``.

    TRUSTVOICE_DATA_ROOT=/data python scripts/itw_recalibration.py [--repeats 200]
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import calibrate_fuse as cf  # noqa: E402

from research.evaluation.metrics import compute_eer  # noqa: E402
from research.inference.analyze import load_calibration  # noqa: E402

SCORES = "experiments/baseline/aasist_asvspoof5_pretrained/in_the_wild_subset10/scores.txt"
OUT = ROOT / "experiments/realworld/in_the_wild_recalibration/results.json"
RATE = 0.05
SEED = 1234
K_SPEAKERS = (1, 2, 3, 5, 10)


def band_raw(cal_b: np.ndarray, cal_s: np.ndarray, rate: float = RATE) -> tuple[float, float]:
    """(lo, hi) raw-score thresholds, as ``calibrate_fuse.verdict_band`` fits them."""
    hi = float(np.quantile(cal_s, 1 - rate))
    lo = float(np.quantile(cal_b, rate))
    if lo > hi:
        lo = hi = float(compute_eer(cal_b, cal_s)[1])
    return lo, hi


def outcome(score: np.ndarray, is_b: np.ndarray, lo: float, hi: float) -> dict[str, float]:
    syn, gen = score < lo, score >= hi
    b, s = is_b, ~is_b
    return {
        "bonafide_called_synthetic_pct": 100 * float(syn[b].mean()),
        "bonafide_called_genuine_pct": 100 * float(gen[b].mean()),
        "spoof_detected_pct": 100 * float(syn[s].mean()),
        "spoof_called_genuine_pct": 100 * float(gen[s].mean()),
    }


def summarise(rows: list[dict[str, float]]) -> dict[str, dict[str, float]]:
    out = {}
    for k in rows[0]:
        v = np.array([r[k] for r in rows if not np.isnan(r[k])])
        out[k] = {
            "median": round(float(np.median(v)), 2),
            "p2.5": round(float(np.percentile(v, 2.5)), 2),
            "p97.5": round(float(np.percentile(v, 97.5)), 2),
        }
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--repeats", type=int, default=200)
    args = ap.parse_args()
    if not os.environ.get("TRUSTVOICE_DATA_ROOT"):
        raise SystemExit("set TRUSTVOICE_DATA_ROOT")
    with (Path(os.environ["TRUSTVOICE_DATA_ROOT"]) / "InTheWild/meta.csv").open() as fh:
        speaker = {r["file"]: r["speaker"] for r in csv.DictReader(fh)}
    cm = cf.read_cm(ROOT / SCORES)
    utts = sorted(cm)
    score = np.array([cm[u][1] for u in utts])
    is_b = np.array([cm[u][0] == "bonafide" for u in utts])
    spk = np.array([speaker[u] for u in utts])
    speakers = np.unique(spk)

    cal = load_calibration("aasist5")
    # the app's band in raw-score units (llr = a * score + b, a > 0)
    frozen = (
        (cal.synthetic_below_llr - cal.b) / cal.a,
        (cal.genuine_above_llr - cal.b) / cal.a,
    )
    rng = np.random.default_rng(SEED)
    res = {"frozen": [], "refit": [], **{f"refit_k{k}": [] for k in K_SPEAKERS}}
    refit_thr = []
    for _ in range(args.repeats):
        perm = rng.permutation(speakers)
        cal_spk = perm[: len(perm) // 2]
        in_cal = np.isin(spk, cal_spk)
        test = ~in_cal
        res["frozen"].append(outcome(score[test], is_b[test], *frozen))
        lo, hi = band_raw(score[in_cal & is_b], score[in_cal & ~is_b])
        refit_thr.append((lo, hi))
        res["refit"].append(outcome(score[test], is_b[test], lo, hi))
        bona_spk = [s for s in cal_spk if (is_b & (spk == s)).any()]
        for k in K_SPEAKERS:
            few = np.isin(spk, rng.choice(bona_spk, size=min(k, len(bona_spk)), replace=False))
            lo_k, hi_k = band_raw(score[few & is_b], score[in_cal & ~is_b])
            res[f"refit_k{k}"].append(outcome(score[test], is_b[test], lo_k, hi_k))

    eer, _ = compute_eer(score[is_b], score[~is_b])
    thr = np.array(refit_thr)
    out = {
        "experiment": "In-the-Wild: frozen ASVspoof 5 band vs a band refitted on held-out "
        "In-the-Wild speakers (aasist5)",
        "scores": SCORES,
        "n": {
            "bonafide": int(is_b.sum()),
            "spoof": int((~is_b).sum()),
            "speakers": int(speakers.size),
        },  # fmt: skip
        "eer_percent_all": round(100 * float(eer), 2),
        "rate": RATE,
        "repeats": args.repeats,
        "seed": SEED,
        "frozen_band_raw": [round(x, 4) for x in frozen],
        "refit_band_raw_median": [round(float(x), 4) for x in np.median(thr, axis=0)],
        "summary": "median and 2.5-97.5 percentile over speaker-disjoint half splits, "
        "test half only",
        "results": {k: summarise(v) for k, v in res.items()},
        "caveats": [
            "one 4 s crop per clip (official scorer), not the app's windowed median",
            "In-the-Wild is evaluation-only here; a band refitted on it is an experiment, "
            "not the app's calibration",
            "54 speakers with very uneven clip counts: intervals reflect speaker sampling",
        ],
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=2) + "\n")
    for k, v in out["results"].items():
        print(f"{k:10s}", {m: (x["median"], x["p2.5"], x["p97.5"]) for m, x in v.items()})


if __name__ == "__main__":
    main()
