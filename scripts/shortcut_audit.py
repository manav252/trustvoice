#!/usr/bin/env python
"""Shortcut audit: can one trivial feature tell bona fide from spoof in our evaluation data?

Motivated by "Right for the Wrong Reasons: Trivial Shortcuts in Audio Deepfake Datasets"
(arXiv 2612.07089), which reports that single features such as duration, silence or loudness
separate the classes of public corpora well. The feature definitions below are OUR OWN, not the
paper's (its text was not available when this was written); numbers are not comparable with it.

Features per clip (whole file, 16 kHz mono):

- ``duration_s``;
- ``level_db``: active speech level (``research.preprocessing.loudness.active_level_db``);
- ``lead_sil_s`` / ``trail_sil_s``: silence before the first / after the last 20 ms frame within
  40 dB of the clip's loudest frames (95th percentile of frame energy);
- ``sil_ratio``: share of frames more than 40 dB below that reference.

Single-feature detector: the feature itself (or its negative) used as a score. The sign is
chosen on ``dev_calibration`` speakers; EER is reported on ``dev_report`` speakers, with a
speaker-level bootstrap interval. An EER near 50 % means the feature carries no class
information; low EER means the data has a shortcut a detector could learn.

Output: ``experiments/shortcuts/<set>/features.tsv`` and ``results.json``.

    TRUSTVOICE_DATA_ROOT=/data python scripts/shortcut_audit.py
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import calibrate_fuse as cf  # noqa: E402

from research.evaluation.bootstrap import cluster_bootstrap  # noqa: E402
from research.evaluation.metrics import compute_eer  # noqa: E402
from research.preprocessing.loudness import FRAME, active_level_db  # noqa: E402

SUBSET = ROOT / "experiments/baseline/aasist_pretrained/asvspoof5_dev_subset10_seed1234.txt"
FEATURES = ("duration_s", "level_db", "lead_sil_s", "trail_sil_s", "sil_ratio")
SIL_DB = 40.0


def features(path: Path) -> dict[str, float]:
    x, sr = sf.read(str(path))
    if x.ndim > 1:
        x = x.mean(axis=1)
    if sr != 16000:
        raise SystemExit(f"{path}: expected 16 kHz, got {sr}")
    n = x.size // FRAME
    ms = np.mean(x[: n * FRAME].reshape(n, FRAME) ** 2, axis=1) if n else np.zeros(1)
    db = 10 * np.log10(np.maximum(ms, 1e-20))
    voiced = db >= np.percentile(db, 95) - SIL_DB
    idx = np.flatnonzero(voiced)
    f = FRAME / sr
    lvl = active_level_db(x)
    return {
        "duration_s": x.size / sr,
        "level_db": float("nan") if lvl is None else lvl,
        "lead_sil_s": float(idx[0] * f) if idx.size else x.size / sr,
        "trail_sil_s": float((n - 1 - idx[-1]) * f) if idx.size else x.size / sr,
        "sil_ratio": float(1 - voiced.mean()),
    }


def eer_pct(score: np.ndarray, bona: np.ndarray) -> float:
    return 100 * float(compute_eer(score[bona], score[~bona])[0])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    if not os.environ.get("TRUSTVOICE_DATA_ROOT"):
        raise SystemExit("set TRUSTVOICE_DATA_ROOT")
    d = Path(os.environ["TRUSTVOICE_DATA_ROOT"]) / "ASVspoof5"
    out = ROOT / "experiments/shortcuts/asvspoof5_dev_subset10"
    out.mkdir(parents=True, exist_ok=True)
    keep = set(SUBSET.read_text().split())
    part = cf.speaker_part(cf.SPLIT)
    rows = [ln.split() for ln in (d / "protocols/ASVspoof5.dev.track_1.tsv").open()]
    trials = [(r[1], r[0], r[8], part.get(r[0])) for r in rows if r[1] in keep]
    tsv = out / "features.tsv"
    if not tsv.exists():
        with ThreadPoolExecutor(args.workers) as pool:
            feats = list(pool.map(lambda t: features(d / "flac_D" / f"{t[0]}.flac"), trials))
        with tsv.open("w") as fh:
            fh.write("\t".join(["utt", "speaker", "key", "part", *FEATURES]) + "\n")
            for (u, s, k, p), f in zip(trials, feats, strict=True):
                fh.write("\t".join([u, s, k, str(p)] + [f"{f[n]:.5f}" for n in FEATURES]) + "\n")
    lines = tsv.read_text().splitlines()
    head = lines[0].split("\t")
    data = [dict(zip(head, ln.split("\t"), strict=True)) for ln in lines[1:]]
    key = np.array([r["key"] for r in data])
    prt = np.array([r["part"] for r in data])
    spk = np.array([r["speaker"] for r in data])
    bona = key == "bonafide"
    cal, rep = prt == "dev_calibration", prt == "dev_report"
    res = {}
    for name in FEATURES:
        v = np.array([float(r[name]) for r in data])
        ok = np.isfinite(v)
        sign = 1.0 if eer_pct(v[cal & ok], bona[cal & ok]) <= 50 else -1.0
        s = sign * v
        m = rep & ok
        idx_all = np.flatnonzero(m)

        def stat(j, s=s, ia=idx_all):  # j indexes the report-half trials
            return {"eer_percent": eer_pct(s[ia[j]], bona[ia[j]])}

        res[name] = {
            "direction": "higher = bona fide" if sign > 0 else "lower = bona fide",
            "report_eer_percent": round(eer_pct(s[m], bona[m]), 2),
            "bootstrap": cluster_bootstrap(spk[idx_all], stat, n_boot=1000),
            "median": {
                "bonafide": round(float(np.median(v[ok & bona])), 3),
                "spoof": round(float(np.median(v[ok & ~bona])), 3),
            },
        }
        print(f"{name:12s} report EER {res[name]['report_eer_percent']:6.2f} %  "
              f"medians bona {res[name]['median']['bonafide']} spoof "
              f"{res[name]['median']['spoof']}", flush=True)  # fmt: skip
    (out / "results.json").write_text(json.dumps({
        "audit": "single-feature shortcut EERs, ASVspoof 5 dev seeded 10 % subset",
        "motivation": "arXiv 2612.07089 (feature definitions here are our own)",
        "n": {"dev_calibration": int(cal.sum()), "dev_report": int(rep.sum())},
        "sign_chosen_on": "dev_calibration", "reported_on": "dev_report",
        "bootstrap": "speaker-level, 1000 resamples",
        "features": res,
    }, indent=2) + "\n")  # fmt: skip


if __name__ == "__main__":
    main()
