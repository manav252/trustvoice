#!/usr/bin/env python
"""Shortcut audit: can one trivial feature tell bona fide from spoof in our evaluation data?

Follows Müller, Kawa et al., "Right for the Wrong Reasons: Trivial Shortcuts in Audio Deepfake
Datasets" (arXiv 2612.07089, AAAI 2027): their Eq. 1 band classifier with the EER read off the
ROC convex hull (``research.evaluation.shortcuts``), fitted on the whole set as in the paper
("in-sample"; a diagnostic, not a detector). Differences from the paper, so numbers are close
but not identical:

- silence comes from an energy gate (20 ms frames more than 40 dB below the clip's loudest
  frames), not the WebRTC VAD;
- band edges are searched on 200 quantiles, not every value;
- we audit our seeded 10 % subsets, not the full corpora.

Features per clip (whole file, mono at the file's rate): ``duration_s``; ``lufs`` (BS.1770
integrated loudness); ``level_db`` (active speech level, the measure the app's level correction
uses); ``lead_sil_s`` / ``trail_sil_s``; ``sil_ratio``.

For ASVspoof 5 we also report a held-out check: the band is chosen on ``dev_calibration``
speakers and its error rates measured on ``dev_report`` speakers.

Outputs ``experiments/shortcuts/<set>/{features.tsv,results.json}``.

    TRUSTVOICE_DATA_ROOT=/data python scripts/shortcut_audit.py --set asvspoof5_dev_subset10
"""

from __future__ import annotations

import argparse
import csv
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

from research.evaluation.shortcuts import band_rule_eer, integrated_loudness  # noqa: E402
from research.preprocessing.loudness import active_level_db  # noqa: E402

BASE = ROOT / "experiments/baseline/aasist_pretrained"
SETS = {
    "asvspoof5_dev_subset10": BASE / "asvspoof5_dev_subset10_seed1234.txt",
    "in_the_wild_subset10": BASE / "in_the_wild_subset10_seed1234.txt",
}
FEATURES = ("duration_s", "lufs", "level_db", "lead_sil_s", "trail_sil_s", "sil_ratio")
SIL_DB = 40.0
FRAME_S = 0.02
# arXiv 2612.07089 Tables 1-2 (raw, untrimmed corpora), for reference only
PAPER = {
    "asvspoof5_dev_subset10": {"duration_s": 46.5, "lufs": 44.4, "lead_sil_s": 46.0,
                               "trail_sil_s": 48.7, "sil_ratio": 43.3},
    "in_the_wild_subset10": {"duration_s": 41.7, "lufs": 36.5, "lead_sil_s": 29.3,
                             "trail_sil_s": 39.2, "sil_ratio": 46.0},
}  # fmt: skip


def trials_for(name: str, data: Path) -> list[tuple[str, str, str, str, Path]]:
    """-> [(utt, speaker, key, part, path)]."""
    keep = set(SETS[name].read_text().split())
    if name.startswith("asvspoof5"):
        d = data / "ASVspoof5"
        part = cf.speaker_part(cf.SPLIT)
        rows = [ln.split() for ln in (d / "protocols/ASVspoof5.dev.track_1.tsv").open()]
        return [(r[1], r[0], r[8], str(part.get(r[0])), d / "flac_D" / f"{r[1]}.flac")
                for r in rows if r[1] in keep]  # fmt: skip
    d = data / "InTheWild"
    with (d / "meta.csv").open() as fh:
        rows = list(csv.DictReader(fh))
    lab = {"bona-fide": "bonafide", "spoof": "spoof"}
    return [(r["file"], r["speaker"], lab[r["label"]], "-", d / "wavs" / r["file"])
            for r in rows if r["file"] in keep]  # fmt: skip


def features(path: Path) -> dict[str, float]:
    x, sr = sf.read(str(path))
    if x.ndim > 1:
        x = x.mean(axis=1)
    frame = int(round(FRAME_S * sr))
    n = x.size // frame
    ms = np.mean(x[: n * frame].reshape(n, frame) ** 2, axis=1) if n else np.zeros(1)
    db = 10 * np.log10(np.maximum(ms, 1e-20))
    voiced = db >= np.percentile(db, 95) - SIL_DB
    idx = np.flatnonzero(voiced)
    dur = x.size / sr
    lufs = integrated_loudness(x, sr)
    x16 = x  # active_level_db only needs frames; its 20 ms frame is defined at 16 kHz
    if sr != 16000:
        from research.preprocessing.transforms import resample

        x16 = resample(x[None], sr, 16000)[0]
    lvl = active_level_db(x16)
    return {
        "duration_s": dur,
        "lufs": float("nan") if lufs is None else lufs,
        "level_db": float("nan") if lvl is None else lvl,
        "lead_sil_s": float(idx[0] * FRAME_S) if idx.size else dur,
        "trail_sil_s": float((n - 1 - idx[-1]) * FRAME_S) if idx.size else dur,
        "sil_ratio": float(1 - voiced.mean()),
    }


def held_out(v, bona, cal, rep) -> dict:
    """Band chosen on the calibration half, its error rates on the report half."""
    _, rule = band_rule_eer(v[cal], bona[cal])
    inside = (v >= rule.low) & (v < rule.high)
    says_spoof = inside if rule.inside == "spoof" else ~inside
    m = rep & np.isfinite(v)
    frr = float(np.mean(says_spoof[m & bona]))  # bona fide called spoof
    far = float(np.mean(~says_spoof[m & ~bona]))  # spoof called bona fide
    return {"band": [rule.low, rule.high], "inside": rule.inside,
            "report_frr_percent": round(100 * frr, 2), "report_far_percent": round(100 * far, 2),
            "report_mean_error_percent": round(50 * (frr + far), 2)}  # fmt: skip


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--set", choices=sorted(SETS), default="asvspoof5_dev_subset10")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    if not os.environ.get("TRUSTVOICE_DATA_ROOT"):
        raise SystemExit("set TRUSTVOICE_DATA_ROOT")
    data = Path(os.environ["TRUSTVOICE_DATA_ROOT"])
    out = ROOT / "experiments/shortcuts" / args.set
    out.mkdir(parents=True, exist_ok=True)
    trials = trials_for(args.set, data)
    tsv = out / "features.tsv"
    head = ["utt", "speaker", "key", "part", *FEATURES]
    if not tsv.exists() or tsv.read_text().splitlines()[0].split("\t") != head:
        with ThreadPoolExecutor(args.workers) as pool:
            feats = list(pool.map(lambda t: features(t[4]), trials))
        with tsv.open("w") as fh:
            fh.write("\t".join(head) + "\n")
            for (u, s, k, p, _), f in zip(trials, feats, strict=True):
                fh.write("\t".join([u, s, k, p] + [f"{f[n]:.5f}" for n in FEATURES]) + "\n")
    lines = tsv.read_text().splitlines()
    rows = [dict(zip(head, ln.split("\t"), strict=True)) for ln in lines[1:]]
    bona = np.array([r["key"] == "bonafide" for r in rows])
    prt = np.array([r["part"] for r in rows])
    cal, rep = prt == "dev_calibration", prt == "dev_report"
    res = {}
    for name in FEATURES:
        v = np.array([float(r[name]) for r in rows])
        ok = np.isfinite(v)
        eer, rule = band_rule_eer(v, bona)
        res[name] = {
            "in_sample_band_eer_percent": round(100 * eer, 2),
            "band": [rule.low, rule.high],
            "inside": rule.inside,
            "median": {
                "bonafide": round(float(np.median(v[ok & bona])), 3),
                "spoof": round(float(np.median(v[ok & ~bona])), 3),
            },  # fmt: skip
            "paper_eer_percent": PAPER[args.set].get(name),
        }
        if cal.any() and rep.any():
            res[name]["held_out"] = held_out(v, bona, cal, rep)
        print(f"{name:12s} band EER {res[name]['in_sample_band_eer_percent']:6.2f} %  "
              f"(paper {res[name]['paper_eer_percent']})  medians "
              f"{res[name]['median']}", flush=True)  # fmt: skip
    (out / "results.json").write_text(json.dumps({
        "audit": f"single-feature shortcut EERs (Eq. 1 band rule), {args.set}",
        "method": "arXiv 2612.07089 Eq. 1, EER on the ROC convex hull, fitted in-sample",
        "differences_from_paper": ["energy-gate silence, not WebRTC VAD",
                                   "band edges on 200 quantiles", "seeded 10 % subset"],
        "n": {"bonafide": int(bona.sum()), "spoof": int((~bona).sum())},
        "features": res,
    }, indent=2) + "\n")  # fmt: skip


if __name__ == "__main__":
    main()
