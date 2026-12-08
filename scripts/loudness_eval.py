#!/usr/bin/env python
"""Level correction before scoring: does it fix quiet / loud input without hurting the rest?

1. Level range: active speech level (``research.preprocessing.loudness``) of the first 64,600
   samples of 1,000 bona fide + 1,000 spoof ASVspoof 5 ``dev_calibration`` trials (seed 1234);
   range = 1st..99th percentile of both together. Written to
   ``experiments/robustness/loudness/level_range.json`` (the app reads it from there).
2. Variants, scored on the scenario-bench trials (200 + 200 ``dev_report``, plus pilot1) for
   both detectors, one crop as in ``scripts/scenario_eval.py``:
   - ``none``: as now;
   - ``range``: clips outside the range moved to its nearest edge, others unchanged;
   - ``always``: every clip set to the range midpoint level; its votes use the calibrations
     refitted on level-corrected scores (``LEVEL_PROBES``), the others the original ones.
3. Conditions: bench scenarios plus extra gains applied after them (``quiet15``: -15 dB,
   ``loud10``: +10 dB with clipping, ``quiet30``: the bench's ``quiet``), and the bench's
   ``car_bluetooth`` (room, pink noise at 10 dB, Bluetooth mSBC) and the illustrative phone
   device profiles ``dev_*`` (``research.preprocessing.scenarios``).

Outputs ``experiments/robustness/loudness/<condition>.tsv`` (resumable) and ``results.json``.

    TRUSTVOICE_DATA_ROOT=/data python scripts/loudness_eval.py
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import zlib
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import calibrate_fuse as cf  # noqa: E402
import scenario_eval as se  # noqa: E402

from research.preprocessing.loudness import LevelRange, active_level_db, correct_level  # noqa: E402
from research.preprocessing.scenarios import apply, gain_db  # noqa: E402

OUT = ROOT / "experiments/robustness/loudness"
RANGE_FILE = OUT / "level_range.json"
WIN = 64600
# condition -> (bench scenario, extra gain in dB applied after it, or None)
CONDITIONS = {
    "clean": ("clean", None),
    "quiet15": ("clean", -15.0),
    "quiet30": ("quiet", None),
    "loud10": ("clean", 10.0),
    "clipped": ("clipped", None),
    "gsm_fr": ("gsm_fr", None),
    "babble_snr10": ("babble_snr10", None),
    "short_2s": ("short_2s", None),
    "car_bluetooth": ("car_bluetooth", None),
    "dev_budget_mic": ("dev_budget_mic", None),
    "dev_noise_suppression": ("dev_noise_suppression", None),
    "dev_agc": ("dev_agc", None),
    "dev_flagship_isolation": ("dev_flagship_isolation", None),
}
VARIANTS = ("none", "range", "always")


def measure_range(data_root: Path) -> dict:
    d = data_root / "ASVspoof5"
    part = cf.speaker_part(cf.SPLIT)
    rows = [ln.split() for ln in (d / "protocols/ASVspoof5.dev.track_1.tsv").open()]
    rng = np.random.default_rng(se.SEED)
    levels = {}
    for key in ("bonafide", "spoof"):
        pool = sorted(r[1] for r in rows if r[8] == key and part.get(r[0]) == "dev_calibration")
        pick = [pool[i] for i in sorted(rng.choice(len(pool), 1000, replace=False))]
        lv = [active_level_db(sf.read(str(d / "flac_D" / f"{u}.flac"))[0][:WIN]) for u in pick]
        levels[key] = np.array([v for v in lv if v is not None])
    both = np.concatenate(list(levels.values()))
    pct = lambda a, q: round(float(np.percentile(a, q)), 2)  # noqa: E731
    return {
        "low_db": pct(both, 1),
        "high_db": pct(both, 99),
        "measure": "active level (loudness.active_level_db), first 64,600 samples",
        "data": "ASVspoof 5 dev_calibration speakers, 1,000 bona fide + 1,000 spoof, seed 1234",
        "rule": "1st..99th percentile of both classes together",
        "percentiles": {
            k: {str(q): pct(v, q) for q in (1, 5, 50, 95, 99)} for k, v in levels.items()
        },  # fmt: skip
    }


def condition_audio(cond: str, x: np.ndarray, utt: str, ctx) -> np.ndarray:
    scen, extra = CONDITIONS[cond]
    y = np.clip(apply(scen, x, zlib.crc32(f"{utt}|{scen}|{se.SEED}".encode()), ctx), -1, 1)
    return gain_db(y, extra) if extra is not None else y


def variant_audio(v: str, y: np.ndarray, rng: LevelRange) -> tuple[np.ndarray, float]:
    crop = y[:WIN]
    if v == "none":
        return crop, 0.0
    if v == "range":
        out, c = correct_level(crop, rng)
        return out, c.gain_db
    mid = (rng.low_db + rng.high_db) / 2
    out, c = correct_level(crop, LevelRange(mid, mid))
    return out, c.gain_db


def run(cond, trials, ctx, scorers, rng: LevelRange) -> None:
    path = OUT / f"{cond}.tsv"
    cols = ["utt", "key", "speaker", "high_band_db"]
    cols += [f"{v}_{x}" for v in VARIANTS for x in ("gain_db", "aasist5", "w2v2_aasist")]
    done = set()
    if path.exists():
        good = [ln for ln in path.read_text().splitlines() if len(ln.split("\t")) == len(cols)]
        path.write_text("".join(ln + "\n" for ln in good))
        done = {ln.split("\t")[0] for ln in good[1:]}
    else:
        path.write_text("\t".join(cols) + "\n")
    with path.open("a") as fh:
        for utt, key, spk, p in trials:
            if utt in done:
                continue
            y = condition_audio(cond, se.load16(p), utt, ctx)
            hb = se.high_band_db(y, se.SR)  # level-invariant
            vals, cache = [], {}
            for v in VARIANTS:
                z, g = variant_audio(v, y, rng)
                if g == 0.0 and "none" in cache:  # unchanged audio: same scores
                    s = cache["none"]
                else:
                    s = scorers.score(z)
                cache.setdefault(v, s)
                vals += [f"{g}", f"{s[0]:.6f}", f"{s[1]:.6f}"]
            fh.write("\t".join([utt, key, spk, str(hb)] + vals) + "\n")
            fh.flush()
    print(f"{cond}: done", flush=True)


OLD_PROBES = {
    "wideband": "experiments/fusion/asvspoof5_dev_probe/results.json",
    "narrowband": "experiments/fusion/asvspoof5_dev_mulaw_probe/results.json",
}
LEVEL_PROBES = {
    "wideband": "experiments/fusion/asvspoof5_dev_level_probe/results.json",
    "narrowband": "experiments/fusion/asvspoof5_dev_mulaw_level_probe/results.json",
}


def calibrations_for(variant: str) -> dict:
    """aasist5 votes use the calibration fitted on matching scores: level-corrected ("always",
    when its refit exists) or unchanged ("none", "range")."""
    from research.inference.analyze import load_calibration

    cals = se.calibrations()
    probes = LEVEL_PROBES if variant == "always" else OLD_PROBES
    if all((ROOT / p).exists() for p in probes.values()):
        cals["aasist5"] = {b: load_calibration("aasist5", b, rel) for b, rel in probes.items()}
    return cals


def summarise(cond, thr_db) -> dict:
    lines = (OUT / f"{cond}.tsv").read_text().splitlines()
    head = lines[0].split("\t")
    rows = [dict(zip(head, ln.split("\t"), strict=True)) for ln in lines[1:]]
    out = {}
    for v in VARIANTS:
        conv = [[r["utt"], r["key"], r["speaker"], r["high_band_db"],
                 r[f"{v}_aasist5"], r[f"{v}_w2v2_aasist"]] for r in rows]  # fmt: skip
        res = se.evaluate(conv, calibrations_for(v), thr_db)
        asv = [r for r in rows if not r["utt"].startswith("pilot1_")]
        res["clips_changed_pct"] = round(
            100 * float(np.mean([float(r[f"{v}_gain_db"]) != 0.0 for r in asv])), 1
        )
        out[v] = res
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--conditions", nargs="*", default=list(CONDITIONS))
    ap.add_argument("--threads", type=int, default=os.cpu_count())
    ap.add_argument("--report-only", action="store_true")
    args = ap.parse_args()
    if not os.environ.get("TRUSTVOICE_DATA_ROOT"):
        raise SystemExit("set TRUSTVOICE_DATA_ROOT")
    data_root = Path(os.environ["TRUSTVOICE_DATA_ROOT"])
    OUT.mkdir(parents=True, exist_ok=True)
    if not RANGE_FILE.exists():
        RANGE_FILE.write_text(json.dumps(measure_range(data_root), indent=2) + "\n")
    spec = json.loads(RANGE_FILE.read_text())
    rng = LevelRange(spec["low_db"], spec["high_db"], str(RANGE_FILE.relative_to(ROOT)))
    print(f"level range {rng.low_db} .. {rng.high_db} dBFS", flush=True)
    trials, babble_paths = se.sample_trials(data_root, 200)
    trials += se.pilot_trials(data_root)
    if not args.report_only:
        ctx = {"babble": [se.load16(p) for p in babble_paths]}
        scorers = se.Scorers(args.threads)
        for cond in args.conditions:
            run(cond, trials, ctx, scorers, rng)
    thr_db, _ = se.load_band_threshold()
    want = len(trials)
    res = {}
    for cond in CONDITIONS:
        p = OUT / f"{cond}.tsv"
        if p.exists() and len(p.read_text().splitlines()) - 1 >= want:
            res[cond] = summarise(cond, thr_db)
            a = {v: res[cond][v]["aasist5"]["min_dcf"] for v in VARIANTS}
            print(cond, "aasist5 minDCF", a, flush=True)
    (OUT / "results.json").write_text(json.dumps({
        "experiment": "level correction before scoring",
        "level_range": spec,
        "variants": {"none": "unchanged",
                     "range": "outside the range -> nearest edge; inside unchanged",
                     "always": "every clip to the range midpoint; aasist5 votes use calibrations "
                               "refitted on level-corrected scores (LEVEL_PROBES)"},
        "conditions": {k: {"scenario": s, "extra_gain_db": g} for k, (s, g) in CONDITIONS.items()},
        "note": "SIMULATIONS; one crop per clip as in scripts/scenario_eval.py",
        "results": res,
    }, indent=2) + "\n")  # fmt: skip


if __name__ == "__main__":
    main()
