#!/usr/bin/env python
"""Route each clip to a wideband or narrowband (phone) calibration by its high-band energy.

The calibrated AASIST-ASVspoof5 detector shifts on 8 kHz phone audio, so a calibration fitted
on clean audio calls many genuine phone voices "likely synthetic". This experiment:

1. Measures ``high_band_db`` (4.5-7.5 kHz vs 0.3-3.4 kHz power density) on the seeded 10 %
   ASVspoof 5 dev subset, clean and after the simulated 8 kHz mu-law round trip
   (cached in ``high_band_db.tsv``: utterance ids and two numbers, no audio).
2. Chooses the routing threshold on ``dev_calibration`` speakers only.
3. On ``dev_report`` speakers, compares the verdict shares of three systems, per condition:
   the wideband calibration for everything (the app before this change), routing by the
   threshold, and an oracle that knows the condition.

Calibrations come from the existing probes (both fitted on dev_calibration):
wideband = experiments/fusion/asvspoof5_dev_probe, narrowband = ..._mulaw_probe.

    TRUSTVOICE_DATA_ROOT=/data python scripts/bandwidth_routing.py [--workers 4]
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import calibrate_fuse as cf  # noqa: E402

from research.evaluation import asvspoof5_metrics as a5  # noqa: E402
from research.inference.analyze import Calibration  # noqa: E402

SUBSET = ROOT / "experiments/baseline/aasist_pretrained/asvspoof5_dev_subset10_seed1234.txt"
BASE = ROOT / "experiments/baseline/aasist_asvspoof5_pretrained"
SCORES = {
    "clean": BASE / "asvspoof5_dev_subset10/scores.txt",
    "mulaw": BASE / "asvspoof5_dev_mulaw_subset10/scores.txt",
}
PROBES = {
    "wideband": ROOT / "experiments/fusion/asvspoof5_dev_probe/results.json",
    "narrowband": ROOT / "experiments/fusion/asvspoof5_dev_mulaw_probe/results.json",
}
OUT = ROOT / "experiments/fusion/asvspoof5_dev_bandwidth_routing"
TRUE_BAND = {"clean": "wideband", "mulaw": "narrowband"}


def _features(path: str) -> tuple[float, float]:
    import soundfile as sf

    from research.preprocessing.degradation import mulaw_roundtrip
    from research.preprocessing.quality import high_band_db

    x, sr = sf.read(path, dtype="float32", always_2d=True)
    x = x.mean(axis=1)
    return high_band_db(x, sr), high_band_db(mulaw_roundtrip(x[None], sr)[0], sr)


def measure(audio_dir: Path, ids: list[str], workers: int, cache: Path) -> dict[str, dict]:
    if cache.exists():
        rows = [ln.split("\t") for ln in cache.read_text().splitlines()[1:]]
        return {u: {"clean": float(c), "mulaw": float(m)} for u, c, m in rows}
    t0 = time.time()
    with ProcessPoolExecutor(workers) as ex:
        vals = list(ex.map(_features, [str(audio_dir / f"{u}.flac") for u in ids], chunksize=64))
    print(f"measured {len(ids)} files x 2 conditions in {(time.time() - t0) / 60:.1f} min")
    cache.write_text(
        "utt\tclean_high_band_db\tmulaw_high_band_db\n"
        + "".join(f"{u}\t{c:.3f}\t{m:.3f}\n" for u, (c, m) in zip(ids, vals, strict=True))
    )
    return {u: {"clean": c, "mulaw": m} for u, (c, m) in zip(ids, vals, strict=True)}


def calibration(band: str) -> Calibration:
    r = json.loads(PROBES[band].read_text())["track1"]["aasist5"]
    (a,), b = r["calibration"]["w"], r["calibration"]["b"]
    vb = r["verdict_band"]
    return Calibration(a, b, r["cal_eer_threshold_llr"], vb["genuine_above_llr"],
                       vb["synthetic_below_llr"], str(PROBES[band].relative_to(ROOT)))  # fmt: skip


def choose_threshold(wide: np.ndarray, narrow: np.ndarray) -> dict:
    """Midpoint of the gap if the calibration speakers separate; else the min-error cut."""
    if narrow.max() < wide.min():
        thr, how = (narrow.max() + wide.min()) / 2, "midpoint of the gap between conditions"
    else:
        cand = np.unique(np.concatenate([wide, narrow]))
        err = [(narrow >= t).sum() + (wide < t).sum() for t in cand]
        thr, how = float(cand[int(np.argmin(err))]), "minimum routing errors (conditions overlap)"
    return {
        "threshold_db": round(float(thr), 2),
        "rule": "narrowband if high_band_db < threshold_db",
        "how": how,
        "calibration_wideband_db": {"min": round(float(wide.min()), 2),
                                    "p1": round(float(np.percentile(wide, 1)), 2),
                                    "median": round(float(np.median(wide)), 2)},
        "calibration_narrowband_db": {"median": round(float(np.median(narrow)), 2),
                                      "p99": round(float(np.percentile(narrow, 99)), 2),
                                      "max": round(float(narrow.max()), 2)},
    }  # fmt: skip


def shares(votes: list[str]) -> dict[str, float]:
    v = np.array(votes)
    kinds = ("genuine", "inconclusive", "synthetic")
    return {k: round(100 * float((v == k).mean()), 2) for k in kinds}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    data = Path(os.environ.get("TRUSTVOICE_DATA_ROOT", "")) / "ASVspoof5"
    if not (data / "flac_D").is_dir():
        raise SystemExit("set TRUSTVOICE_DATA_ROOT (needs ASVspoof5/flac_D)")
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    ids = SUBSET.read_text().split()
    feats = measure(data / "flac_D", ids, args.workers, OUT / "high_band_db.tsv")

    spk = cf.track1_speakers(data / "protocols")
    part = cf.speaker_part(cf.SPLIT)
    split = {p: [u for u in ids if part.get(spk[u]) == p] for p in cf.PARTS}
    missing = [u for u in ids if feats[u]["clean"] is None or feats[u]["mulaw"] is None]
    if missing:
        raise SystemExit(f"{len(missing)} files without a high-band value, e.g. {missing[:3]}")

    cal_ids = split["dev_calibration"]
    routing = choose_threshold(np.array([feats[u]["clean"] for u in cal_ids]),
                               np.array([feats[u]["mulaw"] for u in cal_ids]))  # fmt: skip
    thr = routing["threshold_db"]
    rep = split["dev_report"]
    routing["report_routing_errors"] = {
        "clean_sent_to_narrowband": int(sum(feats[u]["clean"] < thr for u in rep)),
        "mulaw_sent_to_wideband": int(sum(feats[u]["mulaw"] >= thr for u in rep)),
        "n_per_condition": len(rep),
    }

    cals = {b: calibration(b) for b in PROBES}
    scores = {c: cf.read_cm(p) for c, p in SCORES.items()}
    results = {}
    for cond in SCORES:
        systems = {
            "wideband_calibration_only": lambda u, cond=cond: "wideband",
            "routed_by_high_band_db": lambda u, cond=cond: (
                "narrowband" if feats[u][cond] < thr else "wideband"
            ),
            "oracle_condition": lambda u, cond=cond: TRUE_BAND[cond],
        }
        results[cond] = {}
        for name, route in systems.items():
            votes = {"bonafide": [], "spoof": []}
            llr = {"bonafide": [], "spoof": []}
            for u in rep:
                key, s = scores[cond][u]
                c = cals[route(u)]
                llr[key].append(c.llr(s))
                votes[key].append(c.vote(c.llr(s)))
            t1 = a5.track1(np.array(llr["bonafide"]), np.array(llr["spoof"]))
            results[cond][name] = {
                "percent_of_bonafide": shares(votes["bonafide"]),
                "percent_of_spoof": shares(votes["spoof"]),
                "act_dcf": round(t1["act_dcf"], 4),
                "min_dcf": round(t1["min_dcf"], 4),
            }
    out = {
        "experiment": "bandwidth-routed calibration for aasist5 "
        "(wideband vs simulated 8 kHz mu-law)",
        "note": "mu-law is a SIMULATION (8 kHz G.711 round trip), not real call audio",
        "subset": str(SUBSET.relative_to(ROOT)),
        "speaker_split": str(cf.SPLIT.relative_to(ROOT)),
        "feature": "research.preprocessing.quality.high_band_db (4.5-7.5 kHz vs 0.3-3.4 kHz)",
        "calibrations": {b: c.source for b, c in cals.items()},
        "routing": routing,
        "n_report": {"bonafide": sum(scores["clean"][u][0] == "bonafide" for u in rep),
                     "spoof": sum(scores["clean"][u][0] == "spoof" for u in rep)},
        "report": results,
        "wall_s": round(time.time() - t0, 1),
    }  # fmt: skip
    (OUT / "results.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
