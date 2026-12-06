#!/usr/bin/env python
"""How the app's verdicts hold up across simulated channels (ASVspoof 5 dev_report speakers).

For each condition (clean, our G.711 mu-law, and the ffmpeg codecs of
``research/preprocessing/codecs.py``) on the same 7,172 dev_report trials of the seeded subset:

- calibration-free separation: EER and minDCF of the raw AASIST-ASVspoof5 scores;
- routing: share of clips the app sends to the phone calibration (``high_band_db`` below the
  committed threshold, measured on the degraded clip);
- the app's three-way verdicts with routing (the current default) and with the clean
  calibration only, plus actDCF of the routed LLRs;
- 95 % speaker-level bootstrap intervals for minDCF and for the two rates that matter most:
  genuine called "likely synthetic" and spoofs called "likely synthetic".

All calibrations and thresholds are fixed (fitted on dev_calibration); nothing is fitted here.
Scores come from one 4.04 s crop per utterance (the official evaluation input), whereas the
app takes the median over windows; routing likewise uses the whole clip here.

    TRUSTVOICE_DATA_ROOT=/data python scripts/codec_eval.py
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import calibrate_fuse as cf  # noqa: E402
from bandwidth_routing import calibration  # noqa: E402

from research.evaluation import asvspoof5_metrics as a5  # noqa: E402
from research.evaluation.bootstrap import cluster_bootstrap  # noqa: E402
from research.inference.analyze import load_band_threshold  # noqa: E402

BASE = ROOT / "experiments/baseline/aasist_asvspoof5_pretrained"
ROUTING_DIR = ROOT / "experiments/fusion/asvspoof5_dev_bandwidth_routing"
REPORT_IDS = (
    ROOT / "experiments/baseline/aasist_pretrained/asvspoof5_dev_report_subset10_seed1234.txt"
)
CODEC_DIRS = {
    c: BASE / f"asvspoof5_dev_report_{c}_subset10"
    for c in ("gsm_fr", "opus_nb12", "opus_wb24", "g722")
}
OUT = ROOT / "experiments/fusion/asvspoof5_dev_report_codecs/results.json"
DESCRIPTION = {
    "clean": "no degradation",
    "mulaw": "G.711 mu-law, 8 kHz (our implementation, ffmpeg-identical)",
    "gsm_fr": "GSM 06.10 full rate, 8 kHz, 13 kbit/s",
    "opus_nb12": "Opus narrowband (8 kHz input), 12 kbit/s, VoIP",
    "opus_wb24": "Opus wideband (16 kHz input), 24 kbit/s, VoIP",
    "g722": "G.722, 16 kHz, 64 kbit/s",
}


def read_high_band(paths: list[Path]) -> dict[str, float | None]:
    out = {}
    for p in paths:
        for line in p.read_text().splitlines():
            u, v = line.split()
            out[u] = None if v == "None" else float(v)
    return out


def load_conditions(ids: list[str]) -> dict[str, tuple[dict, dict]]:
    """condition -> (scores {utt: (key, score)}, high_band {utt: dB})."""
    tsv = [ln.split("\t") for ln in (ROUTING_DIR / "high_band_db.tsv").read_text().splitlines()[1:]]
    conds = {
        "clean": (cf.read_cm(BASE / "asvspoof5_dev_subset10/scores.txt"),
                  {u: float(c) for u, c, _ in tsv}),
        "mulaw": (cf.read_cm(BASE / "asvspoof5_dev_mulaw_subset10/scores.txt"),
                  {u: float(m) for u, _, m in tsv}),
    }  # fmt: skip
    for c, d in CODEC_DIRS.items():
        if not (d / "scores.txt").exists():
            print(f"skip {c}: {d / 'scores.txt'} missing")
            continue
        conds[c] = (cf.read_cm(d / "scores.txt"), read_high_band(sorted(d.glob("high_band*.txt"))))
    for c, (sc, hb) in conds.items():
        missing = [u for u in ids if u not in sc or u not in hb]
        if missing:
            raise SystemExit(f"{c}: {len(missing)} report trials missing, e.g. {missing[:3]}")
    return conds


def route_votes(raw: np.ndarray, narrow: np.ndarray, cals: dict) -> tuple[np.ndarray, np.ndarray]:
    llr = np.empty(raw.size)
    v = np.empty(raw.size, dtype=object)
    for band, mask in (("narrowband", narrow), ("wideband", ~narrow)):
        c = cals[band]
        llr[mask] = c.a * raw[mask] + c.b
        v[mask] = [c.vote(x) for x in llr[mask]]
    return llr, v


def shares(v: np.ndarray, mask: np.ndarray) -> dict[str, float]:
    kinds = ("genuine", "inconclusive", "synthetic")
    return {k: round(100 * float((v[mask] == k).mean()), 2) for k in kinds}


def evaluate(cond, sc, hb, ids, spk, thr_db, cals) -> dict:
    key = np.array([sc[u][0] for u in ids])
    raw = np.array([sc[u][1] for u in ids])
    h = np.array([np.nan if hb[u] is None else hb[u] for u in ids])
    narrow = h < thr_db  # NaN (silent) compares False: stays wideband, as in the app
    bona = key == "bonafide"
    llr_r, v_r = route_votes(raw, narrow, cals)
    _, v_w = route_votes(raw, np.zeros(raw.size, dtype=bool), cals)

    def stat(idx):
        b, s = idx[bona[idx]], idx[~bona[idx]]
        return {
            "min_dcf": a5.track1(raw[b], raw[s])["min_dcf"],
            "genuine_called_synthetic_pct": 100 * float((v_r[b] == "synthetic").mean()),
            "spoof_called_synthetic_pct": 100 * float((v_r[s] == "synthetic").mean()),
        }

    t1_raw = a5.track1(raw[bona], raw[~bona])
    t1_llr = a5.track1(llr_r[bona], llr_r[~bona])
    return {
        "description": DESCRIPTION[cond],
        "eer_percent": round(100 * t1_raw["eer"], 3),
        "min_dcf": round(t1_raw["min_dcf"], 4),
        "routed_to_phone_calibration_pct": round(100 * float(narrow.mean()), 2),
        "high_band_db_median": round(float(np.nanmedian(h)), 2),
        "app_routed": {
            "percent_of_bonafide": shares(v_r, bona),
            "percent_of_spoof": shares(v_r, ~bona),
            "act_dcf": round(t1_llr["act_dcf"], 4),
        },
        "clean_calibration_only": {
            "percent_of_bonafide": shares(v_w, bona),
            "percent_of_spoof": shares(v_w, ~bona),
        },
        "bootstrap": cluster_bootstrap(spk, stat, n_boot=1000),
    }


def main() -> None:
    data = Path(os.environ.get("TRUSTVOICE_DATA_ROOT", "")) / "ASVspoof5" / "protocols"
    if not data.is_dir():
        raise SystemExit("set TRUSTVOICE_DATA_ROOT (needs ASVspoof5/protocols)")
    t0 = time.time()
    ids = REPORT_IDS.read_text().split()
    spk_of = cf.track1_speakers(data)
    thr_db, thr_src = load_band_threshold()
    cals = {b: calibration(b) for b in ("wideband", "narrowband")}
    spk = np.array([spk_of[u] for u in ids])
    results = {}
    for cond, (sc, hb) in load_conditions(ids).items():
        results[cond] = evaluate(cond, sc, hb, ids, spk, thr_db, cals)
        r = results[cond]
        print(f"{cond}: EER {r['eer_percent']} minDCF {r['min_dcf']} "
              f"routed {r['routed_to_phone_calibration_pct']}%", flush=True)  # fmt: skip
    out = {
        "experiment": "app verdicts across simulated channels, ASVspoof 5 dev_report speakers",
        "note": "all channels are SIMULATIONS (codec round trips), not real call audio",
        "report_ids": str(REPORT_IDS.relative_to(ROOT)),
        "n_trials": len(ids),
        "n_speakers": int(np.unique(spk).size),
        "routing_threshold": {"threshold_db": thr_db, "source": thr_src},
        "calibrations": {b: c.source for b, c in cals.items()},
        "bootstrap_method": "speaker-level, 1000 resamples; calibration and thresholds fixed",
        "conditions": results,
        "wall_s": round(time.time() - t0, 1),
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=2) + "\n")
    print(f"wrote {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
