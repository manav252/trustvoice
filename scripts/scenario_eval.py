#!/usr/bin/env python
"""Scenario test bench: both detectors under simulated everyday conditions.

Trials:

- a seeded sample of ASVspoof 5 ``dev_report`` trials, 200 bona fide and 200 spoof by default
  (speakers unseen by the calibration);
- the 20 clips of the consented T7 set ``pilot1`` if it is present (10 real, 10 Qwen3-TTS
  clones of the same speaker), resampled to 16 kHz.

Each trial goes through every scenario of ``research/preprocessing/scenarios.py`` and is
scored by ``aasist5`` and ``w2v2_aasist`` (one crop: first 64,600 samples, tiled if shorter).
Calibrations are frozen:

- aasist5 is routed as in the app (narrowband calibration below the committed high-band
  threshold);
- w2v2_aasist uses its Experiment A calibration (wideband only; it has no phone calibration).

Babble talkers come from ``dev_calibration`` speakers, never from the reported ones.

Outputs:

- ``experiments/robustness/scenarios/<scenario>.tsv``: per-trial scores, resumable;
- ``experiments/robustness/scenarios/results.json``: EER, minDCF and verdict shares per
  scenario and detector, speaker-level bootstrap intervals, and for pilot1 the share of
  real/clone pairs ordered correctly. The pilot1 rows hold hashed clip ids only.

All scenarios are SIMULATIONS (see the module docstring); real recordings remain the evidence.

    TRUSTVOICE_DATA_ROOT=/data python scripts/scenario_eval.py [--scenarios gsm_fr msbc]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
import zlib
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import calibrate_fuse as cf  # noqa: E402
from score_aasist import load_trials  # noqa: E402

from research.evaluation import asvspoof5_metrics as a5  # noqa: E402
from research.evaluation.bootstrap import cluster_bootstrap  # noqa: E402
from research.inference.analyze import load_band_threshold, load_calibration  # noqa: E402
from research.preprocessing.quality import high_band_db  # noqa: E402
from research.preprocessing.scenarios import SCENARIOS, SR, apply  # noqa: E402
from research.preprocessing.transforms import resample, to_mono  # noqa: E402

OUT = ROOT / "experiments/robustness/scenarios"
REPORT_IDS = (
    ROOT / "experiments/baseline/aasist_pretrained/asvspoof5_dev_report_subset10_seed1234.txt"
)
EXP_A = ROOT / "experiments/baseline/experiment_a/results.json"
DETECTORS = ("aasist5", "w2v2_aasist")
SEED = 1234


def sample_trials(data_root: Path, n_per_class: int):
    """-> (report trials [(utt, key, speaker, path)], babble paths from calibration speakers)."""
    proto = data_root / "ASVspoof5" / "protocols"
    spk = cf.track1_speakers(proto)
    part = cf.speaker_part(cf.SPLIT)
    report = set(REPORT_IDS.read_text().split())
    trials = load_trials("asvspoof5_dev", data_root / "ASVspoof5")
    rng = np.random.default_rng(SEED)
    out = []
    for key in ("bonafide", "spoof"):
        pool = sorted((u, key, spk[u], p) for u, _, k, p in trials if k == key and u in report)
        out += [pool[i] for i in sorted(rng.choice(len(pool), n_per_class, replace=False))]
    cal_bona = sorted(p for u, _, k, p in trials
                      if k == "bonafide" and part.get(spk.get(u)) == "dev_calibration")  # fmt: skip
    babble = [cal_bona[i] for i in sorted(rng.choice(len(cal_bona), 40, replace=False))]
    return out, babble


def pilot_trials(data_root: Path):
    d = data_root / "realworld" / "pilot1"
    if not (d / "manifest.csv").exists():
        return []
    import csv

    rows = list(csv.DictReader((d / "manifest.csv").open()))
    out = []
    for r in rows:
        h = hashlib.sha256((d / r["file"]).read_bytes()).hexdigest()[:12]
        out.append((f"pilot1_{h}", r["label"], r["participant"], d / r["file"]))
    return out


def load16(path: Path) -> np.ndarray:
    x, sr = sf.read(str(path), always_2d=True)
    x = to_mono(x.T.astype(np.float32))
    return (resample(x, sr, SR)[0] if sr != SR else x[0]).astype(np.float64)


class Scorers:
    def __init__(self, threads: int):
        import torch

        from research.models.antispoofing.aasist import OfficialAASIST
        from research.models.antispoofing.w2v2_aasist import W2V2AASIST

        torch.set_num_threads(threads)
        self.torch = torch
        self.a5 = OfficialAASIST("AASIST-ASVspoof5")
        self.w2 = W2V2AASIST(threads=threads)

    def score(self, x: np.ndarray) -> tuple[float, float]:
        xa = self.a5.pad(x)[None].astype(np.float32)
        s1 = float(self.a5.score_batch(self.torch.from_numpy(xa))[0])
        s2 = float(self.w2.score_batch(self.w2.pad(x)[None].astype(np.float32))[0])
        return s1, s2


def run_scenario(name, trials, ctx, scorers, done_path: Path) -> None:
    done = set()
    if done_path.exists():
        lines = done_path.read_text().splitlines()
        good = [ln for ln in lines if len(ln.split("\t")) == 6]
        done_path.write_text("".join(ln + "\n" for ln in good))
        done = {ln.split("\t")[0] for ln in good[1:]}
    else:
        done_path.write_text("utt\tkey\tspeaker\thigh_band_db\taasist5\tw2v2_aasist\n")
    t0, n = time.time(), 0
    with done_path.open("a") as fh:
        for utt, key, spk, path in trials:
            if utt in done:
                continue
            seed = zlib.crc32(f"{utt}|{name}|{SEED}".encode())
            y = np.clip(apply(name, load16(path), seed, ctx), -1.0, 1.0)
            hb = high_band_db(y, SR)
            s1, s2 = scorers.score(y)
            fh.write(f"{utt}\t{key}\t{spk}\t{hb}\t{s1:.6f}\t{s2:.6f}\n")
            fh.flush()
            n += 1
    print(f"{name}: {n} scored in {time.time() - t0:.0f} s", flush=True)


def read_tsv(path: Path):
    rows = [ln.split("\t") for ln in path.read_text().splitlines()[1:]]
    return rows


def evaluate(rows, cals, thr_db):
    asv = [r for r in rows if not r[0].startswith("pilot1_")]
    pil = [r for r in rows if r[0].startswith("pilot1_")]
    out = {}
    key = np.array([r[1] for r in asv])
    spk = np.array([r[2] for r in asv])
    hb = np.array([np.nan if r[3] in ("None", "nan") else float(r[3]) for r in asv])
    narrow = hb < thr_db
    bona = key == "bonafide"
    out["routed_to_phone_calibration_pct"] = round(100 * float(narrow.mean()), 1)
    for j, det in enumerate(DETECTORS):
        raw = np.array([float(r[4 + j]) for r in asv])
        votes = np.empty(raw.size, dtype=object)
        for band, mask in (("narrowband", narrow), ("wideband", ~narrow)):
            c = cals[det].get(band, cals[det]["wideband"])
            votes[mask] = [c.vote(c.llr(s)) for s in raw[mask]]

        def stat(idx, raw=raw, votes=votes):
            b, s = idx[bona[idx]], idx[~bona[idx]]
            return {
                "min_dcf": a5.track1(raw[b], raw[s])["min_dcf"],
                "spoof_called_synthetic_pct": 100 * float((votes[s] == "synthetic").mean()),
                "bonafide_called_synthetic_pct": 100 * float((votes[b] == "synthetic").mean()),
            }

        t1 = a5.track1(raw[bona], raw[~bona])
        d = {
            "eer_percent": round(100 * t1["eer"], 2),
            "min_dcf": round(t1["min_dcf"], 4),
            "spoof_called_genuine_pct": round(100 * float((votes[~bona] == "genuine").mean()), 1),
            "bootstrap": cluster_bootstrap(spk, stat, n_boot=1000),
        }
        if pil:
            pk = np.array([r[1] for r in pil])
            ps = np.array([float(r[4 + j]) for r in pil])
            pn = (
                np.array([np.nan if r[3] in ("None", "nan") else float(r[3]) for r in pil]) < thr_db
            )
            pv = []
            for s, nb in zip(ps, pn, strict=True):
                c = cals[det].get("narrowband" if nb else "wideband", cals[det]["wideband"])
                pv.append(c.vote(c.llr(s)))
            pv = np.array(pv)
            real, fake = ps[pk == "bonafide"], ps[pk == "spoof"]

            def count(label, verdict, pv=pv, pk=pk):
                sel = pv[pk == label]
                return f"{int((sel == verdict).sum())}/{sel.size}"

            d["pilot1"] = {
                "pairs_ordered_correctly_pct": round(
                    100 * float((real[:, None] > fake[None]).mean()), 1
                ),
                "clones_called_synthetic": count("spoof", "synthetic"),
                "real_called_synthetic": count("bonafide", "synthetic"),
                "real_called_genuine": count("bonafide", "genuine"),
            }
        out[det] = d
    return out


class _Cal:
    def __init__(self, a, b, lo, hi):
        self.a, self.b, self.lo, self.hi = a, b, lo, hi

    def llr(self, s):
        return self.a * s + self.b

    def vote(self, llr):
        return "genuine" if llr >= self.hi else "synthetic" if llr < self.lo else "inconclusive"


def calibrations():
    w = json.loads(EXP_A.read_text())["asvspoof5_dev"]["systems"]["w2v2_aasist"]
    return {
        "aasist5": {b: load_calibration("aasist5", b) for b in ("wideband", "narrowband")},
        "w2v2_aasist": {"wideband": _Cal(w["calibration"]["a"], w["calibration"]["b"],
                                         w["verdict_band"]["synthetic_below_llr"],
                                         w["verdict_band"]["genuine_above_llr"])},
    }  # fmt: skip


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--scenarios", nargs="*", default=list(SCENARIOS))
    ap.add_argument("--n-per-class", type=int, default=200)
    ap.add_argument("--threads", type=int, default=os.cpu_count())
    ap.add_argument("--report-only", action="store_true", help="skip scoring; summarise files")
    args = ap.parse_args()
    if not os.environ.get("TRUSTVOICE_DATA_ROOT"):
        raise SystemExit("set TRUSTVOICE_DATA_ROOT")
    unknown = sorted(set(args.scenarios) - set(SCENARIOS))
    if unknown:
        raise SystemExit(f"unknown scenarios {unknown}")
    data_root = Path(os.environ["TRUSTVOICE_DATA_ROOT"])
    OUT.mkdir(parents=True, exist_ok=True)
    trials, babble_paths = sample_trials(data_root, args.n_per_class)
    trials += pilot_trials(data_root)
    if not args.report_only:
        ctx = {"babble": [load16(p) for p in babble_paths]}
        scorers = Scorers(args.threads)
        for name in args.scenarios:
            run_scenario(name, trials, ctx, scorers, OUT / f"{name}.tsv")

    cals = calibrations()
    thr_db, thr_src = load_band_threshold()
    results = {}
    want = {t[0] for t in trials}
    for name in SCENARIOS:
        p = OUT / f"{name}.tsv"
        if not p.exists():
            continue
        rows = [r for r in read_tsv(p) if r[0] in want]
        if len(rows) < len(want):
            print(f"{name}: incomplete ({len(rows)}/{len(want)}), not summarised")
            continue
        results[name] = {"covers": SCENARIOS[name]["covers"], "desc": SCENARIOS[name]["desc"],
                         **evaluate(rows, cals, thr_db)}  # fmt: skip
        r = results[name]
        print(f"{name:14s} aasist5 EER {r['aasist5']['eer_percent']:6.2f}  "
              f"w2v2 EER {r['w2v2_aasist']['eer_percent']:6.2f}", flush=True)  # fmt: skip
    n_pilot = sum(t[0].startswith("pilot1_") for t in trials)
    (OUT / "results.json").write_text(json.dumps({
        "experiment": "scenario test bench: simulated everyday conditions, both detectors",
        "note": "all scenarios are SIMULATIONS; see research/preprocessing/scenarios.py",
        "trials": {"asvspoof5_dev_report": {"bonafide": args.n_per_class,
                                            "spoof": args.n_per_class, "seed": SEED,
                                            "from": str(REPORT_IDS.relative_to(ROOT))},
                   "pilot1": n_pilot},
        "input": "one crop: first 64,600 samples at 16 kHz, tiled if shorter",
        "calibration": {"aasist5": "app routing (wideband / narrowband), frozen",
                        "w2v2_aasist": "experiment_a dev_calibration fit, wideband only, frozen",
                        "routing_threshold_db": thr_db, "routing_source": thr_src},
        "bootstrap": "speaker-level, 1000 resamples, seed 1234",
        "scenarios": results,
    }, indent=2) + "\n")  # fmt: skip
    print(f"wrote {(OUT / 'results.json').relative_to(ROOT)}")


if __name__ == "__main__":
    main()
