#!/usr/bin/env python
"""Does the scenario bench match what the app shows? aasist5, app scoring path.

``scripts/scenario_eval.py`` scores one crop per clip (the first 64,600 samples), as every
benchmark in this repository does. The app instead scores every 4 s window (hop 2 s), takes
the median, and routes the recording by the median window ``high_band_db``
(``research.inference.analyze.FileAnalyzer``). Most ASVspoof 5 clips are longer than 4 s, so the
two can differ. This script re-scores the same trials and the same simulated audio (same seed
per clip and scenario) through ``FileAnalyzer`` itself and reports both side by side.

Output: ``experiments/robustness/scenarios/app_parity/<scenario>.tsv`` (resumable) and
``app_parity/results.json``.

    TRUSTVOICE_DATA_ROOT=/data python scripts/scenario_app_parity.py --scenarios clean gsm_fr
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import zlib
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import scenario_eval as se  # noqa: E402

from research.inference.analyze import FileAnalyzer, analysis_windows  # noqa: E402
from research.preprocessing.scenarios import SCENARIOS, apply  # noqa: E402

OUT = se.OUT / "app_parity"
DEFAULT = ["clean", "gsm_fr", "babble_snr10", "pink_snr10", "street_call", "quiet"]


def score_app(fa: FileAnalyzer, y: np.ndarray) -> tuple[float, str, str]:
    """-> (median window score, band, vote) exactly as FileAnalyzer.analyze computes them."""
    segs = [y[s:e] for s, e in analysis_windows(len(y))]
    channel = fa.channel([se.high_band_db(s, se.SR) for s in segs])
    (res,), _ = fa.summarize(fa.score_segments(segs), channel)
    return res.file_score, channel["band"], res.vote


def run(name, trials, ctx, fa, path: Path) -> None:
    done = set()
    if path.exists():
        good = [ln for ln in path.read_text().splitlines() if len(ln.split("\t")) == 6]
        path.write_text("".join(ln + "\n" for ln in good))
        done = {ln.split("\t")[0] for ln in good[1:]}
    else:
        path.write_text("utt\tkey\tspeaker\tband\taasist5_median\tvote\n")
    with path.open("a") as fh:
        for utt, key, spk, p in trials:
            if utt in done:
                continue
            seed = zlib.crc32(f"{utt}|{name}|{se.SEED}".encode())
            y = np.clip(apply(name, se.load16(p), seed, ctx), -1.0, 1.0)
            s, band, vote = score_app(fa, y)
            fh.write(f"{utt}\t{key}\t{spk}\t{band}\t{s:.6f}\t{vote}\n")
            fh.flush()
    print(f"{name}: done", flush=True)


def shares(keys: np.ndarray, votes: np.ndarray) -> dict:
    b, s = keys == "bonafide", keys == "spoof"
    return {
        "spoof_called_synthetic_pct": round(100 * float((votes[s] == "synthetic").mean()), 1),
        "bonafide_called_synthetic_pct": round(100 * float((votes[b] == "synthetic").mean()), 1),
        "bonafide_called_genuine_pct": round(100 * float((votes[b] == "genuine").mean()), 1),
    }


def summarise(name: str, cals, thr_db) -> dict | None:
    app = [ln.split("\t") for ln in (OUT / f"{name}.tsv").read_text().splitlines()[1:]]
    bench = {r[0]: r for r in se.read_tsv(se.OUT / f"{name}.tsv")}
    out = {}
    for part, sel in (("asvspoof5", lambda u: not u.startswith("pilot1_")),
                      ("pilot1", lambda u: u.startswith("pilot1_"))):  # fmt: skip
        rows = [r for r in app if sel(r[0]) and r[0] in bench]
        if not rows:
            continue
        keys = np.array([r[1] for r in rows])
        app_votes = np.array([r[5] for r in rows])
        crop_votes = []
        for r in rows:
            b = bench[r[0]]
            hb = None if b[3] in ("None", "nan") else float(b[3])
            band = "narrowband" if hb is not None and hb < thr_db else "wideband"
            c = cals["aasist5"][band]
            crop_votes.append(c.vote(c.llr(float(b[4]))))
        crop_votes = np.array(crop_votes)
        out[part] = {
            "n": len(rows),
            "first_crop": shares(keys, crop_votes),
            "app_windows_median": shares(keys, app_votes),
            "same_verdict_pct": round(100 * float((crop_votes == app_votes).mean()), 1),
        }
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--scenarios", nargs="*", default=DEFAULT)
    ap.add_argument("--threads", type=int, default=os.cpu_count())
    ap.add_argument("--report-only", action="store_true")
    args = ap.parse_args()
    if not os.environ.get("TRUSTVOICE_DATA_ROOT"):
        raise SystemExit("set TRUSTVOICE_DATA_ROOT")
    unknown = sorted(set(args.scenarios) - set(SCENARIOS))
    if unknown:
        raise SystemExit(f"unknown scenarios {unknown}")
    data_root = Path(os.environ["TRUSTVOICE_DATA_ROOT"])
    OUT.mkdir(parents=True, exist_ok=True)
    trials, babble_paths = se.sample_trials(data_root, 200)
    trials += se.pilot_trials(data_root)
    if not args.report_only:
        import torch

        torch.set_num_threads(args.threads)
        ctx = {"babble": [se.load16(p) for p in babble_paths]}
        fa = FileAnalyzer(detectors=("aasist5",), threads=args.threads)
        for name in args.scenarios:
            run(name, trials, ctx, fa, OUT / f"{name}.tsv")
    cals = se.calibrations()
    thr_db, _ = se.load_band_threshold()
    want = {t[0] for t in trials}
    res = {}
    for name in args.scenarios:
        p = OUT / f"{name}.tsv"
        if p.exists() and len(se.read_tsv(p)) >= len(want):
            res[name] = summarise(name, cals, thr_db)
            print(name, json.dumps(res[name]["asvspoof5"]), flush=True)
    (OUT / "results.json").write_text(json.dumps({
        "experiment": "scenario bench vs app scoring path (aasist5)",
        "first_crop": "scripts/scenario_eval.py: first 64,600 samples, tiled if shorter",
        "app_windows_median": "FileAnalyzer: 4 s windows, 2 s hop, median score, median routing",
        "note": "same trials, same simulated audio; SIMULATIONS",
        "scenarios": res,
    }, indent=2) + "\n")  # fmt: skip


if __name__ == "__main__":
    main()
