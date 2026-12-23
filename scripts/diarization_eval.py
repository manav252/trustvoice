#!/usr/bin/env python
"""Measure the diarizer, alone and behind noise reduction (data: fetch_diarization_eval.py).

``tune``: diarization error rate on the VoxConverse dev recordings for a grid of clustering
  thresholds; writes the best one to threshold.json. Refuses to run twice.
``test``: VoxConverse test and AMI test (distant microphone) with that threshold, on the original
  audio and after each noise-reduction method; VoxConverse also with added environmental noise
  at 5 dB SNR. ``known_count``: the same with the true number of speakers given.

DER is reported without collar (strict) and with the 0.25 s collar. Embeddings are cached in
``<out>/embeddings`` (ignored by Git), so a stopped run resumes.

    python scripts/diarization_eval.py tune --out experiments/diarization/ecapa_ahc
    python scripts/diarization_eval.py test --out experiments/diarization/ecapa_ahc
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import asdict, replace
from multiprocessing import get_context
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

from enhancement_eval import METHODS, SR, mix  # noqa: E402

from research.diarization.diarizer import Diarizer, Settings  # noqa: E402
from research.enhancement.config import load_config  # noqa: E402
from research.enhancement.denoise import make_denoiser  # noqa: E402
from research.evaluation.diarization_metrics import der, pooled  # noqa: E402
from research.paths import data_root  # noqa: E402
from research.preprocessing.audio_io import load_audio  # noqa: E402

GRID = [round(0.4 + 0.05 * i, 2) for i in range(13)]
TEST = [("vox_test", "as_recorded"), ("vox_test", "environment_5dB"), ("ami_test", "as_recorded")]
_W: dict = {}


def recordings(split: str) -> list[Path]:
    files = sorted((data_root() / "diarization_eval" / split).glob("*.json"))
    if not files:
        raise SystemExit("run scripts/fetch_diarization_eval.py first")
    return files


def _init() -> None:
    import torch

    torch.set_num_threads(1)
    _W["dia"] = Diarizer()


def _analyse(job) -> str:
    meta, noise, method, cache = job
    if cache.exists():
        return cache.name
    x = load_audio(meta.with_suffix(".wav"), target_sr=SR, mono=True).waveform[0]
    if noise == "environment_5dB":
        x = mix(x, ("environment", 5), meta.stem, [])[0]
    if METHODS[method] is not None:
        if method not in _W:
            name, over = METHODS[method]
            _W[method] = make_denoiser(name, load_config(None, {**over, "device": "cpu"}))
        x = _W[method](x, SR).waveform
    t = time.perf_counter()
    n, regions, wins, emb = _W["dia"].analyse(x, SR)
    if not wins:
        raise RuntimeError(f"no speech found in {meta.stem} ({noise}, {method})")
    tmp = cache.with_name("tmp_" + cache.name)
    np.savez(tmp, n=n, regions=regions, wins=wins, emb=emb, seconds=time.perf_counter() - t)
    tmp.rename(cache)
    return cache.name


def run(jobs, workers: int) -> None:
    t0 = time.time()
    with get_context("spawn").Pool(workers, _init) as pool:
        for k, name in enumerate(pool.imap_unordered(_analyse, jobs), 1):
            print(f"{k}/{len(jobs)} {name} ({time.time() - t0:.0f} s)", flush=True)


def score(dia: Diarizer, meta: Path, cache: Path, collar: float, known: bool = False) -> dict:
    ref = [tuple(s) for s in json.loads(meta.read_text())["segments"]]
    z = np.load(cache)
    wins = [tuple(map(int, w)) for w in z["wins"]]
    regions = [tuple(map(int, r)) for r in z["regions"]]
    count = len({s[2] for s in ref}) if known else None
    hyp = dia.label((int(z["n"]), regions, wins, z["emb"]), count)
    return der(ref, hyp, int(z["n"]) / SR, collar)


def labeller(threshold: float) -> Diarizer:
    """Clustering only: no model is loaded."""
    d = Diarizer.__new__(Diarizer)
    d.settings = replace(Settings(), threshold=threshold)
    return d


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("part", choices=("tune", "test"))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    emb = a.out / "embeddings"
    emb.mkdir(parents=True, exist_ok=True)
    fixed = a.out / "threshold.json"
    if a.part == "tune":
        if fixed.exists():
            raise SystemExit(f"{fixed} exists: the threshold is chosen once")
        metas = recordings("vox_dev")
        caches = [emb / f"vox_dev-{m.stem}.npz" for m in metas]
        run([(m, "as_recorded", "none", c) for m, c in zip(metas, caches, strict=True)], a.workers)
        pairs = list(zip(metas, caches, strict=True))
        grid = {t: pooled([score(labeller(t), m, c, 0.0) for m, c in pairs]) for t in GRID}
        best = min(GRID, key=lambda t: grid[t]["der_pct"])
        res = {
            "threshold": best,
            "rule": "lowest pooled DER without collar on 12 VoxConverse dev recordings, 0.05 grid",
            "settings": asdict(labeller(best).settings),
            "grid": grid,
        }
        fixed.write_text(json.dumps(res, indent=1) + "\n")
        print(
            json.dumps({t: (g["der_pct"], g["speaker_count_mean_error"]) for t, g in grid.items()})
        )
        print("threshold", best)
        return 0
    threshold = json.loads(fixed.read_text())["threshold"]
    jobs = [(m, noise, method, emb / f"{split}-{noise}-{method}-{m.stem}.npz")
            for split, noise in TEST for m in recordings(split) for method in METHODS]  # fmt: skip
    jobs.sort(key=lambda j: -j[0].with_suffix(".wav").stat().st_size)  # long ones first
    run(jobs, a.workers)
    dia = labeller(threshold)
    res = {"threshold": threshold, "results": {}, "per_recording": {}}
    for split, noise in TEST:
        for method in METHODS:
            metas = recordings(split)
            caches = [emb / f"{split}-{noise}-{method}-{m.stem}.npz" for m in metas]
            pairs = list(zip(metas, caches, strict=True))
            strict = [score(dia, m, c, 0.0) for m, c in pairs]
            audio_s = sum(int(np.load(c)["n"]) for c in caches) / SR
            res["results"].setdefault(f"{split}/{noise}", {})[method] = {
                "no_collar": pooled(strict),
                "collar_0.25": pooled([score(dia, m, c, 0.25) for m, c in pairs]),
                "known_count": pooled([score(dia, m, c, 0.0, known=True) for m, c in pairs]),
                "analysis_real_time_factor": round(
                    sum(float(np.load(c)["seconds"]) for c in caches) / audio_s, 4),
            }  # fmt: skip
            res["per_recording"][f"{split}/{noise}/{method}"] = {
                m.stem: {k: round(v, 2) for k, v in r.items()}
                for m, r in zip(metas, strict, strict=True)
            }
    (a.out / "results.json").write_text(json.dumps(res, indent=1) + "\n")
    short = {k: {m: r["no_collar"] for m, r in v.items()} for k, v in res["results"].items()}
    print(json.dumps(short, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
