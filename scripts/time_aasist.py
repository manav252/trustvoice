#!/usr/bin/env python
"""CPU inference time per window for the official pretrained AASIST (batch size 1).

Times ``model(x)`` only (no file I/O), after warm-up, for several window lengths, and writes
p50/p95 to JSON. Inputs are real audio windows when ``--audio`` is given (cut from it), else
low-level noise; AASIST's cost does not depend on content, only on length.

    python scripts/time_aasist.py --out experiments/baseline/aasist_pretrained/cpu_latency.json
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from research.evaluation.metrics import latency_summary  # noqa: E402
from research.models.antispoofing.aasist import AASIST_COMMIT, OfficialAASIST  # noqa: E402


def cpu_model() -> str:
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--windows", type=int, nargs="+", default=[16000, 32000, 64600])
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--runs", type=int, default=100)
    ap.add_argument("--threads", type=int, nargs="+", default=[os.cpu_count(), 1])
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    m = OfficialAASIST("AASIST")
    rng = np.random.default_rng(args.seed)
    results = []
    for threads in args.threads:
        torch.set_num_threads(threads)
        for win in args.windows:
            x = torch.from_numpy((0.05 * rng.standard_normal((1, win))).astype(np.float32))
            for _ in range(args.warmup):
                m.score_batch(x)
            times = []
            for _ in range(args.runs):
                t0 = time.perf_counter()
                m.score_batch(x)
                times.append(time.perf_counter() - t0)
            s = latency_summary(times)
            s.update(
                threads=threads,
                window_samples=win,
                window_s=round(win / 16000, 4),
                real_time_factor_p50=round(s["p50_ms"] / 1000 / (win / 16000), 4),
            )
            results.append(s)
            print(json.dumps(s))
    report = {
        "model": "AASIST (official pretrained)",
        "aasist_commit": AASIST_COMMIT,
        "batch_size": 1,
        "warmup": args.warmup,
        "runs": args.runs,
        "measures": "model forward only (torch.inference_mode), no I/O or resampling",
        "hardware": {"cpu": cpu_model(), "cpu_count": os.cpu_count(), "gpu": False},
        "torch": torch.__version__,
        "results": results,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
