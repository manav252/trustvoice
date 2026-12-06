#!/usr/bin/env python
"""End-to-end smoke test: environment, lint, tests, reproducibility and model regressions.

    TRUSTVOICE_DATA_ROOT=/data python scripts/smoke_test.py [--quick]

Steps (each PASS / FAIL / SKIP, exit code 1 if any FAIL):
  env         scripts/check_environment.py
  lint        ruff check + ruff format --check
  tests       pytest
  splits      scripts/make_splits.py --check (needs the LA protocol)
  configs     scripts/run_experiment.py --all --dry-run
  regression  each detector re-scores 16 committed ASVspoof 2019 LA eval trials; scores must
              match the committed score files to 1e-4 (needs the data and models)
  analyze     scripts/analyze_file.py on a generated 5 s stereo 44.1 kHz file
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable
LA_PROTOCOL = "ASVspoof2019/LA/ASVspoof2019_LA_cm_protocols/ASVspoof2019.LA.cm.eval.trl.txt"
REGRESSION = {  # model -> committed score file containing the trials re-scored
    "aasist": "experiments/baseline/aasist_pretrained/asvspoof2019_la_eval/scores.txt",
    "rawnet2": "experiments/baseline/rawnet2_pretrained/asvspoof2019_la_eval_subset10/scores.txt",
    "aasist5": (
        "experiments/baseline/aasist_asvspoof5_pretrained/asvspoof2019_la_eval_subset10/scores.txt"
    ),
}


def sh(cmd: list[str]) -> tuple[bool, str]:
    p = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    tail = (p.stdout + p.stderr).strip().splitlines()[-1:] or [""]
    return p.returncode == 0, tail[0][:160]


def regression(data: Path) -> tuple[str, str]:
    if not (data / LA_PROTOCOL).exists():
        return "SKIP", "ASVspoof 2019 LA not found"
    msgs = []
    with tempfile.TemporaryDirectory() as tmp:
        for model, ref_file in REGRESSION.items():
            ref = {}
            for line in (ROOT / ref_file).read_text().splitlines()[:16]:
                u, _, _, s = line.split()
                ref[u] = float(s)
            ids = Path(tmp) / f"{model}_ids.txt"
            ids.write_text("\n".join(ref) + "\n")
            out = Path(tmp) / f"{model}.txt"
            ok, tail = sh([PY, "scripts/score_aasist.py", "--model", model,
                           "--dataset", "asvspoof2019_la_eval", "--data-root",
                           str(data / "ASVspoof2019"), "--subset-ids", str(ids),
                           "--out", str(out), "--batch-size", "8"])  # fmt: skip
            if not ok:
                return "FAIL", f"{model}: {tail}"
            got = {ln.split()[0]: float(ln.split()[3]) for ln in out.read_text().splitlines()}
            diff = max(abs(got[u] - ref[u]) for u in ref)
            if diff > 1e-4:
                return "FAIL", f"{model}: max |diff| {diff:.2e} vs committed scores"
            msgs.append(f"{model} max|diff| {diff:.1e}")
    return "PASS", "; ".join(msgs)


def analyze() -> tuple[str, str]:
    import soundfile as sf

    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp) / "noise.wav"
        rng = np.random.default_rng(0)
        sf.write(p, 0.05 * rng.standard_normal((44100 * 5, 2)), 44100)
        ok, tail = sh([PY, "scripts/analyze_file.py", str(p), "--json", str(Path(tmp) / "o.json")])
        return ("PASS" if ok else "FAIL"), tail


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--quick", action="store_true", help="skip pytest and model regressions")
    args = ap.parse_args()
    data = Path(os.environ.get("TRUSTVOICE_DATA_ROOT", "/nonexistent"))

    steps = [
        ("env", lambda: sh([PY, "scripts/check_environment.py"])),
        ("lint", lambda: sh([PY, "-m", "ruff", "check", "."])),
        ("format", lambda: sh([PY, "-m", "ruff", "format", "--check", "."])),
        ("tests", None if args.quick else lambda: sh([PY, "-m", "pytest", "-q"])),
        (
            "splits",
            lambda: (
                sh(
                    [
                        PY,
                        "scripts/make_splits.py",
                        "--check",
                        "--la-protocol",
                        str(data / LA_PROTOCOL),
                    ]
                )  # fmt: skip
                if (data / LA_PROTOCOL).exists()
                else sh([PY, "scripts/make_splits.py", "--check"])
            ),
        ),
        ("configs", lambda: sh([PY, "scripts/run_experiment.py", "--all", "--dry-run"])),
        ("regression", None if args.quick else lambda: regression(data)),
        ("analyze", analyze),
    ]
    failed = False
    for name, fn in steps:
        t0 = time.perf_counter()
        if fn is None:
            status, msg = "SKIP", "--quick"
        else:
            r = fn()
            status, msg = (("PASS" if r[0] else "FAIL"), r[1]) if isinstance(r[0], bool) else r
        failed |= status == "FAIL"
        print(f"{status:4s}  {name:10s} {time.perf_counter() - t0:6.1f}s  {msg}", flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
