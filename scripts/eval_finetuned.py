#!/usr/bin/env python
"""Evaluate a fine-tuned AASIST-ASVspoof5 checkpoint against the pretrained baseline.

1. Copies ``best.pt`` to ``$TRUSTVOICE_DATA_ROOT/models/aasist5_ft/<tag>/`` (never into git)
   and pins its sha256.
2. Writes two configs (seeded ASVspoof 5 dev subset, clean and simulated 8 kHz mu-law) and
   scores them with ``run_experiment.py``.
3. Runs the calibration probe (fit on ``dev_calibration``, report on ``dev_report``) for the
   baseline and the fine-tuned model side by side, clean and mu-law, into
   ``experiments/finetuned/<tag>/``.

    TRUSTVOICE_DATA_ROOT=/data python scripts/eval_finetuned.py --checkpoint best.pt \
        [--run-info run_info.json] [--metrics metrics.jsonl] [--tag kaggle1]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable
SUBSET = "experiments/baseline/aasist_pretrained/asvspoof5_dev_subset10_seed1234.txt"
BASE = "experiments/baseline/aasist_asvspoof5_pretrained"
BASELINE_SCORES = {
    "clean": f"{BASE}/asvspoof5_dev_subset10/scores.txt",
    "mulaw": f"{BASE}/asvspoof5_dev_mulaw_subset10/scores.txt",
}

CONFIG = """\
# Fine-tuned AASIST-ASVspoof5 ({tag}){note}
name: aasist5ft_{tag}_asvspoof5_dev_{cond}_subset10
kind: cm_scoring
model: aasist5
weights: {{path: models/aasist5_ft/{tag}/best.pt, sha256: {sha}}}
dataset: asvspoof5_dev
data_subdir: ASVspoof5
subset_ids: {subset}
degrade: {degrade}
expected_trials: 14093
compute: {{num_shards: 4, threads: 1, batch_size: 8, io_workers: 4}}
out_dir: experiments/finetuned/{tag}/asvspoof5_dev_{cond}_subset10
"""


def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def run(cmd: list[str]) -> None:
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=ROOT, check=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--run-info", type=Path, help="run_info.json from the training run")
    ap.add_argument("--metrics", type=Path, help="metrics.jsonl from the training run")
    ap.add_argument("--tag", help="name for this checkpoint (default: first 8 hex of its sha256)")
    args = ap.parse_args()

    data = os.environ.get("TRUSTVOICE_DATA_ROOT")
    if not data:
        raise SystemExit("set TRUSTVOICE_DATA_ROOT")
    sha = sha256(args.checkpoint)
    tag = args.tag or sha[:8]
    dest = Path(data) / "models" / "aasist5_ft" / tag
    dest.mkdir(parents=True, exist_ok=True)
    if not (dest / "best.pt").exists():
        shutil.copy2(args.checkpoint, dest / "best.pt")
    elif sha256(dest / "best.pt") != sha:
        raise SystemExit(f"{dest}/best.pt exists with a different hash; choose another --tag")

    out = ROOT / "experiments" / "finetuned" / tag
    out.mkdir(parents=True, exist_ok=True)
    for name, src in (("run_info.json", args.run_info), ("metrics.jsonl", args.metrics)):
        if src:  # training logs: no audio, no weights
            shutil.copy2(src, out / name)

    configs = {}
    for cond, degrade, note in (
        ("clean", "none", ""),
        ("mulaw", "mulaw", "\n# SIMULATION (not real call audio): 8 kHz G.711 mu-law round trip"),
    ):
        cfg = ROOT / "research" / "configs" / f"aasist5ft_{tag}_asvspoof5_dev_{cond}_subset10.yaml"
        cfg.write_text(
            CONFIG.format(tag=tag, sha=sha, subset=SUBSET, degrade=degrade, cond=cond, note=note)
        )
        configs[cond] = cfg
        run([PY, "scripts/run_experiment.py", str(cfg.relative_to(ROOT))])

    proto = Path(data) / "ASVspoof5" / "protocols"
    for cond in ("clean", "mulaw"):
        base = ROOT / BASELINE_SCORES[cond]
        if not base.exists():
            print(f"skip {cond} probe: baseline scores {base} missing")
            continue
        ft = out / f"asvspoof5_dev_{cond}_subset10" / "scores.txt"
        run([PY, "scripts/calibrate_fuse.py", "--protocol-dir", str(proto),
             "--cm", f"baseline={base.relative_to(ROOT)}",
             "--cm", f"finetuned={ft.relative_to(ROOT)}",
             "--out", str((out / f"probe_{cond}.json").relative_to(ROOT))])  # fmt: skip

    summary = {"tag": tag, "checkpoint_sha256": sha}
    for cond in ("clean", "mulaw"):
        p = out / f"probe_{cond}.json"
        if p.exists():
            t1 = json.loads(p.read_text())["track1"]
            summary[cond] = {name: t1[name]["report"] for name in ("baseline", "finetuned")}
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
