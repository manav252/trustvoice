#!/usr/bin/env python
"""Run (or resume) one experiment from a YAML config: score -> merge -> evaluate.

    TRUSTVOICE_DATA_ROOT=/data python scripts/run_experiment.py research/configs/<name>.yaml
    python scripts/run_experiment.py --all --dry-run      # list every config and its command

Countermeasure configs (``kind: cm_scoring``) drive scripts/score_aasist.py in N shard
processes, scripts/merge_scores.py and scripts/evaluate_scores.py. Speaker configs
(``kind: speaker_similarity``) drive scripts/speaker_similarity.py. The config is copied into
the output directory as ``config.yaml``. Scoring resumes, so re-running a finished experiment
only re-evaluates it.
"""

from __future__ import annotations

import argparse
import os
import shlex
import subprocess
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = ROOT / "research" / "configs"
PY = sys.executable

REQUIRED = {
    "cm_scoring": {"name", "kind", "model", "dataset", "data_subdir", "out_dir", "expected_trials"},
    "speaker_similarity": {"name", "kind", "data_subdir", "out_dir", "selection"},
}
MODELS = {"aasist", "aasist5", "rawnet2", "w2v2_aasist"}
DATASETS = {"asvspoof2019_la_eval", "asvspoof5_dev", "in_the_wild"}


def load(path: Path) -> dict:
    cfg = yaml.safe_load(path.read_text())
    kind = cfg.get("kind")
    if kind not in REQUIRED:
        raise SystemExit(f"{path}: kind must be one of {sorted(REQUIRED)}")
    missing = REQUIRED[kind] - cfg.keys()
    if missing:
        raise SystemExit(f"{path}: missing keys {sorted(missing)}")
    if kind == "cm_scoring":
        if cfg["model"] not in MODELS or cfg["dataset"] not in DATASETS:
            raise SystemExit(f"{path}: unknown model or dataset")
        sys.path.insert(0, str(ROOT))
        from research.preprocessing.codecs import CODECS

        if cfg.get("degrade", "none") not in ("none", "mulaw", *CODECS):
            raise SystemExit(f"{path}: degrade must be none, mulaw or one of {sorted(CODECS)}")
    if Path(cfg["out_dir"]).is_absolute():
        raise SystemExit(f"{path}: out_dir must be relative to the repository")
    return cfg


def data_root(cfg: dict) -> Path:
    base = os.environ.get("TRUSTVOICE_DATA_ROOT")
    if not base:
        raise SystemExit("set TRUSTVOICE_DATA_ROOT")
    return Path(base) / cfg["data_subdir"]


def cm_commands(cfg: dict, root: Path) -> list[list[list[str]]]:
    """Stages of commands; commands within a stage run in parallel."""
    out = ROOT / cfg["out_dir"]
    c = cfg.get("compute", {})
    n = int(c.get("num_shards", 1))
    common = [
        PY, "scripts/score_aasist.py", "--model", cfg["model"], "--dataset", cfg["dataset"],
        "--data-root", str(root), "--degrade", cfg.get("degrade", "none"),
        "--batch-size", str(c.get("batch_size", 8)), "--threads", str(c.get("threads", 1)),
        "--io-workers", str(c.get("io_workers", 8)),
    ]  # fmt: skip
    if cfg.get("subset_ids"):
        common += ["--subset-ids", str(ROOT / cfg["subset_ids"])]
    if cfg.get("level_target_db") is not None:  # app-style level correction before pad
        common += ["--level-target-db", str(cfg["level_target_db"])]
    if cfg.get("weights"):  # fine-tuned checkpoint under $TRUSTVOICE_DATA_ROOT, pinned by hash
        w = cfg["weights"]
        if "path" not in w or "sha256" not in w or Path(w["path"]).is_absolute():
            raise SystemExit("weights needs a data-root-relative path and its sha256")
        base = Path(os.environ.get("TRUSTVOICE_DATA_ROOT", "$TRUSTVOICE_DATA_ROOT"))
        common += ["--weights", str(base / w["path"]), "--weights-sha256", w["sha256"]]
    hb = bool(cfg.get("high_band"))  # also record high_band_db per clip (bandwidth routing)
    if n == 1:
        score = [[*common, "--out", str(out / "scores.txt")]]
        if hb:
            score[0] += ["--high-band-out", str(out / "high_band.txt")]
        merge: list[list[str]] = []
    else:
        shards = [str(out / f"scores.shard{i}.txt") for i in range(n)]
        score = [
            [*common, "--out", s, "--num-shards", str(n), "--shard-index", str(i)]
            + (["--high-band-out", str(out / f"high_band.shard{i}.txt")] if hb else [])
            for i, s in enumerate(shards)
        ]
        merge = [[PY, "scripts/merge_scores.py", "--expected", str(cfg["expected_trials"]),
                  "--out", str(out / "scores.txt"), *shards]]  # fmt: skip
    ev = cfg.get("evaluate", {})
    evaluate = [PY, "scripts/evaluate_scores.py", "--out", str(out / "results.json")]
    if ev.get("compare_with"):  # e.g. mu-law: clean scores first, degraded second
        evaluate += ["--scores", str(ROOT / ev["compare_with"]),
                     "--compare", str(out / "scores.txt"),
                     "--names", *ev.get("names", ["a", "b"])]  # fmt: skip
    else:
        evaluate += ["--scores", str(out / "scores.txt")]
    if ev.get("asv_scores"):
        evaluate += ["--asv-scores", str(root / ev["asv_scores"])]
    return [s for s in (score, merge, [evaluate]) if s]


def speaker_commands(cfg: dict, root: Path) -> list[list[list[str]]]:
    sel = cfg["selection"]
    return [[[
        PY, "scripts/speaker_similarity.py", "--data-root", str(root),
        "--out-dir", str(ROOT / cfg["out_dir"]),
        "--n-speakers", str(sel["n_speakers"]), "--per-class", str(sel["per_class"]),
        "--seed", str(sel["seed"]), "--workers", str(cfg.get("compute", {}).get("workers", 4)),
    ]]]  # fmt: skip


def run(path: Path, dry: bool) -> int:
    cfg = load(path)
    root = data_root(cfg) if not dry else Path("$TRUSTVOICE_DATA_ROOT") / cfg["data_subdir"]
    stages = (cm_commands if cfg["kind"] == "cm_scoring" else speaker_commands)(cfg, root)
    out = ROOT / cfg["out_dir"]
    print(f"== {cfg['name']} -> {cfg['out_dir']}")
    for stage in stages:
        for cmd in stage:
            print("   " + " ".join(shlex.quote(x) for x in cmd))
        if dry:
            continue
        out.mkdir(parents=True, exist_ok=True)
        procs = [subprocess.Popen(cmd, cwd=ROOT) for cmd in stage]
        codes = [p.wait() for p in procs]
        if any(codes):
            print(f"stage failed with exit codes {codes}")
            return 1
    if not dry:
        (out / "config.yaml").write_text(path.read_text())
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("configs", nargs="*", type=Path)
    ap.add_argument("--all", action="store_true", help="every config in research/configs")
    ap.add_argument("--dry-run", action="store_true", help="print commands only")
    args = ap.parse_args()
    paths = sorted(CONFIG_DIR.glob("*.yaml")) if args.all else args.configs
    if not paths:
        ap.error("give config paths or --all")
    return max(run(p, args.dry_run) for p in paths)


if __name__ == "__main__":
    sys.exit(main())
