#!/usr/bin/env python
"""Regenerate every seeded subset / split used by the experiments (see experiment_protocol §5).

    python scripts/make_splits.py --la-protocol $DATA/ASVspoof2019/LA/ASVspoof2019_LA_cm_protocols/\
ASVspoof2019.LA.cm.eval.trl.txt [--check]

Writes (or with --check, verifies unchanged):
  experiments/baseline/aasist_pretrained/asvspoof5_dev_subset10_seed1234.txt
  experiments/baseline/aasist_pretrained/asvspoof2019_la_eval_subset10_seed1234.txt
  datasets/splits/asvspoof5_dev_speaker_split_seed1234.json
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from research.datasets.manifest import read_manifest  # noqa: E402
from research.datasets.splits import speaker_disjoint_split, stratified_subset  # noqa: E402

SEED = 1234
A5_DEV = ROOT / "datasets/manifests/asvspoof5/dev.csv"
OUT_A5 = ROOT / "experiments/baseline/aasist_pretrained/asvspoof5_dev_subset10_seed1234.txt"
OUT_LA = ROOT / "experiments/baseline/aasist_pretrained/asvspoof2019_la_eval_subset10_seed1234.txt"
OUT_SPK = ROOT / "datasets/splits/asvspoof5_dev_speaker_split_seed1234.json"


def a5_dev_subset(records) -> list[str]:
    return stratified_subset(
        records,
        stratum=lambda r: (r.label, r.generator_id or "-"),
        item_id=lambda r: r.sample_id.split(":", 1)[1],
        fraction=0.10,
        seed=SEED,
    )


def la_eval_subset(protocol: Path) -> list[str]:
    rows = [ln.split() for ln in protocol.read_text().splitlines() if ln.strip()]
    return stratified_subset(
        rows, stratum=lambda p: (p[4], p[3]), item_id=lambda p: p[1], fraction=0.10, seed=SEED
    )


def a5_dev_speaker_split(records) -> dict:
    parts = speaker_disjoint_split(
        (r.speaker_id for r in records), {"dev_calibration": 0.5, "dev_report": 0.5}, SEED
    )
    where = {s: p for p, ss in parts.items() for s in ss}
    stats: dict[str, Counter] = {p: Counter() for p in parts}
    attacks: dict[str, set] = {p: set() for p in parts}
    for r in records:
        p = where[r.speaker_id]
        stats[p][r.label] += 1
        if r.generator_id:
            attacks[p].add(r.generator_id)
    return {
        "dataset": "ASVspoof 5 dev (track 1 manifest)",
        "unit": "speaker_id (for spoofs: the target identity)",
        "seed": SEED,
        "purpose": "fit calibration / thresholds / fusion weights on dev_calibration; "
        "report dev numbers on dev_report only",
        "caveat": "both halves contain the same attacks (A09-A16): dev_report is "
        "speaker-unseen, not attack-unseen. Attack-unseen results need eval (A17-A32).",
        "parts": {
            p: {
                "n_speakers": len(ss),
                "n_bonafide": stats[p]["bonafide"],
                "n_spoof": stats[p]["spoof"],
                "attacks": sorted(attacks[p]),
                "speakers": ss,
            }
            for p, ss in parts.items()
        },
    }


def emit(path: Path, text: str, check: bool) -> bool:
    if check:
        same = path.exists() and path.read_text() == text
        print(f"{'OK  ' if same else 'DIFF'} {path.relative_to(ROOT)}")
        return same
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    print(f"wrote {path.relative_to(ROOT)}")
    return True


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--la-protocol", type=Path, help="ASVspoof 2019 LA cm eval protocol")
    ap.add_argument("--check", action="store_true", help="verify files instead of writing")
    args = ap.parse_args()

    records = list(read_manifest(A5_DEV))
    ok = emit(OUT_A5, "\n".join(a5_dev_subset(records)) + "\n", args.check)
    if args.la_protocol:
        ok &= emit(OUT_LA, "\n".join(la_eval_subset(args.la_protocol)) + "\n", args.check)
    ok &= emit(OUT_SPK, json.dumps(a5_dev_speaker_split(records), indent=1) + "\n", args.check)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
