#!/usr/bin/env python
"""Audit audio files listed in a manifest against what the dataset declares.

Header audit (fast, every file present on disk): sample rate, channels, format/subtype,
duration. Optional full validation (decode + quality checks) on a seeded random sample.

    python scripts/audit_audio.py --manifest datasets/manifests/asvspoof5/dev.csv \
        --data-root $TRUSTVOICE_DATA_ROOT/ASVspoof5 --validate-sample 2000 \
        --out datasets/metadata/asvspoof5_dev_audio_audit.json

The output is a description of the data, not an experimental result.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from research.datasets.manifest import read_manifest  # noqa: E402
from research.preprocessing.audio_io import AudioLoadError, inspect_audio, load_audio  # noqa: E402
from research.preprocessing.validation import ValidationPolicy, validate_audio  # noqa: E402


def pct(values, qs=(0, 1, 5, 50, 95, 99, 100)):
    if not values:
        return {}
    a = np.asarray(values, dtype=float)
    return {f"p{q}": round(float(np.percentile(a, q)), 3) for q in qs}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--data-root", type=Path, required=True)
    ap.add_argument("--validate-sample", type=int, default=0)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    records = list(read_manifest(args.manifest))
    present, missing, header_errors = [], 0, []
    sr_c, ch_c, fmt_c = Counter(), Counter(), Counter()
    durations = {"bonafide": [], "spoof": []}
    declared_mismatch = 0
    for r in records:
        p = args.data_root / r.audio_path
        if not p.exists():
            missing += 1
            continue
        try:
            info = inspect_audio(p)
        except AudioLoadError as exc:
            header_errors.append({"sample_id": r.sample_id, "error": str(exc)})
            continue
        present.append(r)
        sr_c[info.sample_rate] += 1
        ch_c[info.channels] += 1
        fmt_c[f"{info.format}/{info.subtype}"] += 1
        durations[r.label].append(info.duration_s)
        if r.sample_rate is not None and info.sample_rate != r.sample_rate:
            declared_mismatch += 1

    report = {
        "manifest": str(
            args.manifest.relative_to(ROOT) if args.manifest.is_relative_to(ROOT) else args.manifest
        ),
        "records_in_manifest": len(records),
        "files_present": len(present) + len(header_errors),
        "files_missing": missing,
        "header": {
            "readable": len(present),
            "errors": header_errors[:50],
            "n_errors": len(header_errors),
            "sample_rate": {str(k): v for k, v in sr_c.items()},
            "declared_sample_rate_mismatches": declared_mismatch,
            "channels": {str(k): v for k, v in ch_c.items()},
            "format": dict(fmt_c),
            "duration_s": {k: pct(v) for k, v in durations.items()},
            "duration_below_s": {
                k: {str(t): int(sum(d < t for d in v)) for t in (0.5, 1.0, 4.0)}
                for k, v in durations.items()
            },
        },
    }

    if args.validate_sample and present:
        rng = random.Random(args.seed)
        sample = rng.sample(present, min(args.validate_sample, len(present)))
        codes = {"bonafide": Counter(), "spoof": Counter()}
        n = Counter()
        stats = {
            lab: {
                "rms_dbfs": [],
                "silence_ratio": [],
                "bandwidth_hz": [],
                "clipped_ratio": [],
                "snr_estimate_db": [],
            }
            for lab in codes
        }
        decode_errors = []
        policy = ValidationPolicy(expected_sample_rate=16000)
        for r in sample:
            try:
                d = load_audio(args.data_root / r.audio_path)
            except AudioLoadError as exc:
                decode_errors.append({"sample_id": r.sample_id, "error": str(exc)})
                continue
            v = validate_audio(d.waveform, d.sample_rate, policy)
            n[r.label] += 1
            codes[r.label].update(v.codes() or {"ok"})
            for k in stats[r.label]:
                val = getattr(v.quality, k)
                if val is not None:
                    stats[r.label][k].append(val)
        report["validation_sample"] = {
            "seed": args.seed,
            "requested": args.validate_sample,
            "decoded": dict(n),
            "decode_errors": decode_errors[:50],
            "issue_codes": {k: dict(c) for k, c in codes.items()},
            "quality_percentiles": {
                lab: {k: pct(v, (5, 50, 95)) for k, v in s.items()} for lab, s in stats.items()
            },
            "note": "descriptive statistics of a random sample; not an experimental result",
        }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(
        json.dumps(
            {k: report[k] for k in ("records_in_manifest", "files_present", "files_missing")},
            indent=None,
        )
    )
    print(
        "sample_rate:",
        report["header"]["sample_rate"],
        "| channels:",
        report["header"]["channels"],
        "| format:",
        report["header"]["format"],
        "| header errors:",
        len(header_errors),
    )
    if "validation_sample" in report:
        print("validation:", report["validation_sample"]["issue_codes"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
