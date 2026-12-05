#!/usr/bin/env python
"""Build standardised ASVspoof 5 manifests from the official protocol files.

    python scripts/build_asvspoof5_manifest.py \
        --protocol-dir $TRUSTVOICE_DATA_ROOT/ASVspoof5/protocols \
        --out-dir datasets/manifests/asvspoof5

Writes:
  <out-dir>/{train,dev,eval}.csv       track-1 CM manifests (gitignored: large, reproducible)
  <out-dir>/enroll_{dev,eval}.csv      track-2 enrollment lists (target speaker -> files)
  datasets/metadata/asvspoof5_summary.json   counts + disjointness checks (versioned)

Protocol md5s are verified first; a mismatch aborts unless --skip-md5 is given.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from research.datasets import asvspoof5  # noqa: E402
from research.datasets.manifest import summarize, write_manifest  # noqa: E402


def md5(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--protocol-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, default=ROOT / "datasets/manifests/asvspoof5")
    ap.add_argument(
        "--summary", type=Path, default=ROOT / "datasets/metadata/asvspoof5_summary.json"
    )
    ap.add_argument("--skip-md5", action="store_true")
    args = ap.parse_args()

    checksums = {}
    for name, expected in asvspoof5.PROTOCOL_MD5.items():
        got = md5(args.protocol_dir / name)
        checksums[name] = got
        if got != expected and not args.skip_md5:
            print(f"md5 mismatch for {name}: {got} != {expected}", file=sys.stderr)
            return 1

    all_records = []
    for split in ("train", "dev", "eval"):
        records = list(asvspoof5.iter_track1(args.protocol_dir, split))
        if len(records) != asvspoof5.EXPECTED_ROWS[split]:
            print(f"{split}: {len(records)} rows != README {asvspoof5.EXPECTED_ROWS[split]}")
            return 1
        n = write_manifest(records, args.out_dir / f"{split}.csv")
        print(f"{split}: wrote {n} records")
        all_records.extend(records)

    enroll_counts = {}
    for split in ("dev", "eval"):
        entries = list(asvspoof5.iter_enrollment(args.protocol_dir, split))
        with open(args.out_dir / f"enroll_{split}.csv", "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["target_speaker_id", "audio_paths"])
            for e in entries:
                w.writerow([e.target_speaker_id, ";".join(e.audio_paths)])
        enroll_counts[split] = {
            "targets": len(entries),
            "utterances": sum(len(e.audio_paths) for e in entries),
        }

    summary = summarize(all_records)
    summary["enrollment"] = enroll_counts
    summary["source"] = {
        "zenodo_doi": "10.5281/zenodo.14498691",
        "version": "v0.1",
        "protocol_md5": checksums,
        "license": asvspoof5.LICENSE,
    }
    args.summary.parent.mkdir(parents=True, exist_ok=True)
    args.summary.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"summary -> {args.summary}")
    bad = {k: v for k, v in summary["speaker_overlap"].items() if v}
    bad_gen = {k: v for k, v in summary["generator_overlap"].items() if v}
    print("speaker-disjoint:", not bad, "| generator-disjoint:", not bad_gen)
    return 0


if __name__ == "__main__":
    sys.exit(main())
