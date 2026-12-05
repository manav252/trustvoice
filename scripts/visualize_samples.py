#!/usr/bin/env python
"""Plot waveform + spectrograms for a seeded selection of manifest samples present on disk.

Selects ``--bonafide`` bona fide utterances and one spoof per generator (up to ``--spoofs``),
loads each through the standard pipeline, validates it, and writes one PNG per sample plus an
index JSON with the validation report.

    python scripts/visualize_samples.py --manifest datasets/manifests/asvspoof5/dev.csv \
        --data-root $TRUSTVOICE_DATA_ROOT/ASVspoof5 --out-dir docs/figures/day3
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from research.datasets.manifest import read_manifest  # noqa: E402
from research.preprocessing.audio_io import load_audio  # noqa: E402
from research.preprocessing.validation import validate_audio  # noqa: E402
from research.preprocessing.visualize import plot_audio  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--data-root", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--bonafide", type=int, default=2)
    ap.add_argument("--spoofs", type=int, default=4)
    ap.add_argument("--seed", type=int, default=1234)
    args = ap.parse_args()

    present = [r for r in read_manifest(args.manifest) if (args.data_root / r.audio_path).exists()]
    rng = random.Random(args.seed)
    rng.shuffle(present)
    chosen = [r for r in present if r.label == "bonafide"][: args.bonafide]
    seen_gen: set[str] = set()
    for r in present:
        if r.label == "spoof" and r.generator_id not in seen_gen and len(seen_gen) < args.spoofs:
            seen_gen.add(r.generator_id)
            chosen.append(r)

    index = []
    for r in chosen:
        d = load_audio(args.data_root / r.audio_path)
        v = validate_audio(d.waveform, d.sample_rate)
        q = v.quality
        tag = "bonafide" if r.label == "bonafide" else f"spoof {r.generator_id}"
        name = (
            f"{r.sample_id.split(':')[1]}_{r.label}{'_' + r.generator_id if r.generator_id else ''}"
        )
        ann = (
            f"{d.original.format}/{d.original.subtype} {d.sample_rate} Hz {d.duration_s:.2f}s | "
            f"RMS {q.rms_dbfs:.1f} dBFS | silence {q.silence_ratio:.0%} | "
            f"BW99 {q.bandwidth_hz:.0f} Hz | issues: {','.join(sorted(v.codes())) or 'none'}"
        )
        out = plot_audio(
            d.waveform,
            d.sample_rate,
            f"ASVspoof 5 dev | {r.sample_id} | {tag} | speaker {r.speaker_id}",
            args.out_dir / f"{name}.png",
            ann,
        )
        index.append(
            {
                "sample_id": r.sample_id,
                "label": r.label,
                "generator_id": r.generator_id,
                "figure": out.name,
                "issues": sorted(v.codes()),
                "quality": q.to_dict(),
            }
        )
        print(out)
    (args.out_dir / "index.json").write_text(
        json.dumps({"seed": args.seed, "manifest": args.manifest.name, "samples": index}, indent=2)
        + "\n"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
