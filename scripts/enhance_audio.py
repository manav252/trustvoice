#!/usr/bin/env python
"""Reduce noise in a WAV file and save the before/after comparison (docs/AUDIO_ENHANCEMENT.md).

    python scripts/enhance_audio.py noisy.wav --out out/noisy
    python scripts/enhance_audio.py noisy.wav --out out/noisy --method both \
        --clean clean.wav --speaker-ref enrolment.wav

Writes one folder per method (nine files each) and downstream.json with the speaker modules'
results on the original and on each enhanced version.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from research.enhancement.config import load_config  # noqa: E402
from research.enhancement.denoise import METHODS  # noqa: E402
from research.enhancement.pipeline import Enhancer, InvalidAudio  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("audio", type=Path)
    ap.add_argument("--out", type=Path, required=True, help="output folder (keep it outside Git)")
    ap.add_argument("--method", choices=(*METHODS, "both"), default="deepfilternet")
    ap.add_argument("--clean", type=Path, help="aligned noise-free recording, for PESQ/STOI/SI-SDR")
    ap.add_argument(
        "--speaker-ref",
        type=Path,
        action="append",
        default=[],
        help="recording of the claimed speaker (repeatable); needs their consent",
    )
    ap.add_argument("--config", type=Path, help="YAML with settings to change")
    ap.add_argument("--device", choices=("auto", "cpu", "cuda"))
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    try:
        enhancer = Enhancer(load_config(a.config, {"device": a.device} if a.device else None))
        down = {}
        for m in METHODS if a.method == "both" else (a.method,):
            r = enhancer.process(a.audio, m, a.clean)
            r.save(a.out / m, a.overwrite)
            if not down:
                down["original"] = enhancer.downstream(r, "original", a.speaker_ref)
            down[m] = enhancer.downstream(r, "enhanced", a.speaker_ref)
        (a.out / "downstream.json").write_text(json.dumps(down, indent=2) + "\n")
    except (InvalidAudio, FileExistsError, FileNotFoundError, RuntimeError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(down, indent=2))
    print(f"saved to {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
