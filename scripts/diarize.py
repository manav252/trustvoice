#!/usr/bin/env python
"""Who spoke when in a recording (docs/DIARIZATION.md).

python scripts/diarize.py call.wav
python scripts/diarize.py call.wav --speakers 2 --rttm call.rttm
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def rttm(name: str, segments: list[tuple[float, float, str]]) -> str:
    name = "_".join(name.split())
    return "".join(
        f"SPEAKER {name} 1 {a:.3f} {b - a:.3f} <NA> <NA> {k} <NA> <NA>\n" for a, b, k in segments
    )


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("audio", type=Path)
    ap.add_argument("--speakers", type=int, help="number of speakers, if known")
    ap.add_argument("--rttm", type=Path, help="also write an RTTM file")
    a = ap.parse_args()
    from research.diarization.diarizer import SR, Diarizer
    from research.preprocessing.audio_io import load_audio

    if a.rttm and a.rttm.exists():
        print(f"error: {a.rttm} exists", file=sys.stderr)
        return 1
    try:
        x = load_audio(a.audio, target_sr=SR, mono=True).waveform[0]
        segments = Diarizer()(x, SR, a.speakers)
    except (FileNotFoundError, RuntimeError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    for start, end, who in segments:
        print(f"{start:9.2f} {end:9.2f}  {who}")
    if a.rttm:
        a.rttm.write_text(rttm(a.audio.stem, segments))
    return 0


if __name__ == "__main__":
    sys.exit(main())
