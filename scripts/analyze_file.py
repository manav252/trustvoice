#!/usr/bin/env python
"""Analyse your own recordings with the pretrained baselines (AASIST + RawNet2, optional ECAPA).

    python scripts/analyze_file.py call.wav
    python scripts/analyze_file.py suspect.mp3 --reference real_1.wav real_2.wav
    python scripts/analyze_file.py *.flac --json results.json

Reads WAV, FLAC, OGG and MP3 (anything libsndfile decodes). Baseline tool: read the caveats
it prints. Setup: scripts/fetch_aasist.sh, scripts/fetch_rawnet2.sh, scripts/fetch_ecapa.py.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from research.inference.analyze import FileAnalyzer  # noqa: E402
from research.preprocessing.audio_io import AudioLoadError  # noqa: E402


def print_report(a) -> None:
    print(f"\n=== {a.path}")
    print(
        f"duration {a.duration_s:.2f} s | file {a.original_sample_rate} Hz, "
        f"{a.original_channels} ch | processing: {', '.join(a.processing) or 'none'}"
    )
    print(f"{len(a.windows)} window(s) of 4.04 s, hop 2 s")
    for d in a.detectors:
        side = "above" if d.above_threshold else "BELOW"
        wins = ", ".join(f"{x:.2f}" for x in d.window_scores)
        llr = f"  LLR {d.file_llr:+.2f} -> {d.vote}" if d.file_llr is not None else ""
        print(
            f"  {d.name:8s} median score {d.file_score:9.4f}  "
            f"({side} threshold {d.threshold:.4f}){llr}  windows: {wins}"
        )
    print(f"  VERDICT: {a.verdict.upper()}")
    if a.speaker:
        s = a.speaker
        print(
            f"  speaker check vs {len(s.references)} reference clip(s): cosine {s.cosine:.3f} "
            f"(threshold {s.threshold:.3f}) -> {'MATCH' if s.match else 'NO MATCH'}"
        )


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("files", nargs="+", type=Path)
    ap.add_argument("--reference", nargs="+", help="clips of the claimed speaker's real voice")
    ap.add_argument(
        "--detectors", nargs="+", default=["aasist5"], choices=["aasist5", "aasist", "rawnet2"]
    )
    ap.add_argument("--json", type=Path, help="also write full results here")
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()

    analyzer = FileAnalyzer(tuple(args.detectors), threads=args.threads)
    out, failed = [], 0
    for f in args.files:
        try:
            a = analyzer.analyze(f, args.reference)
        except AudioLoadError as exc:
            print(f"\n=== {f}\n  ERROR: {exc}")
            failed += 1
            continue
        print_report(a)
        out.append(a.to_dict())
    if out:
        print("\nCaveats:")
        for c in out[0]["caveats"]:
            print(f"  - {c}")
    if args.json:
        args.json.write_text(json.dumps(out, indent=2) + "\n")
        print(f"\nwrote {args.json}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
