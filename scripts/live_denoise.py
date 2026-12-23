#!/usr/bin/env python
"""Real-time noise reduction from the microphone, or a timing test on a WAV file.

    python scripts/live_denoise.py                       # microphone -> headphones, Ctrl+C stops
    python scripts/live_denoise.py --wav noisy.wav --out clean.wav

Use headphones: with loudspeakers the output feeds back into the microphone. Nothing is recorded.
Needs only requirements-live.txt (no torch). With --wav the file goes through in blocks
of 16 ms, exactly as live audio would, and the time spent on every block is reported.
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from research.enhancement.live import BandpassStream, GtcrnStream  # noqa: E402

SR, BLOCK = 16000, 256


def timing(stream, x: np.ndarray) -> tuple[np.ndarray, dict]:
    out, ms = [], []
    for i in range(0, len(x), BLOCK):
        t = time.perf_counter()
        out.append(stream.push(x[i : i + BLOCK]))
        ms.append(1000 * (time.perf_counter() - t))
    budget = 1000 * BLOCK / SR
    return np.concatenate(out), {
        "block_ms": budget,
        "mean_ms": round(float(np.mean(ms)), 3),
        "p99_ms": round(float(np.percentile(ms, 99)), 3),
        "max_ms": round(float(np.max(ms)), 3),
        "blocks_too_slow": int(np.sum(np.array(ms) > budget)),
        "blocks": len(ms),
        "cpu_share_pct": round(100 * float(np.mean(ms)) / budget, 2),
    }


def microphone(stream) -> None:
    import sounddevice as sd

    late = 0

    def callback(indata, outdata, frames, when, status):
        nonlocal late
        late += bool(status)
        outdata[:, 0] = np.clip(stream.push(indata[:, 0]), -1, 1)

    with sd.Stream(samplerate=SR, blocksize=BLOCK, channels=1, dtype="float32", callback=callback):
        print("Running. Speak; Ctrl+C stops.")
        try:
            while True:
                time.sleep(0.5)
        except KeyboardInterrupt:
            print(f"\nStopped. Audio interruptions: {late}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--method", choices=("gtcrn", "bandpass"), default="gtcrn")
    ap.add_argument("--limit-db", type=float, help="gtcrn: remove at most this much noise")
    ap.add_argument("--wav", type=Path)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    try:
        stream = BandpassStream(SR) if a.method == "bandpass" else GtcrnStream(a.limit_db)
        if a.wav is None:
            microphone(stream)
            return 0
        import soundfile as sf

        if a.out and a.out.exists():
            raise FileExistsError(f"{a.out} exists")
        x, sr = sf.read(a.wav, dtype="float32", always_2d=True)
        x = x.mean(1)
        if sr != SR:
            print(f"resampled from {sr} to {SR} Hz")
            k = math.gcd(sr, SR)
            x = resample_poly(x, SR // k, sr // k).astype(np.float32)
        y, t = timing(stream, x)
        print(t)
        if a.out:
            sf.write(a.out, np.clip(y, -1, 1), SR)
    except ModuleNotFoundError as exc:
        print(f"error: pip install {exc.name}", file=sys.stderr)
        return 1
    except (OSError, RuntimeError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
