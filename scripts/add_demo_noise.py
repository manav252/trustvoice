#!/usr/bin/env python3
"""Add synthetic street-like noise (rumble, hiss, slow swell) to a 16-bit mono WAV, at 5 dB SNR.

    python3 scripts/add_demo_noise.py speech.wav noisy.wav

Standard library only. For demos, not for measurements.
"""

import array
import math
import random
import sys
import wave


def main() -> int:
    with wave.open(sys.argv[1]) as f:
        rate = f.getframerate()
        if f.getnchannels() != 1 or f.getsampwidth() != 2:
            raise SystemExit("needs a 16-bit mono WAV")
        x = array.array("h", f.readframes(f.getnframes()))
    rng, low, noise = random.Random(1), 0.0, []
    for i in range(len(x)):
        low = 0.98 * low + rng.gauss(0, 1)
        swell = 1 + 0.5 * math.sin(2 * math.pi * 0.3 * i / rate)
        noise.append((low + 2 * rng.gauss(0, 1)) * swell)
    power = sum(v * v for v in x) / sum(v * v for v in noise)
    gain = math.sqrt(power / 10**0.5)
    y = [v + gain * n for v, n in zip(x, noise)]  # noqa: B905 (Python 3.9 on macOS)
    scale = min(1.0, 32000 / max(abs(v) for v in y))
    with wave.open(sys.argv[2], "wb") as f:
        f.setparams((1, 2, rate, 0, "NONE", ""))
        f.writeframes(array.array("h", [round(v * scale) for v in y]).tobytes())
    return 0


if __name__ == "__main__":
    sys.exit(main())
