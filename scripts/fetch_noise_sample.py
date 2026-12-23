#!/usr/bin/env python3
"""Make the noisy sample for the Noise Cleaner app: people speaking in strong wind, 27 s.

    python3 scripts/fetch_noise_sample.py

Standard library only. Real speech and real wind, mixed here; the file is kept in the data folder,
not in Git. For demos, not for measurements. The winds are ones a small loudspeaker can play: wind
straight on a microphone is mostly rumble below 250 Hz, which laptops and phones leave out.

- Wind: FSD50K (Freesound), CC0: 380941 "wind in bushes edited.wav" and
  344887 "Sound Of Strong Wind".
- Speech: Microsoft MS-SNSD, clean_test, from the PTDB-TUG (ODbL 1.0) and Edinburgh 56-speaker
  (CC BY 4.0) datasets.
"""

import array
import hashlib
import io
import math
import os
import sys
import urllib.request
import wave
from pathlib import Path

SPEECH = "https://raw.githubusercontent.com/microsoft/MS-SNSD/master/clean_test/{}.wav"
WIND = "https://huggingface.co/datasets/Fhrozen/FSD50k/resolve/main/clips/{}.wav"
# speech, wind, speech level minus wind level in dB, and the checksums of both files
PARTS = [
    (
        "clnsp13",
        "dev/380941",
        -2,
        "0ce20201462a78f8db3cf960d93ebc57c9f9203422814ce989aa09b7099abd17",
        "bf73ddce0ef532b32cc69e1f78cdacd3b972e3cc6e1bce1ec142f07ace158312",
    ),
    (
        "clnsp10",
        "eval/344887",
        -3,
        "dc3e7fe88259ff3a86270f3a350f450dc4d56c57c3d84c4a7f6e9bd948502306",
        "caeeb421f0fe39e97b591fb8d113918522b01acbc28a3825cf3d9c5f203c9921",
    ),
]


def fetch(url, sha256):
    with urllib.request.urlopen(url, timeout=60) as r:
        data = r.read()
    if hashlib.sha256(data).hexdigest() != sha256:
        raise SystemExit(f"{url} has changed; not used")
    with wave.open(io.BytesIO(data)) as f:
        assert f.getnchannels() == 1 and f.getsampwidth() == 2
        x = array.array("h", f.readframes(f.getnframes()))
        return [v / 32768 for v in x], f.getframerate()


def to_16k(x, rate, n):
    """The first n samples at 16 kHz (windowed-sinc low-pass at 7.5 kHz); repeats if too short."""
    step, half, cut = rate / 16000, 24, 15000 / rate
    out = []
    for i in range(n):
        at = i * step
        first = int(at) - half + 1
        s = 0.0
        for k in range(first, first + 2 * half):
            d = at - k
            sinc = cut if d == 0 else math.sin(math.pi * cut * d) / (math.pi * d)
            s += x[k % len(x)] * sinc * (0.5 + 0.5 * math.cos(math.pi * d / half))
        out.append(s)
    return out


def main():
    root = Path(os.environ.get("TRUSTVOICE_DATA_ROOT", Path.home() / "trustvoice-data"))
    mixed = []
    for speech, wind, snr, sha_speech, sha_wind in PARTS:
        voice, rate = fetch(SPEECH.format(speech), sha_speech)
        assert rate == 16000
        noise = to_16k(*fetch(WIND.format(wind), sha_wind), len(voice))
        gain = math.sqrt(sum(v * v for v in voice) / sum(v * v for v in noise) / 10 ** (snr / 10))
        part = [v + gain * n for v, n in zip(voice, noise)]  # noqa: B905 (Python 3.9)
        scale = 0.9 / max(abs(v) for v in part)
        fade = 800  # 50 ms
        for i, v in enumerate(part):
            mixed.append(v * scale * min(1, (i + 1) / fade, (len(part) - i) / fade))
    out = root / "wind_sample" / "windy_voice.wav"
    out.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(out), "wb") as f:
        f.setparams((1, 2, 16000, 0, "NONE", ""))
        f.writeframes(array.array("h", [round(v * 32767) for v in mixed]).tobytes())
    print(f"{len(mixed) / 16000:.0f} s of speech in wind: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
