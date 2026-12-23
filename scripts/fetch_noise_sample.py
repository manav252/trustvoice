#!/usr/bin/env python
"""Make the noisy sample for the Noise Cleaner app: about 15 s, kept in the data folder, not in Git.

    python scripts/fetch_noise_sample.py

Takes the noisiest of 60 recordings of the VoiceBank + DEMAND test set (Valentini-Botinhao,
CC BY 4.0, from JacobLinCool/VoiceBank-DEMAND-16k): speech played with real background noise.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

import soundfile as sf  # noqa: E402
from enhancement_eval import vbdemand_pairs  # noqa: E402

from research.paths import data_root  # noqa: E402


def main() -> int:
    ranked = sorted(
        (10 * np.log10(np.mean(c**2) / np.mean((y - c) ** 2)), name, y, sr)
        for name, c, y, sr in vbdemand_pairs(60)
    )
    parts, used, length = [], [], 0.0
    for snr, name, y, sr in ranked:
        assert sr == 16000
        parts.append(y)
        used.append(f"{name} (SNR {snr:.1f} dB)")
        length += len(y) / sr
        if length >= 15:
            break
    out = data_root() / "noise_sample"
    out.mkdir(parents=True, exist_ok=True)
    sf.write(out / "noisy_sample.wav", np.concatenate(parts), 16000, subtype="PCM_16")
    (out / "noisy_sample_source.txt").write_text(
        "VoiceBank + DEMAND test set, C. Valentini-Botinhao, University of Edinburgh, CC BY 4.0.\n"
        "Recordings joined, otherwise unchanged: " + ", ".join(used) + "\n"
    )
    print(f"{length:.1f} s:", ", ".join(used))
    return 0


if __name__ == "__main__":
    sys.exit(main())
