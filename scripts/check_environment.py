#!/usr/bin/env python
"""Verify the TrustVoice research environment.

Prints interpreter / library versions and the compute device, then runs small
functional checks (tensor ops + autograd, audio write/read round-trip, mono
down-mix, resampling, spectral features). Exits non-zero if any check fails.

Usage:
    python scripts/check_environment.py [--json]
"""

from __future__ import annotations

import argparse
import json
import platform
import shutil
import sys
import tempfile
import time
from pathlib import Path


def collect_versions() -> dict[str, str]:
    import librosa
    import numpy
    import scipy
    import sklearn
    import soundfile
    import speechbrain
    import torch
    import torchaudio
    import transformers

    return {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "torchaudio": torchaudio.__version__,
        "numpy": numpy.__version__,
        "scipy": scipy.__version__,
        "scikit-learn": sklearn.__version__,
        "librosa": librosa.__version__,
        "soundfile": soundfile.__version__,
        "libsndfile": soundfile.__libsndfile_version__,
        "transformers": transformers.__version__,
        "speechbrain": speechbrain.__version__,
    }


def collect_device() -> dict[str, object]:
    import torch

    mps = getattr(torch.backends, "mps", None)
    info: dict[str, object] = {
        "cuda_available": torch.cuda.is_available(),
        "cuda_device_count": torch.cuda.device_count(),
        "mps_available": bool(mps and mps.is_available()),
        "cpu_threads": torch.get_num_threads(),
        "mkldnn": torch.backends.mkldnn.is_available(),
        "platform": platform.platform(),
        "ffmpeg": shutil.which("ffmpeg") is not None,
    }
    if torch.cuda.is_available():
        info["cuda_devices"] = [
            torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())
        ]
    return info


def run_functional_checks() -> dict[str, object]:
    """Small end-to-end checks. Raises AssertionError on failure."""
    import numpy as np
    import soundfile as sf
    import torch
    import torchaudio

    results: dict[str, object] = {}

    # 1) tensor op + autograd
    x = torch.randn(64, 64, requires_grad=True)
    (x @ x).sum().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
    t0 = time.perf_counter()
    for _ in range(10):
        torch.randn(1024, 1024) @ torch.randn(1024, 1024)
    results["matmul_1024_x10_s"] = round(time.perf_counter() - t0, 4)

    # 2) audio round-trip: 1 s, 440 Hz, 44.1 kHz stereo -> FLAC -> read
    sr_in, sr_out, f0 = 44100, 16000, 440.0
    t = np.arange(sr_in) / sr_in
    tone = np.sin(2 * np.pi * f0 * t)
    stereo = np.stack([tone, 0.5 * tone], axis=1).astype(np.float32)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "tone.flac"
        sf.write(path, stereo, sr_in)
        data, sr_read = sf.read(path, dtype="float32", always_2d=True)
    assert sr_read == sr_in and data.shape == (sr_in, 2), (sr_read, data.shape)

    # 3) mono down-mix + resample to 16 kHz; spectral peak must stay at f0
    mono = torch.from_numpy(data.T).mean(dim=0, keepdim=True)
    y = torchaudio.functional.resample(mono, sr_in, sr_out)
    assert y.shape == (1, sr_out), y.shape
    spectrum = np.abs(np.fft.rfft(y[0].numpy()))
    peak_hz = float(np.fft.rfftfreq(sr_out, 1 / sr_out)[spectrum.argmax()])
    assert abs(peak_hz - f0) < 2.0, peak_hz
    results["resample_peak_hz"] = peak_hz

    # 4) feature extraction
    mel = torchaudio.transforms.MelSpectrogram(sample_rate=sr_out, n_mels=80)(y)
    assert mel.shape[:2] == (1, 80)
    results["mel_shape"] = list(mel.shape)

    # 5) SpeechBrain inference API importable (no model download here)
    from speechbrain.inference.speaker import EncoderClassifier  # noqa: F401

    results["speechbrain_inference_import"] = True
    return results


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--json", action="store_true", help="print a JSON report")
    args = parser.parse_args()

    report: dict[str, object] = {"versions": collect_versions(), "device": collect_device()}
    try:
        report["checks"] = run_functional_checks()
        report["status"] = "ok"
    except Exception as exc:  # report and fail
        report["status"] = f"FAILED: {type(exc).__name__}: {exc}"

    if args.json:
        print(json.dumps(report, indent=2))
    else:
        for section in ("versions", "device", "checks"):
            print(f"[{section}]")
            for k, v in (report.get(section) or {}).items():
                print(f"  {k:<28} {v}")
        print(f"[status] {report['status']}")
    return 0 if report["status"] == "ok" else 1


if __name__ == "__main__":
    sys.exit(main())
