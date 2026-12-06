"""Real speech-codec round trips through ffmpeg (simulated channels, not real call audio).

Each condition resamples the 16 kHz input to the codec's rate with our own resampler, encodes
and decodes it with the installed ffmpeg, and resamples back. The output has the input's
length (codec delay is not compensated beyond what the container handles; a few ms do not
matter for 4 s windows). Not modelled: packet loss, jitter buffers, AGC, echo cancellation,
noise suppression, DTX/comfort noise.

Conditions (chosen to cover common call paths with encoders this ffmpeg build has; it has no
AMR-NB/AMR-WB encoder, so mobile AMR is not covered):

- ``gsm_fr``: GSM 06.10 full rate, 8 kHz, 13 kbit/s (2G mobile).
- ``opus_nb12``: Opus, 8 kHz input (narrowband), 12 kbit/s, VoIP mode (VoIP on poor links).
- ``opus_wb24``: Opus, 16 kHz input (wideband), 24 kbit/s, VoIP mode (app and web calls).
- ``g722``: G.722 ADPCM, 16 kHz, 64 kbit/s ("HD voice").
"""

from __future__ import annotations

import subprocess

import numpy as np

from research.preprocessing.transforms import resample

CODECS: dict[str, dict] = {
    "gsm_fr": {"sr": 8000, "encode": ["-c:a", "libgsm"], "format": "gsm"},
    "opus_nb12": {
        "sr": 8000,
        "encode": ["-c:a", "libopus", "-b:a", "12k", "-application", "voip"],
        "format": "ogg",
    },
    "opus_wb24": {
        "sr": 16000,
        "encode": ["-c:a", "libopus", "-b:a", "24k", "-application", "voip"],
        "format": "ogg",
    },
    "g722": {"sr": 16000, "encode": ["-c:a", "g722"], "format": "g722"},
}
_FF = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin"]


def ffmpeg_version() -> str:
    out = subprocess.run(["ffmpeg", "-version"], capture_output=True, text=True, check=True)
    return out.stdout.splitlines()[0]


def _run(args: list[str], data: bytes) -> bytes:
    p = subprocess.run(_FF + args, input=data, capture_output=True, check=False)
    if p.returncode != 0:
        raise RuntimeError(f"ffmpeg failed: {p.stderr.decode(errors='replace').strip()}")
    return p.stdout


def codec_roundtrip(mono: np.ndarray, sr: int, codec: str) -> np.ndarray:
    """1-D float audio at ``sr`` -> encoded and decoded with ``codec`` -> same length and rate."""
    if codec not in CODECS:
        raise ValueError(f"unknown codec {codec!r}; choose from {sorted(CODECS)}")
    spec = CODECS[codec]
    x = np.asarray(mono, dtype=np.float64).reshape(-1)
    n, csr = x.size, spec["sr"]
    y = resample(x[None], sr, csr)[0] if csr != sr else x
    pcm = np.clip(y, -1.0, 1.0).astype("<f4").tobytes()
    raw = ["-f", "f32le", "-ar", str(csr), "-ac", "1"]
    coded = _run(raw + ["-i", "pipe:0"] + spec["encode"] + ["-f", spec["format"], "pipe:1"], pcm)
    dec_in = ["-f", spec["format"]]
    out = np.frombuffer(_run(dec_in + ["-i", "pipe:0"] + raw + ["pipe:1"], coded), dtype="<f4")
    out = out.astype(np.float64)
    if csr != sr:
        out = resample(out[None], csr, sr)[0]
    out = out[:n] if out.size >= n else np.pad(out, (0, n - out.size))
    return out.astype(np.float32)
