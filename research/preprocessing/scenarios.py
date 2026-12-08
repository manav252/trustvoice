"""Everyday-scenario simulations for the robustness test bench (``scripts/scenario_eval.py``).

Each scenario turns a clean 16 kHz clip into an approximation of one situation in
``docs/SCENARIO_COVERAGE.md`` (ids in ``SCENARIOS[...]["covers"]``). They are SIMULATIONS:

- codecs are ffmpeg round trips (no packet-loss concealment, jitter buffer, AGC, echo
  cancellation or noise suppression);
- rooms are synthetic exponential-decay impulse responses, not measured rooms;
- "babble" is a mix of other ASVspoof 5 bona fide speakers, not recorded crowds;
- pink noise is a stand-in for broadband traffic or vehicle rumble.

They show which conditions move the detectors, not how a real phone or room behaves. Real
recordings (T7) remain the evidence.

Every random choice comes from the ``rng`` passed in, so a (clip, scenario, seed) triple always
gives the same audio.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np
from scipy.signal import fftconvolve

from research.preprocessing.codecs import _run, codec_roundtrip
from research.preprocessing.transforms import resample

SR = 16000

# Extra ffmpeg round trips not in ``codecs.CODECS`` (rate, encoder args, container, and the
# codec delay in samples at ``sr``: raw ADTS / MP3 / SBC streams carry no gapless metadata, so
# ffmpeg returns the encoder priming as leading silence; it is cut so the output stays aligned
# with the input. Delays measured by cross-correlation, pinned in tests/test_scenarios.py).
EXTRA_CODECS: dict[str, dict] = {
    "msbc": {"sr": 16000, "encode": ["-c:a", "sbc", "-msbc", "1"], "format": "sbc", "delay": 73},
    "aac64": {
        "sr": 16000,
        "encode": ["-c:a", "aac", "-b:a", "64k"],
        "format": "adts",
        "decode_format": "aac",
        "delay": 1024,
    },
    "mp3_64": {
        "sr": 16000,
        "encode": ["-c:a", "libmp3lame", "-b:a", "64k"],
        "format": "mp3",
        "delay": 1105,
    },
}


def extra_roundtrip(x: np.ndarray, sr: int, name: str) -> np.ndarray:
    """Like ``codec_roundtrip`` for ``EXTRA_CODECS``; output has the input's length and rate."""
    spec = EXTRA_CODECS[name]
    x = np.asarray(x, dtype=np.float64).reshape(-1)
    n, csr = x.size, spec["sr"]
    y = resample(x[None], sr, csr)[0] if csr != sr else x
    pcm = np.clip(y, -1.0, 1.0).astype("<f4").tobytes()
    raw = ["-f", "f32le", "-ar", str(csr), "-ac", "1"]
    coded = _run(raw + ["-i", "pipe:0"] + spec["encode"] + ["-f", spec["format"], "pipe:1"], pcm)
    dec = ["-f", spec.get("decode_format", spec["format"]), "-i", "pipe:0"] + raw + ["pipe:1"]
    out = np.frombuffer(_run(dec, coded), dtype="<f4").astype(np.float64)
    out = out[spec.get("delay", 0) :]
    if csr != sr:
        out = resample(out[None], csr, sr)[0]
    return out[:n] if out.size >= n else np.pad(out, (0, n - out.size))


def rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(x)) + 1e-12))


def mix_at_snr(x: np.ndarray, noise: np.ndarray, snr_db: float) -> np.ndarray:
    """Add ``noise`` (tiled or cut to len(x)) scaled to ``snr_db`` against the whole clip."""
    reps = int(np.ceil(x.size / max(noise.size, 1)))
    nz = np.tile(noise, reps)[: x.size]
    return x + nz * (rms(x) / rms(nz)) / (10 ** (snr_db / 20))


def pink_noise(n: int, rng: np.random.Generator, f_lo: float = 50.0) -> np.ndarray:
    """1/f power spectrum via FFT shaping, with nothing below ``f_lo`` Hz (no DC offset or
    sub-audible rumble, which phones and laptops filter out and which would otherwise hold
    most of the noise power and make the stated SNR meaningless)."""
    spec = np.fft.rfft(rng.standard_normal(n))
    f = np.fft.rfftfreq(n, 1 / SR)
    shape = np.zeros_like(f)
    keep = f >= f_lo
    shape[keep] = 1 / np.sqrt(f[keep])
    return np.fft.irfft(spec * shape, n)


def synthetic_rir(rt60: float, rng: np.random.Generator, sr: int = SR) -> np.ndarray:
    """Direct path plus exponentially decaying noise tail (60 dB down after ``rt60`` s)."""
    t = np.arange(int(rt60 * 1.2 * sr)) / sr
    tail = rng.standard_normal(t.size) * np.exp(-6.9078 * t / rt60)
    tail[: int(0.002 * sr)] = 0.0  # 2 ms gap before the first reflections
    h = 0.3 * tail / (np.sqrt(np.sum(tail**2)) + 1e-12)
    h[0] = 1.0
    return h


def reverb(x: np.ndarray, rt60: float, rng: np.random.Generator) -> np.ndarray:
    y = fftconvolve(x, synthetic_rir(rt60, rng))[: x.size]
    return y * (rms(x) / rms(y))


def packet_loss(
    x: np.ndarray, p: float, rng: np.random.Generator, frame_ms: int = 20
) -> np.ndarray:
    """Zero random 20 ms frames with probability ``p`` (no concealment, a worst case)."""
    y = x.copy()
    f = int(SR * frame_ms / 1000)
    for i in range(0, y.size, f):
        if rng.random() < p:
            y[i : i + f] = 0.0
    return y


def gain_db(x: np.ndarray, db: float, clip: bool = True) -> np.ndarray:
    y = x * (10 ** (db / 20))
    return np.clip(y, -1.0, 1.0) if clip else y


def crop(x: np.ndarray, seconds: float) -> np.ndarray:
    return x[: int(seconds * SR)]


Ctx = dict  # {"babble": [np.ndarray, ...]}: other speakers' clean speech for babble


def babble(x: np.ndarray, snr_db: float, rng: np.random.Generator, ctx: Ctx, talkers: int = 4):
    pool: Sequence[np.ndarray] = ctx["babble"]
    picks = rng.choice(len(pool), size=talkers, replace=False)
    nz = np.zeros(x.size)
    for k in picks:
        s = pool[k]
        start = int(rng.integers(0, max(1, s.size - x.size)))
        seg = np.tile(s, int(np.ceil(x.size / s.size)) + 1)[start : start + x.size]
        nz += seg / rms(seg)
    return mix_at_snr(x, nz, snr_db)


Fn = Callable[[np.ndarray, np.random.Generator, Ctx], np.ndarray]


def _c(name: str) -> Fn:
    return lambda x, rng, ctx: codec_roundtrip(x, SR, name).astype(np.float64)


def _e(name: str) -> Fn:
    return lambda x, rng, ctx: extra_roundtrip(x, SR, name)


SCENARIOS: dict[str, dict] = {
    "clean": {"covers": "A1", "desc": "no change", "fn": lambda x, rng, ctx: x},
    # channels
    "gsm_fr": {"covers": "C2", "desc": "GSM full rate, 8 kHz (2G call)", "fn": _c("gsm_fr")},
    "gsm_fr_loss5": {
        "covers": "C2",
        "desc": "GSM full rate with 5 % of 20 ms frames lost (no concealment)",
        "fn": lambda x, rng, ctx: packet_loss(_c("gsm_fr")(x, rng, ctx), 0.05, rng),
    },
    "opus_nb12": {
        "covers": "C4",
        "desc": "Opus 12 kbit/s narrowband (WhatsApp call, weak link)",
        "fn": _c("opus_nb12"),
    },  # fmt: skip
    "opus_wb24": {
        "covers": "C4",
        "desc": "Opus 24 kbit/s wideband (WhatsApp call)",
        "fn": _c("opus_wb24"),
    },  # fmt: skip
    "opus_wb24_x3": {
        "covers": "C5",
        "desc": "Opus 24 kbit/s wideband, encoded 3 times (voice note forwarded twice)",
        "fn": lambda x, rng, ctx: _c("opus_wb24")(
            _c("opus_wb24")(_c("opus_wb24")(x, rng, ctx), rng, ctx), rng, ctx
        ),
    },  # fmt: skip
    "msbc": {
        "covers": "C8, D4",
        "desc": "Bluetooth mSBC, 16 kHz (earbuds or car on a call)",
        "fn": _e("msbc"),
    },  # fmt: skip
    "aac64": {"covers": "C9", "desc": "AAC 64 kbit/s (social media video)", "fn": _e("aac64")},
    "mp3_64": {"covers": "C9", "desc": "MP3 64 kbit/s (shared audio file)", "fn": _e("mp3_64")},
    # acoustic
    "babble_snr10": {
        "covers": "A2",
        "desc": "4 other talkers at 10 dB SNR (busy place)",
        "fn": lambda x, rng, ctx: babble(x, 10, rng, ctx),
    },  # fmt: skip
    "babble_snr5": {
        "covers": "A2",
        "desc": "4 other talkers at 5 dB SNR (crowd, market)",
        "fn": lambda x, rng, ctx: babble(x, 5, rng, ctx),
    },  # fmt: skip
    "pink_snr10": {
        "covers": "A2, A3",
        "desc": "pink noise at 10 dB SNR (traffic, vehicle rumble)",
        "fn": lambda x, rng, ctx: mix_at_snr(x, pink_noise(x.size, rng), 10),
    },  # fmt: skip
    "white_snr20": {
        "covers": "A2",
        "desc": "white noise at 20 dB SNR (hiss)",
        "fn": lambda x, rng, ctx: mix_at_snr(x, rng.standard_normal(x.size), 20),
    },  # fmt: skip
    "reverb_rt03": {
        "covers": "A5",
        "desc": "synthetic room, RT60 0.3 s (small room)",
        "fn": lambda x, rng, ctx: reverb(x, 0.3, rng),
    },  # fmt: skip
    "reverb_rt08": {
        "covers": "A5",
        "desc": "synthetic room, RT60 0.8 s (hall, bathroom)",
        "fn": lambda x, rng, ctx: reverb(x, 0.8, rng),
    },  # fmt: skip
    "clipped": {
        "covers": "A7",
        "desc": "+20 dB gain, clipped (shouting, mic too close)",
        "fn": lambda x, rng, ctx: gain_db(x, 20),
    },  # fmt: skip
    "quiet": {
        "covers": "A7",
        "desc": "-30 dB (far from the mic)",
        "fn": lambda x, rng, ctx: gain_db(x, -30),
    },  # fmt: skip
    # speech length
    "short_2s": {
        "covers": "S1",
        "desc": "first 2 s only (tiled to 4 s by the model input)",
        "fn": lambda x, rng, ctx: crop(x, 2.0),
    },  # fmt: skip
    "short_1s": {"covers": "S1", "desc": "first 1 s only", "fn": lambda x, rng, ctx: crop(x, 1.0)},
    # combined everyday situations
    "street_call": {
        "covers": "U1, A2 + C2",
        "desc": "babble at 10 dB, then a GSM call",
        "fn": lambda x, rng, ctx: _c("gsm_fr")(babble(x, 10, rng, ctx), rng, ctx),
    },
    "car_bluetooth": {
        "covers": "A3 + C8",
        "desc": "small room, pink noise at 10 dB, then Bluetooth mSBC",
        "fn": lambda x, rng, ctx: _e("msbc")(
            mix_at_snr(reverb(x, 0.3, rng), pink_noise(x.size, rng), 10), rng, ctx
        ),
    },
}


def apply(name: str, x: np.ndarray, seed: int, ctx: Ctx) -> np.ndarray:
    """Scenario ``name`` on 16 kHz mono float ``x``; deterministic for a given ``seed``."""
    rng = np.random.default_rng(seed)
    return np.asarray(
        SCENARIOS[name]["fn"](np.asarray(x, dtype=np.float64), rng, ctx), dtype=np.float64
    )
