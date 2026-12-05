"""Simulated channel degradations (telephony). These are simulations, not real call audio.

G.711 mu-law (segmented, 8-bit), not the continuous mu-law formula of
``torchaudio.functional.mu_law_encoding``:

- decoder: the standard G.711 expansion (same output as ffmpeg and g711.c ``ulaw2linear``);
- encoder: ffmpeg/libavcodec ``pcm_mulaw`` construction, a 14-bit lookup table whose decision
  thresholds are the rounded midpoints between adjacent output levels.

``tests/test_degradation.py`` checks both directions byte-for-byte against the installed ffmpeg
over all 65,536 int16 inputs. Note: the truncating encoder in the classic ``g711.c`` reference
differs from ffmpeg on 512/65,536 inputs (one step, at negative segment boundaries).
"""

from __future__ import annotations

import numpy as np

from research.preprocessing.transforms import resample

_BIAS = 0x84
TELEPHONY_SR = 8000


def float_to_pcm16(x: np.ndarray) -> np.ndarray:
    """[-1, 1] float -> int16 with rounding and saturation (same scale as soundfile)."""
    return np.clip(np.round(x * 32768.0), -32768, 32767).astype(np.int16)


def pcm16_to_float(x: np.ndarray) -> np.ndarray:
    return (x.astype(np.float32) / 32768.0).astype(np.float32)


def _build_ffmpeg_ulaw_table() -> np.ndarray:
    """Replicates libavcodec ``build_xlaw_table(linear_to_ulaw, ulaw2linear, 0xff)``."""
    mask = 0xFF
    dec = mulaw_decode(np.arange(256, dtype=np.uint8)).astype(np.int32)
    table = np.empty(16384, dtype=np.uint8)
    table[8192] = mask
    j = 1
    for i in range(127):
        v1, v2 = int(dec[i ^ mask]), int(dec[(i + 1) ^ mask])
        v = (v1 + v2 + 4) >> 3
        if j < v:
            table[8192 - v + 1 : 8192 - j + 1] = i ^ (mask ^ 0x80)
            table[8192 + j : 8192 + v] = i ^ mask
            j = v
    table[1 : 8192 - j + 1] = 127 ^ (mask ^ 0x80)
    table[8192 + j :] = 127 ^ mask
    table[0] = table[1]
    return table


def mulaw_encode(pcm16: np.ndarray) -> np.ndarray:
    """int16 linear PCM -> uint8 G.711 mu-law codes (byte-identical to ffmpeg pcm_mulaw)."""
    return _ULAW_TABLE[(pcm16.astype(np.int32) + 32768) >> 2]


def mulaw_decode(codes: np.ndarray) -> np.ndarray:
    """uint8 G.711 mu-law codes -> int16 linear PCM (standard G.711 expansion)."""
    u = (~codes.astype(np.int32)) & 0xFF
    t = (((u & 0x0F) << 3) + _BIAS) << ((u & 0x70) >> 4)
    return np.where(u & 0x80, _BIAS - t, t - _BIAS).astype(np.int16)


_ULAW_TABLE = _build_ffmpeg_ulaw_table()


def mulaw_roundtrip(wav: np.ndarray, sr: int, telephony_sr: int = TELEPHONY_SR) -> np.ndarray:
    """Simulate a narrowband G.711 mu-law channel and return audio at the input rate.

    ``[C, T]`` float at ``sr`` -> resample to ``telephony_sr`` -> 16-bit -> mu-law encode ->
    decode -> float -> resample back to ``sr``. Output length equals input length.
    Not modelled: packet loss, jitter, AGC, echo cancellation, noise suppression, VAD/DTX.
    """
    if wav.ndim != 2:
        raise ValueError(f"expected [channels, samples], got {wav.shape}")
    n = wav.shape[1]
    narrow = resample(wav, sr, telephony_sr)
    coded = pcm16_to_float(mulaw_decode(mulaw_encode(float_to_pcm16(narrow))))
    back = resample(coded, telephony_sr, sr)
    if back.shape[1] < n:
        back = np.pad(back, ((0, 0), (0, n - back.shape[1])))
    return np.ascontiguousarray(back[:, :n], dtype=np.float32)
