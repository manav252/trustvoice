"""Explicit waveform transforms. Each one is opt-in; nothing is applied implicitly."""

from __future__ import annotations

import numpy as np
import torch
import torchaudio

# torchaudio defaults, pinned here so a library default change cannot silently alter results.
RESAMPLE_KWARGS = dict(
    lowpass_filter_width=6,
    rolloff=0.99,
    resampling_method="sinc_interp_hann",
)


def _check(wav: np.ndarray) -> None:
    if wav.ndim != 2:
        raise ValueError(f"expected [channels, samples], got shape {wav.shape}")


def to_mono(wav: np.ndarray, method: str = "mean") -> np.ndarray:
    """Down-mix ``[C, T]`` to ``[1, T]``.

    "mean" averages channels (note: anti-phase content cancels); "first" keeps channel 0.
    """
    _check(wav)
    if wav.shape[0] == 1:
        return wav
    if method == "mean":
        return wav.mean(axis=0, keepdims=True, dtype=np.float32)
    if method == "first":
        return wav[:1].copy()
    raise ValueError(f"unknown mono method {method!r}")


def resample(wav: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    """Band-limited sinc resampling (torchaudio). Returns float32 ``[C, T']``.

    Down-sampling removes content above ``target_sr / 2``; for 16 kHz that is everything above
    8 kHz. That is a property of 16 kHz models, recorded in ``AudioData.processing``.
    """
    _check(wav)
    if orig_sr <= 0 or target_sr <= 0:
        raise ValueError("sample rates must be positive")
    if orig_sr == target_sr:
        return wav
    out = torchaudio.functional.resample(
        torch.from_numpy(np.ascontiguousarray(wav, dtype=np.float32)),
        orig_sr,
        target_sr,
        **RESAMPLE_KWARGS,
    )
    return out.numpy()


def peak_normalize(wav: np.ndarray, peak: float = 0.99, eps: float = 1e-9) -> np.ndarray:
    """Scale so max |x| == ``peak``. Opt-in only (changes absolute level information)."""
    _check(wav)
    m = float(np.abs(wav).max())
    return wav if m < eps else (wav * (peak / m)).astype(np.float32)
