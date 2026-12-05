"""Spectral front-ends with explicit, recorded configurations.

Raw-waveform models (AASIST, RawNet2) consume the waveform directly; these features are for
analysis, visualisation, and spectral baselines (LFCC is the classic ASVspoof CM front-end).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import torch
import torchaudio


@dataclass(frozen=True, slots=True)
class SpectralConfig:
    sample_rate: int = 16000
    n_fft: int = 512
    win_length: int = 400  # 25 ms @ 16 kHz
    hop_length: int = 160  # 10 ms @ 16 kHz
    n_mels: int = 80
    n_lfcc: int = 60
    n_mfcc: int = 40
    f_min: float = 0.0
    f_max: float | None = None  # None => Nyquist

    def to_dict(self) -> dict:
        return asdict(self)


def _t(wav: np.ndarray) -> torch.Tensor:
    if wav.ndim != 2:
        raise ValueError(f"expected [channels, samples], got {wav.shape}")
    return torch.from_numpy(np.ascontiguousarray(wav, dtype=np.float32))


def log_mel(wav: np.ndarray, cfg: SpectralConfig = SpectralConfig()) -> np.ndarray:
    """``[C, n_mels, frames]`` log (natural) mel power spectrogram."""
    mel = torchaudio.transforms.MelSpectrogram(
        sample_rate=cfg.sample_rate,
        n_fft=cfg.n_fft,
        win_length=cfg.win_length,
        hop_length=cfg.hop_length,
        n_mels=cfg.n_mels,
        f_min=cfg.f_min,
        f_max=cfg.f_max,
    )(_t(wav))
    return torch.log(mel + 1e-6).numpy()


def lfcc(wav: np.ndarray, cfg: SpectralConfig = SpectralConfig()) -> np.ndarray:
    """``[C, n_lfcc, frames]`` linear-frequency cepstral coefficients."""
    return torchaudio.transforms.LFCC(
        sample_rate=cfg.sample_rate,
        n_filter=128,
        n_lfcc=cfg.n_lfcc,
        f_min=cfg.f_min,
        f_max=cfg.f_max,
        speckwargs=dict(n_fft=cfg.n_fft, win_length=cfg.win_length, hop_length=cfg.hop_length),
    )(_t(wav)).numpy()


def mfcc(wav: np.ndarray, cfg: SpectralConfig = SpectralConfig()) -> np.ndarray:
    """``[C, n_mfcc, frames]`` mel-frequency cepstral coefficients."""
    return torchaudio.transforms.MFCC(
        sample_rate=cfg.sample_rate,
        n_mfcc=cfg.n_mfcc,
        melkwargs=dict(
            n_fft=cfg.n_fft,
            win_length=cfg.win_length,
            hop_length=cfg.hop_length,
            n_mels=cfg.n_mels,
            f_min=cfg.f_min,
            f_max=cfg.f_max,
        ),
    )(_t(wav)).numpy()


def linear_spectrogram_db(wav: np.ndarray, cfg: SpectralConfig = SpectralConfig()) -> np.ndarray:
    """``[C, n_fft//2+1, frames]`` power spectrogram in dB (for visualisation)."""
    spec = torchaudio.transforms.Spectrogram(
        n_fft=cfg.n_fft, win_length=cfg.win_length, hop_length=cfg.hop_length, power=2.0
    )(_t(wav))
    return (10 * torch.log10(spec + 1e-10)).numpy()
