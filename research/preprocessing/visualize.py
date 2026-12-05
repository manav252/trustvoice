"""Waveform / spectrogram figures for inspection (matplotlib, headless)."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from research.preprocessing.features import SpectralConfig, linear_spectrogram_db, log_mel  # noqa: E402


def plot_audio(
    wav: np.ndarray,
    sr: int,
    title: str,
    out_path: str | Path,
    annotation: str = "",
) -> Path:
    """Save a 3-panel figure: waveform, linear spectrogram (dB), log-mel. ``wav`` is [C, T]."""
    mono = wav.mean(axis=0, keepdims=True)
    cfg = SpectralConfig(
        sample_rate=sr, n_fft=512, win_length=round(0.025 * sr), hop_length=round(0.010 * sr)
    )
    spec = linear_spectrogram_db(mono, cfg)[0]
    mel = log_mel(mono, cfg)[0]
    t = np.arange(mono.shape[1]) / sr
    dur = mono.shape[1] / sr

    fig, axes = plt.subplots(
        3, 1, figsize=(10, 7.5), sharex=True, gridspec_kw={"height_ratios": [1, 1.4, 1.2]}
    )
    axes[0].plot(t, mono[0], lw=0.4, color="#2a6f97")
    axes[0].set_ylim(-1.05, 1.05)
    axes[0].set_ylabel("amplitude")
    axes[0].set_title(f"{title}\n{annotation}" if annotation else title, fontsize=9, loc="left")
    vmax = np.percentile(spec, 99.5)
    axes[1].imshow(
        spec,
        origin="lower",
        aspect="auto",
        cmap="magma",
        extent=[0, dur, 0, sr / 2 / 1000],
        vmin=vmax - 80,
        vmax=vmax,
    )
    axes[1].set_ylabel("kHz (linear)")
    axes[2].imshow(
        mel, origin="lower", aspect="auto", cmap="viridis", extent=[0, dur, 0, mel.shape[0]]
    )
    axes[2].set_ylabel("mel bin")
    axes[2].set_xlabel("time (s)")
    fig.tight_layout()
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=80)
    plt.close(fig)
    return out_path
