"""Waveform and STFT spectrogram figures of the original and the enhanced signal.

Fair comparison: both spectrograms use the same STFT, frequency range, time axis and colour
scale. 0 dB is the loudest bin of the ORIGINAL in both, so an overall level drop stays visible
instead of being hidden by per-panel scaling. Nothing is smoothed or enhanced for display.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import librosa
import librosa.display
import numpy as np
from matplotlib.figure import Figure

NAMES = {
    "deepfilternet": "DeepFilterNet3",
    "spectral_gate": "Spectral gating",
    "gtcrn": "GTCRN (real time)",
    "bandpass": "Band-pass (real time)",
}
WAVE_COLORS = ("#52606d", "#2a6f97")  # original, enhanced


@dataclass(frozen=True)
class Spectrograms:
    original_db: np.ndarray  # [freq, frames]
    enhanced_db: np.ndarray
    sr: int
    n_fft: int
    hop: int
    vmin: float
    duration_s: float


def compute(original: np.ndarray, enhanced: np.ndarray, sr: int, cfg: dict) -> Spectrograms:
    if original.shape != enhanced.shape:
        raise ValueError(f"signals differ in length: {original.shape} and {enhanced.shape}")
    win = round(cfg["window_s"] * sr)
    n_fft = 2 ** int(np.ceil(np.log2(win)))
    hop = max(round(cfg["hop_s"] * sr), int(np.ceil(len(original) / cfg["max_frames"])))
    mags = [
        np.abs(librosa.stft(np.asarray(x, np.float32), n_fft=n_fft, win_length=win, hop_length=hop))
        for x in (original, enhanced)
    ]
    ref = max(float(mags[0].max()), 1e-10)
    rng = float(cfg["dynamic_range_db"])
    db = [np.maximum(20 * np.log10(np.maximum(m, 1e-10) / ref), -rng) for m in mags]
    return Spectrograms(db[0], db[1], sr, n_fft, hop, -rng, len(original) / sr)


def _spec(ax, db: np.ndarray, s: Spectrograms, title: str, scale: str):
    im = librosa.display.specshow(
        db,
        sr=s.sr,
        hop_length=s.hop,
        n_fft=s.n_fft,
        x_axis="s",
        y_axis=scale,
        ax=ax,
        cmap="magma",
        vmin=s.vmin,
        vmax=0,
    )
    im.set_rasterized(True)
    ax.set(
        title=title,
        xlabel="Time (s)",
        ylabel="Frequency (Hz)" + (", log" if scale == "log" else ""),
        xlim=(0, s.duration_s),
        ylim=(32 if scale == "log" else 0, s.sr / 2),
    )
    return im


CBAR = "Magnitude (dB, 0 = loudest bin of the original)"


def spectrogram(s: Spectrograms, which: str, title: str) -> Figure:
    """One recording: linear and log frequency."""
    db = {"original": s.original_db, "enhanced": s.enhanced_db}[which]
    fig = Figure(figsize=(10, 7), layout="constrained")
    axes = fig.subplots(2, 1, sharex=True)
    for ax, scale in zip(axes, ("linear", "log"), strict=True):
        im = _spec(ax, db, s, title if scale == "linear" else "", scale)
    axes[0].set_xlabel("")
    fig.colorbar(im, ax=list(axes), label=CBAR)
    return fig


def spectrogram_comparison(s: Spectrograms, title: str) -> Figure:
    fig = Figure(figsize=(14, 8), layout="constrained")
    axes = fig.subplots(2, 2, sharex=True, sharey="row")
    for col, (db, name) in enumerate(((s.original_db, "Original"), (s.enhanced_db, title))):
        for row, scale in enumerate(("linear", "log")):
            im = _spec(axes[row][col], db, s, name if row == 0 else "", scale)
            if col:
                axes[row][col].set_ylabel("")
        axes[0][col].set_xlabel("")
    fig.colorbar(im, ax=axes.ravel().tolist(), label=CBAR)
    return fig


def _envelope(
    x: np.ndarray, sr: int, points: int = 4000
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Minimum and maximum per bin, so no peak is lost when a long signal is drawn."""
    size = max(1, len(x) // points)
    n = len(x) // size
    b = x[: n * size].reshape(n, size)
    return (np.arange(n) + 0.5) * size / sr, b.min(1), b.max(1)


def waveforms(signals: list[tuple[str, np.ndarray, str]], sr: int, limit: float) -> Figure:
    """``signals``: (title, samples, colour), stacked with one amplitude scale ``+-limit``."""
    fig = Figure(figsize=(10, 2.6 * len(signals)), layout="constrained")
    axes = np.atleast_1d(fig.subplots(len(signals), 1, sharex=True, sharey=True))
    for ax, (title, x, color) in zip(axes, signals, strict=True):
        t, lo, hi = _envelope(x, sr)
        ax.fill_between(t, lo, hi, color=color, lw=0.4)
        ax.set(title=title, ylabel="Amplitude", ylim=(-limit, limit), xlim=(0, len(x) / sr))
        ax.grid(alpha=0.25, lw=0.5)
    axes[-1].set_xlabel("Time (s)")
    return fig


def figures(
    original: np.ndarray, enhanced: np.ndarray, sr: int, method: str, cfg: dict
) -> dict[str, Figure]:
    """The six figures by file stem."""
    s = compute(original, enhanced, sr, cfg)
    limit = 1.05 * max(float(np.abs(original).max()), float(np.abs(enhanced).max()), 1e-4)
    name = NAMES.get(method, method)
    o, e = ("Original", original, WAVE_COLORS[0]), (name, enhanced, WAVE_COLORS[1])
    return {
        "original_waveform": waveforms([o], sr, limit),
        "denoised_waveform": waveforms([e], sr, limit),
        "waveform_comparison": waveforms([o, e], sr, limit),
        "original_spectrogram": spectrogram(s, "original", "Original"),
        "denoised_spectrogram": spectrogram(s, "enhanced", name),
        "spectrogram_comparison": spectrogram_comparison(s, name),
    }


def timeline(segments: list[dict], duration_s: float) -> Figure:
    """Who spoke when: one labelled row per speaker, in order of first appearance."""
    names = list(dict.fromkeys(s["speaker"] for s in segments))
    fig = Figure(figsize=(10, 0.9 + 0.4 * len(names)), layout="constrained")
    ax = fig.subplots()
    for row, name in enumerate(names):
        bars = [(s["start_s"], s["end_s"] - s["start_s"]) for s in segments if s["speaker"] == name]
        ax.broken_barh(bars, (row - 0.3, 0.6), facecolor=WAVE_COLORS[1])
    ax.set(xlim=(0, duration_s), ylim=(len(names) - 0.5, -0.5), xlabel="Time (s)")
    ax.set_yticks(range(len(names)), names)
    ax.grid(axis="x", alpha=0.25, lw=0.5)
    ax.set_axisbelow(True)
    return fig


def save(figs: dict[str, Figure], folder: Path, dpi: int) -> list[Path]:
    out = []
    for stem, fig in figs.items():
        out.append(folder / f"{stem}.png")
        fig.savefig(out[-1], dpi=dpi)
    return out
