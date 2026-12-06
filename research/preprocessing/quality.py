"""Signal-quality measurements (descriptive statistics; nothing here modifies audio).

These are inputs for validation now and candidate features for the quality branch later.
They are simple, documented estimators, not perceptual quality scores. ``snr_estimate_db`` in
particular is a heuristic (energy-percentile ratio) and must be labelled as an estimate.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

EPS = 1e-12


def _db(x: float) -> float:
    return float(20 * np.log10(max(x, EPS)))


@dataclass(frozen=True, slots=True)
class QualityReport:
    duration_s: float
    sample_rate: int
    channels: int
    peak_dbfs: float
    rms_dbfs: float
    dc_offset: float
    clipped_ratio: float  # fraction of samples with |x| >= clip_threshold
    longest_clip_run: int  # longest run of consecutive clipped samples (any channel)
    silence_ratio: float  # fraction of frames with RMS below silence_threshold_dbfs
    snr_estimate_db: float | None  # heuristic; None if too few frames
    # freq below which 99% of spectral energy lies. On speech this tracks spectral tilt, not the
    # band edge (a hard 7.7 kHz cutoff can read ~3 kHz); use only to flag 8 kHz-band audio.
    bandwidth_hz: float | None
    non_finite: int  # count of NaN/inf samples

    def to_dict(self) -> dict:
        return asdict(self)


def _longest_run(mask: np.ndarray) -> int:
    best = 0
    for row in np.atleast_2d(mask):
        if not row.any():
            continue
        padded = np.concatenate([[0], row.astype(np.int8), [0]])
        d = np.diff(padded)
        starts, ends = np.flatnonzero(d == 1), np.flatnonzero(d == -1)
        best = max(best, int((ends - starts).max()))
    return best


def frame_rms_dbfs(mono: np.ndarray, frame: int, hop: int) -> np.ndarray:
    if mono.size < frame:
        return np.array([_db(float(np.sqrt(np.mean(mono**2)))) if mono.size else -240.0])
    n = 1 + (mono.size - frame) // hop
    idx = np.arange(frame)[None, :] + hop * np.arange(n)[:, None]
    rms = np.sqrt(np.mean(mono[idx] ** 2, axis=1))
    return 20 * np.log10(np.maximum(rms, EPS))


def analyze_quality(
    wav: np.ndarray,
    sr: int,
    *,
    clip_threshold: float = 0.999,
    silence_threshold_dbfs: float = -50.0,
    frame_s: float = 0.025,
    hop_s: float = 0.010,
    bandwidth_energy: float = 0.99,
) -> QualityReport:
    """Compute a :class:`QualityReport` for ``[C, T]`` float audio."""
    if wav.ndim != 2:
        raise ValueError(f"expected [channels, samples], got {wav.shape}")
    finite = np.isfinite(wav)
    non_finite = int((~finite).sum())
    x = np.where(finite, wav, 0.0).astype(np.float64)
    n = x.shape[1]
    if n == 0:
        return QualityReport(0.0, sr, x.shape[0], -240.0, -240.0, 0.0, 0.0, 0, 1.0, None, None, 0)

    clipped = np.abs(x) >= clip_threshold
    mono = x.mean(axis=0)
    frame, hop = max(1, round(frame_s * sr)), max(1, round(hop_s * sr))
    frames_db = frame_rms_dbfs(mono, frame, hop)

    snr = None
    if frames_db.size >= 10:
        # heuristic: loud frames (95th pct) vs quiet frames (10th pct)
        snr = float(np.percentile(frames_db, 95) - np.percentile(frames_db, 10))

    bandwidth = None
    if n >= 256 and np.any(mono):
        power = np.abs(np.fft.rfft(mono)) ** 2
        cum = np.cumsum(power)
        k = int(np.searchsorted(cum, bandwidth_energy * cum[-1]))
        bandwidth = float(np.fft.rfftfreq(n, 1 / sr)[min(k, power.size - 1)])

    return QualityReport(
        duration_s=n / sr,
        sample_rate=sr,
        channels=x.shape[0],
        peak_dbfs=_db(float(np.abs(x).max())),
        rms_dbfs=_db(float(np.sqrt(np.mean(x**2)))),
        dc_offset=float(x.mean()),
        clipped_ratio=float(clipped.mean()),
        longest_clip_run=_longest_run(clipped),
        silence_ratio=float(np.mean(frames_db < silence_threshold_dbfs)),
        snr_estimate_db=snr,
        bandwidth_hz=bandwidth,
        non_finite=non_finite,
    )


def high_band_db(
    mono: np.ndarray,
    sr: int,
    *,
    low: tuple[float, float] = (300.0, 3400.0),
    high: tuple[float, float] = (4500.0, 7500.0),
    frame: int = 512,
) -> float | None:
    """Mean power density in ``high`` relative to ``low``, in dB (Hann frames, 50 % overlap).

    Narrowband telephone audio (8 kHz sampling, then upsampled) has almost nothing above
    4 kHz, so it reads far below wideband speech. Densities (power per Hz) are compared, so the
    value does not depend on the band widths. ``high`` starts at 4.5 kHz to stay clear of
    resampler roll-off around 4 kHz. Returns None if the clip is shorter than one frame, is
    silent, or ``sr`` cannot represent ``high``.
    """
    x = np.asarray(mono, dtype=np.float64).reshape(-1)
    if x.size < frame or sr < 2 * high[1] or not np.any(x):
        return None
    hop = frame // 2
    n = 1 + (x.size - frame) // hop
    idx = np.arange(frame)[None, :] + hop * np.arange(n)[:, None]
    spec = np.abs(np.fft.rfft(x[idx] * np.hanning(frame), axis=1)) ** 2
    power = spec.mean(axis=0)
    f = np.fft.rfftfreq(frame, 1 / sr)
    lo = power[(f >= low[0]) & (f <= low[1])].mean()
    hi = power[(f >= high[0]) & (f <= high[1])].mean()
    if lo <= 0:
        return None
    return float(10 * np.log10(max(hi, EPS * lo) / lo))
