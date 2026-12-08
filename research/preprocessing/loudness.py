"""Speech level measurement and conditional level correction before scoring.

The detectors work on raw waveforms and are not level-invariant: in the scenario bench a
-30 dB gain broke both (``docs/EXPERIMENT_LOG.md``). Their calibrations were fitted on ASVspoof 5
audio at its own levels, so every clip is NOT normalised: only a clip whose speech level lies
outside the range seen in calibration data is moved to the nearest edge of that range. Clips
inside the range are returned unchanged, so their scores (and the frozen calibrations) are
unaffected.

Level = "active level": RMS over the 20 ms frames within ``GATE_DB`` of the loudest frames
(their 95th percentile), so pauses and silence do not pull it down. It is a simple gate, not
ITU-T P.56 or EBU R128.

Correction cannot undo clipping: a clipped clip is turned down, but its distortion stays.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

SR = 16000
FRAME = 320  # 20 ms at 16 kHz
GATE_DB = 30.0
SILENCE_DB = -70.0  # active level below this: treated as silence, never amplified
PEAK_CEILING = 0.99  # an upward gain is capped so the peak stays below this


def active_level_db(x: np.ndarray, frame: int = FRAME) -> float | None:
    """Active speech level in dBFS, or None for a clip shorter than one frame or all zeros."""
    x = np.asarray(x, dtype=np.float64).reshape(-1)
    n = x.size // frame
    if n == 0:
        return None
    ms = np.mean(x[: n * frame].reshape(n, frame) ** 2, axis=1)
    db = 10 * np.log10(np.maximum(ms, 1e-20))
    if not np.any(ms > 0):
        return None
    keep = db >= np.percentile(db, 95) - GATE_DB
    return float(10 * np.log10(np.mean(ms[keep])))


@dataclass(frozen=True)
class LevelRange:
    """Accepted active-level range in dBFS (from calibration data) and where it came from."""

    low_db: float
    high_db: float
    source: str = ""


@dataclass(frozen=True)
class LevelCorrection:
    level_db: float | None
    gain_db: float  # 0.0 when the clip was left unchanged
    reason: str  # "in_range" | "raised" | "lowered" | "silence" | "peak_limited"


def correct_level(x: np.ndarray, rng: LevelRange) -> tuple[np.ndarray, LevelCorrection]:
    """Move ``x`` to the nearest edge of ``rng`` if its active level is outside it.

    Upward gain is capped so the peak stays below ``PEAK_CEILING`` (reason "peak_limited" when
    the cap bites); silence (no level, or level below ``SILENCE_DB``) is never amplified.
    """
    x = np.asarray(x, dtype=np.float64)
    lvl = active_level_db(x)
    if lvl is None or lvl < SILENCE_DB:
        return x, LevelCorrection(lvl, 0.0, "silence")
    if rng.low_db <= lvl <= rng.high_db:
        return x, LevelCorrection(lvl, 0.0, "in_range")
    if lvl > rng.high_db:
        g = rng.high_db - lvl
        return x * 10 ** (g / 20), LevelCorrection(lvl, round(g, 3), "lowered")
    g = rng.low_db - lvl
    peak = float(np.max(np.abs(x)))
    reason = "raised"
    if peak > 0:
        g_max = 20 * np.log10(PEAK_CEILING / peak)
        if g > g_max:
            g, reason = max(g_max, 0.0), "peak_limited"
    return x * 10 ** (g / 20), LevelCorrection(lvl, round(g, 3), reason)
