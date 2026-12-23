"""Audio measurements, in three groups that must not be mixed:

- ``measured``: plain facts about one signal (duration, RMS, peak);
- ``estimated``: heuristics without a clean reference. They describe the signal, they do not
  score quality. In particular the level contrast between loud and quiet frames rises whenever
  pauses are muted, even if the speech was damaged, so no "SNR improvement" is ever derived
  from it;
- ``reference_based``: SI-SDR, SNR, PESQ and STOI against a clean recording. Only filled in when
  the caller supplies one.
"""

from __future__ import annotations

import logging

import numpy as np
from scipy.signal import correlate, correlation_lags

from research.preprocessing.quality import analyze_quality, frame_rms_dbfs
from research.preprocessing.transforms import resample

log = logging.getLogger("trustvoice.enhancement")


def measured(x: np.ndarray, sr: int) -> dict:
    q = analyze_quality(x[None], sr)
    return {
        "duration_s": round(q.duration_s, 4),
        "sample_rate": sr,
        "rms": float(np.sqrt(np.mean(np.asarray(x, np.float64) ** 2))),
        "rms_dbfs": round(q.rms_dbfs, 2),
        "peak_dbfs": round(q.peak_dbfs, 2),
        "clipped_ratio": q.clipped_ratio,
    }


def level_contrast_db(x: np.ndarray, sr: int) -> float | None:
    """Loud (95th percentile) minus quiet (10th percentile) frames, the repository's heuristic."""
    v = analyze_quality(x[None], sr).snr_estimate_db
    return None if v is None else round(v, 2)


def estimated(original: np.ndarray, enhanced: np.ndarray, sr: int) -> dict:
    """Level changes in the frames that were quiet (mostly noise) and loud (mostly speech) in the
    ORIGINAL. The same frames are compared, so muting pauses cannot move the frame choice."""
    frame, hop = round(0.025 * sr), round(0.010 * sr)
    o, e = (frame_rms_dbfs(np.asarray(x, np.float64), frame, hop) for x in (original, enhanced))
    out = {
        "note": "heuristics without a clean reference; not an SNR and not a quality score",
        "level_contrast_original_db": level_contrast_db(original, sr),
        "level_contrast_enhanced_db": level_contrast_db(enhanced, sr),
        "quiet_frames_level_change_db": None,
        "loud_frames_level_change_db": None,
    }
    if o.size >= 20:
        floor = -120.0  # digital silence, so a muted pause gives a large but finite change
        o, e = np.maximum(o, floor), np.maximum(e, floor)
        quiet, loud = o <= np.percentile(o, 10), o >= np.percentile(o, 90)
        out["quiet_frames_level_change_db"] = round(float(np.mean(e[quiet] - o[quiet])), 2)
        out["loud_frames_level_change_db"] = round(float(np.mean(e[loud] - o[loud])), 2)
    return out


def lag_samples(a: np.ndarray, b: np.ndarray, sr: int, max_s: float = 0.25) -> int:
    """Delay of ``b`` against ``a`` (positive: b is later), from the first 60 s."""
    n = min(len(a), len(b), 60 * sr)
    c = correlate(b[:n], a[:n], method="fft")
    lags = correlation_lags(n, n)
    near = np.abs(lags) <= max_s * sr
    return int(lags[near][np.argmax(np.abs(c[near]))])


def si_sdr(reference: np.ndarray, x: np.ndarray) -> float:
    """Scale-invariant signal-to-distortion ratio in dB (Le Roux et al., 2019), zero-mean."""
    r, x = (np.asarray(v, np.float64) - np.mean(v, dtype=np.float64) for v in (reference, x))
    energy = float(r @ r)
    if energy == 0:
        raise ValueError("the reference is silent")
    target = (float(x @ r) / energy) * r
    noise = x - target
    return float(
        10 * np.log10(max(float(target @ target), 1e-20) / max(float(noise @ noise), 1e-20))
    )


def snr(reference: np.ndarray, x: np.ndarray) -> float:
    r, d = np.asarray(reference, np.float64), np.asarray(x, np.float64) - reference
    return float(10 * np.log10(max(float(r @ r), 1e-20) / max(float(d @ d), 1e-20)))


def against_reference(reference: np.ndarray, x: np.ndarray, sr: int, eval_sr: int = 16000) -> dict:
    """SNR, SI-SDR, PESQ, STOI and ESTOI of ``x`` against the clean ``reference`` (same rate).

    The two must be sample-aligned recordings of the same speech; otherwise these numbers mean
    nothing, so a different length or a delay above 5 ms is an error. A measure that cannot be
    computed is None with the reason in ``unavailable``.
    """
    if len(reference) != len(x):
        raise ValueError(f"the clean reference has {len(reference)} samples, the audio {len(x)}")
    lag = lag_samples(reference, x, sr)
    if abs(lag) > 0.005 * sr:
        raise ValueError(f"not aligned with the clean reference (offset {1000 * lag / sr:.1f} ms)")
    r, y = (resample(np.asarray(v, np.float32)[None], sr, eval_sr)[0] for v in (reference, x))
    out: dict = {
        "eval_sample_rate": eval_sr,
        "snr_db": round(snr(r, y), 2),
        "si_sdr_db": round(si_sdr(r, y), 2),
        "pesq": None,
        "pesq_mode": None,
        "stoi": None,
        "estoi": None,
        "unavailable": {},
    }
    mode = {16000: "wb", 8000: "nb"}.get(eval_sr)
    if sr < eval_sr:  # 8 kHz audio scored as wideband would be marked down for its missing band
        mode = None
    try:
        if mode is None:
            raise ValueError(f"PESQ needs 8 or 16 kHz audio (recording {sr}, evaluation {eval_sr})")
        from pesq import pesq

        out["pesq"], out["pesq_mode"] = round(float(pesq(eval_sr, r, y, mode)), 3), mode
    except Exception as exc:  # pesq raises its own C-level errors, e.g. no speech found
        out["unavailable"]["pesq"] = f"{type(exc).__name__}: {exc}"
    try:
        from pystoi import stoi

        out["stoi"] = round(float(stoi(r, y, eval_sr)), 4)
        out["estoi"] = round(float(stoi(r, y, eval_sr, extended=True)), 4)
    except Exception as exc:
        out["stoi"] = out["estoi"] = None
        out["unavailable"]["stoi"] = f"{type(exc).__name__}: {exc}"
    return out
