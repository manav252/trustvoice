"""Diarization error rate (DER) on a 10 ms grid.

DER = (missed speech + false speech + wrong speaker) / reference speech, all in speaker-seconds,
so overlapping reference speech counts once per speaker. Speakers are matched one to one so that
the shared time is largest (Hungarian method). ``collar`` drops that many seconds on both sides
of every reference boundary; 0 is the strict setting, 0.25 the older NIST habit.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment

Segments = list[tuple[float, float, str]]


def _grid(segs: Segments, frames: int, step: float) -> np.ndarray:
    names = sorted({s[2] for s in segs})
    g = np.zeros((frames, len(names)), bool)
    for a, b, k in segs:
        g[round(a / step) : round(b / step), names.index(k)] = True
    return g


def der(
    reference: Segments,
    hypothesis: Segments,
    duration_s: float,
    collar: float = 0.0,
    step: float = 0.01,
) -> dict:
    """Seconds of each error type, reference speech, and the rate in percent."""
    frames = round(duration_s / step)
    r, h = _grid(reference, frames, step), _grid(hypothesis, frames, step)
    keep = np.ones(frames, bool)
    if collar:
        for a, b, _ in reference:
            for t in (a, b):
                keep[max(0, round((t - collar) / step)) : round((t + collar) / step)] = False
    r, h = r[keep], h[keep]
    nr, nh = r.sum(1), h.sum(1)
    total = float(nr.sum())
    if total == 0:
        raise ValueError("the reference holds no speech to score")
    both = r.T.astype(np.float64) @ h.astype(np.float64)
    correct = float(both[linear_sum_assignment(-both)].sum()) if both.size else 0.0
    miss = float(np.maximum(nr - nh, 0).sum())
    false = float(np.maximum(nh - nr, 0).sum())
    wrong = float(np.minimum(nr, nh).sum()) - correct
    return {
        "der_pct": 100 * (miss + false + wrong) / total,
        "miss_s": miss * step,
        "false_alarm_s": false * step,
        "confusion_s": wrong * step,
        "reference_s": total * step,
        "speakers_reference": r.shape[1],
        "speakers_found": h.shape[1],
    }


def pooled(results: list[dict]) -> dict:
    """Totals over recordings (long recordings weigh more, as is usual)."""
    ref = sum(r["reference_s"] for r in results)
    parts = {k: sum(r[k] for r in results) for k in ("miss_s", "false_alarm_s", "confusion_s")}
    return {
        "recordings": len(results),
        "reference_s": round(ref, 1),
        "der_pct": round(100 * sum(parts.values()) / ref, 2),
        **{k[:-2] + "_pct": round(100 * v / ref, 2) for k, v in parts.items()},
        "speaker_count_exact": sum(r["speakers_found"] == r["speakers_reference"] for r in results),
        "speaker_count_mean_error": round(
            float(np.mean([r["speakers_found"] - r["speakers_reference"] for r in results])), 2
        ),
    }
