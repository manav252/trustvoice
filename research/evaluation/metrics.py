"""Evaluation metrics (Day 4 subset: EER and latency summaries; the full module is Day 6).

Convention: higher score = more likely bona fide. Bona fide is the positive (target) class.
"""

from __future__ import annotations

import numpy as np


def compute_eer(bonafide_scores: np.ndarray, spoof_scores: np.ndarray) -> tuple[float, float]:
    """Equal error rate (fraction) and threshold.

    Sweeps every score as a threshold (accept if score >= t). FRR = bona fide rejected,
    FAR = spoof accepted. Returns the mean of FRR and FAR at the threshold where |FRR - FAR| is
    smallest, the same convention as the ASVspoof reference scripts.
    """
    bona = np.asarray(bonafide_scores, dtype=np.float64)
    spoof = np.asarray(spoof_scores, dtype=np.float64)
    if bona.size == 0 or spoof.size == 0:
        raise ValueError("need at least one bona fide and one spoof score")
    scores = np.concatenate([bona, spoof])
    labels = np.concatenate([np.ones(bona.size), np.zeros(spoof.size)])
    order = np.argsort(scores, kind="mergesort")
    labels = labels[order]
    # threshold just above sorted score i: everything <= i rejected
    frr = np.concatenate([[0.0], np.cumsum(labels) / bona.size])
    far = np.concatenate([[1.0], 1 - np.cumsum(1 - labels) / spoof.size])
    thresholds = np.concatenate([[scores[order][0] - 1e-3], scores[order]])
    i = int(np.argmin(np.abs(frr - far)))
    return float((frr[i] + far[i]) / 2), float(thresholds[i])


def latency_summary(seconds: list[float] | np.ndarray) -> dict[str, float]:
    a = np.asarray(seconds, dtype=np.float64) * 1000.0
    return {
        "n": int(a.size),
        "p50_ms": round(float(np.percentile(a, 50)), 2),
        "p95_ms": round(float(np.percentile(a, 95)), 2),
        "mean_ms": round(float(a.mean()), 2),
        "max_ms": round(float(a.max()), 2),
    }
