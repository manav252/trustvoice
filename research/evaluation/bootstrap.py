"""Cluster (speaker-level) bootstrap confidence intervals.

Trials from the same speaker are correlated, so resampling single trials understates the
uncertainty. ``cluster_bootstrap`` resamples whole clusters (speakers) with replacement and
recomputes every statistic on the pooled trials of the drawn clusters. Anything fitted
elsewhere (calibration, thresholds) stays fixed, so the interval covers the sampling of the
reported speakers only, not refitting.

Percentile intervals; ``n_boot`` = 1000 gives the 2.5/97.5 % points to about +-0.5 % coverage.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np


def cluster_bootstrap(
    clusters: np.ndarray,
    stat: Callable[[np.ndarray], dict[str, float]],
    n_boot: int = 1000,
    seed: int = 1234,
    alpha: float = 0.05,
) -> dict[str, dict[str, float | list[float]]]:
    """``stat(idx)`` -> {name: value} on trials ``idx``; returns value, CI and bootstrap SD."""
    clusters = np.asarray(clusters)
    uniq, inv = np.unique(clusters, return_inverse=True)
    members = [np.flatnonzero(inv == k) for k in range(uniq.size)]
    point = stat(np.arange(clusters.size))
    rng = np.random.default_rng(seed)
    draws: dict[str, list[float]] = {k: [] for k in point}
    for _ in range(n_boot):
        pick = rng.integers(0, uniq.size, uniq.size)
        idx = np.concatenate([members[k] for k in pick])
        for k, v in stat(idx).items():
            draws[k].append(v)
    out = {}
    for k, v in point.items():
        d = np.asarray(draws[k], dtype=np.float64)
        lo, hi = np.nanquantile(d, [alpha / 2, 1 - alpha / 2])
        out[k] = {
            "value": round(float(v), 4),
            "ci95": [round(float(lo), 4), round(float(hi), 4)],
            "sd": round(float(np.nanstd(d)), 4),
        }
    return out
