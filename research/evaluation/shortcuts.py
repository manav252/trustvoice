"""Trivial-feature ("shortcut") analysis, following Müller, Kawa et al., "Right for the Wrong
Reasons: Trivial Shortcuts in Audio Deepfake Datasets" (arXiv 2612.07089, AAAI 2027).

- ``integrated_loudness``: ITU-R BS.1770 integrated loudness (LUFS) of a mono signal:
  K-weighting (high shelf +4 dB at 1.5 kHz, high pass at 38 Hz, biquads designed for the
  signal's own rate), 400 ms blocks with 75 % overlap, absolute gate -70 LUFS, relative gate
  -10 LU. Our implementation; cross-checked against pyloudnorm in ``tests/test_shortcuts.py``
  when that package is installed.
- ``band_rule_eer``: the paper's Eq. 1 classifier. One class inside a band ``a <= x < b``, the
  other outside (a single threshold is the case ``a = -inf``); every band and both class
  assignments are operating points, and the EER is read off the convex hull of those ROC points.
  Band edges are searched on quantiles of the pooled values (``n_edges``), not on every value.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.signal import lfilter


def _k_weighting(sr: int) -> list[tuple[np.ndarray, np.ndarray]]:
    out = []
    # high shelf: G = 4 dB, Q = 1/sqrt(2), fc = 1500 Hz
    a_ = 10 ** (4.0 / 40)
    w0 = 2 * np.pi * 1500.0 / sr
    alpha = np.sin(w0) / (2 * (1 / np.sqrt(2)))
    c, s = np.cos(w0), 2 * np.sqrt(a_) * alpha
    b = [a_ * ((a_ + 1) + (a_ - 1) * c + s), -2 * a_ * ((a_ - 1) + (a_ + 1) * c),
         a_ * ((a_ + 1) + (a_ - 1) * c - s)]  # fmt: skip
    a = [(a_ + 1) - (a_ - 1) * c + s, 2 * ((a_ - 1) - (a_ + 1) * c), (a_ + 1) - (a_ - 1) * c - s]
    out.append((np.array(b) / a[0], np.array(a) / a[0]))
    # high pass: Q = 0.5, fc = 38 Hz
    w0 = 2 * np.pi * 38.0 / sr
    alpha = np.sin(w0) / (2 * 0.5)
    c = np.cos(w0)
    b = [(1 + c) / 2, -(1 + c), (1 + c) / 2]
    a = [1 + alpha, -2 * c, 1 - alpha]
    out.append((np.array(b) / a[0], np.array(a) / a[0]))
    return out


def integrated_loudness(x: np.ndarray, sr: int) -> float | None:
    """BS.1770 integrated loudness in LUFS; None if shorter than one 400 ms block or silent."""
    y = np.asarray(x, dtype=np.float64).reshape(-1)
    for b, a in _k_weighting(sr):
        y = lfilter(b, a, y)
    block, step = int(round(0.4 * sr)), int(round(0.1 * sr))
    if y.size < block:
        return None
    starts = np.arange(0, y.size - block + 1, step)
    csum = np.concatenate([[0.0], np.cumsum(y**2)])
    z = (csum[starts + block] - csum[starts]) / block
    lk = -0.691 + 10 * np.log10(np.maximum(z, 1e-20))
    z = z[lk > -70.0]
    if z.size == 0:
        return None
    rel = -0.691 + 10 * np.log10(np.mean(z)) - 10.0
    z = z[-0.691 + 10 * np.log10(z) > rel]
    return float(-0.691 + 10 * np.log10(np.mean(z)))


@dataclass(frozen=True)
class BandRule:
    low: float  # -inf for a single threshold
    high: float
    inside: str  # "spoof" or "bonafide": the class predicted for low <= x < high


def _hull_eer(pfa: np.ndarray, pmiss: np.ndarray) -> float:
    """EER on the lower convex hull of ROC points (pfa, pmiss), including (0, 1) and (1, 0)."""
    pts = sorted(set(zip(np.r_[pfa, 0.0, 1.0], np.r_[pmiss, 1.0, 0.0], strict=True)))
    hull: list[tuple[float, float]] = []
    for p in pts:  # monotone chain, lower hull
        while len(hull) >= 2:
            (x1, y1), (x2, y2) = hull[-2], hull[-1]
            if (x2 - x1) * (p[1] - y1) - (y2 - y1) * (p[0] - x1) <= 0:
                hull.pop()
            else:
                break
        hull.append(p)
    for (x1, y1), (x2, y2) in zip(hull, hull[1:], strict=False):
        d1, d2 = y1 - x1, y2 - x2  # sign change of (pmiss - pfa) along the hull
        if d1 >= 0 >= d2:
            t = d1 / (d1 - d2) if d1 != d2 else 0.0
            return float(x1 + t * (x2 - x1))
    return 0.5


def band_rule_eer(x: np.ndarray, bona: np.ndarray, n_edges: int = 200) -> tuple[float, BandRule]:
    """Eq. 1 band classifier -> (EER on the ROC convex hull, the band closest to it)."""
    x = np.asarray(x, dtype=np.float64)
    bona = np.asarray(bona, dtype=bool)
    ok = np.isfinite(x)
    x, bona = x[ok], bona[ok]
    edges = np.unique(np.quantile(x, np.linspace(0, 1, n_edges + 1)))
    edges = np.r_[-np.inf, edges, np.inf]
    # count of each class below each edge (x < edge)
    xb, xs = np.sort(x[bona]), np.sort(x[~bona])
    nb = np.searchsorted(xb, edges, side="left")
    ns = np.searchsorted(xs, edges, side="left")
    i, j = np.triu_indices(edges.size, k=1)
    in_b = (nb[j] - nb[i]) / xb.size  # share of bona fide inside [e_i, e_j)
    in_s = (ns[j] - ns[i]) / xs.size
    # inside = spoof: miss = bona fide called spoof?  Convention: positive class = bona fide.
    #   pfa = spoof accepted as bona fide = spoof outside; pmiss = bona fide inside.
    pfa = np.r_[1 - in_s, in_s]
    pmiss = np.r_[in_b, 1 - in_b]
    eer = _hull_eer(pfa, pmiss)
    k = int(np.argmin(np.maximum(pfa, pmiss)))
    m = i.size
    ii, jj = (i[k], j[k]) if k < m else (i[k - m], j[k - m])
    rule = BandRule(float(edges[ii]), float(edges[jj]), "spoof" if k < m else "bonafide")
    return eer, rule
