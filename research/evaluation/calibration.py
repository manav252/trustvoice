"""Score calibration: map raw detector scores to log-likelihood ratios (LLRs).

Why: a raw score (an AASIST logit, a RawNet2 log-probability, a cosine) has no fixed meaning
across models or audio conditions, and a threshold set on one condition fails on another
(Day 4: 8 kHz mu-law shifted AASIST scores by -0.84). A calibrated LLR has a meaning:
``llr > 0`` means the evidence favours bona fide, and the Bayes threshold for a prior and
costs is ``-log(beta)``, exactly what ASVspoof 5's actDCF assumes.

``LogisticCalibrator``: affine map ``llr = a * score + b`` fitted by prior-weighted logistic
regression (each class contributes with weight equal to the training prior, the standard
approach in speaker recognition), so the result does not depend on the class ratio of the
calibration set. Fit on held-out data only, never on the data you report.

``min_cllr``: the Cllr after the best monotonic calibration (pool-adjacent-violators), i.e.
the calibration-free part of Cllr. ``cllr - min_cllr`` is the calibration loss.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize


def cllr(bonafide_llr: np.ndarray, spoof_llr: np.ndarray) -> float:
    """Cllr in bits (same definition as the ASVspoof 5 package)."""
    b = np.asarray(bonafide_llr, dtype=np.float64)
    s = np.asarray(spoof_llr, dtype=np.float64)
    return float(0.5 * (np.mean(np.logaddexp(0, -b)) + np.mean(np.logaddexp(0, s))) / np.log(2))


def _check_prior(prior: float) -> None:
    # prior 0 or 1 makes the logit infinite and the optimiser fails with an opaque message
    if not 0.0 < prior < 1.0:
        raise ValueError(f"prior must be strictly between 0 and 1, got {prior}")


@dataclass
class LogisticCalibrator:
    prior: float = 0.5  # effective prior of bona fide during training
    a: float = 1.0
    b: float = 0.0
    fitted: bool = False

    def __post_init__(self) -> None:
        _check_prior(self.prior)

    def fit(self, bonafide: np.ndarray, spoof: np.ndarray) -> LogisticCalibrator:
        bona = np.asarray(bonafide, dtype=np.float64)
        spf = np.asarray(spoof, dtype=np.float64)
        if bona.size == 0 or spf.size == 0:
            raise ValueError("need scores of both classes")
        logit_prior = np.log(self.prior / (1 - self.prior))
        scale = max(np.std(np.concatenate([bona, spf])), 1e-9)  # conditioning only

        def loss(p: np.ndarray) -> float:
            a, b = p[0] / scale, p[1]
            lb = a * bona + b + logit_prior
            ls = a * spf + b + logit_prior
            return float(
                self.prior * np.mean(np.logaddexp(0, -lb))
                + (1 - self.prior) * np.mean(np.logaddexp(0, ls))
            )

        res = minimize(loss, x0=np.array([1.0, 0.0]), method="L-BFGS-B")
        if not res.success:
            raise RuntimeError(f"calibration did not converge: {res.message}")
        self.a, self.b, self.fitted = float(res.x[0] / scale), float(res.x[1]), True
        return self

    def transform(self, scores: np.ndarray) -> np.ndarray:
        if not self.fitted:
            raise RuntimeError("fit() first")
        return self.a * np.asarray(scores, dtype=np.float64) + self.b

    def to_dict(self) -> dict[str, float]:
        return {"a": self.a, "b": self.b, "prior": self.prior}


def _pav(y: np.ndarray) -> np.ndarray:
    """Pool-adjacent-violators: non-decreasing least-squares fit to ``y`` (0/1 labels)."""
    vals: list[float] = []
    wts: list[int] = []
    for v in y.astype(np.float64):
        vals.append(v)
        wts.append(1)
        while len(vals) > 1 and vals[-2] > vals[-1]:
            w = wts[-2] + wts[-1]
            vals[-2] = (vals[-2] * wts[-2] + vals[-1] * wts[-1]) / w
            wts[-2] = w
            vals.pop()
            wts.pop()
    return np.repeat(vals, wts)


def min_cllr(bonafide: np.ndarray, spoof: np.ndarray) -> float:
    """Cllr after optimal monotonic calibration (PAV), in bits."""
    bona = np.asarray(bonafide, dtype=np.float64)
    spf = np.asarray(spoof, dtype=np.float64)
    scores = np.concatenate([bona, spf])
    labels = np.concatenate([np.ones(bona.size), np.zeros(spf.size)])
    order = np.lexsort((-labels, scores))  # ties: bona fide first, so PAV pools them
    post = _pav(labels[order])
    eps = 1e-12
    post = np.clip(post, eps, 1 - eps)
    # posterior -> LLR by removing the empirical prior of this set
    llr = np.log(post / (1 - post)) - np.log(bona.size / spf.size)
    out = np.empty_like(llr)
    out[order] = llr
    return cllr(out[: bona.size], out[bona.size :])


@dataclass
class LogisticFusion:
    """Linear fusion of K scores into one LLR: ``llr = w . s + b`` (F1 in docs/fusion_spec.md).

    Same prior-weighted logistic objective as ``LogisticCalibrator`` (K = 1 gives the same
    model). Inputs are ``[N, K]`` arrays; each column is standardised for conditioning only.
    """

    prior: float = 0.5
    w: np.ndarray | None = None
    b: float = 0.0

    def __post_init__(self) -> None:
        _check_prior(self.prior)

    def fit(self, bonafide: np.ndarray, spoof: np.ndarray) -> LogisticFusion:
        bona = np.atleast_2d(np.asarray(bonafide, dtype=np.float64))
        spf = np.atleast_2d(np.asarray(spoof, dtype=np.float64))
        if bona.shape[1] != spf.shape[1] or bona.shape[0] == 0 or spf.shape[0] == 0:
            raise ValueError("need [N, K] scores of both classes with equal K")
        k = bona.shape[1]
        logit_prior = np.log(self.prior / (1 - self.prior))
        scale = np.maximum(np.concatenate([bona, spf]).std(0), 1e-9)

        def loss(p: np.ndarray) -> float:
            w, b = p[:k] / scale, p[k]
            lb = bona @ w + b + logit_prior
            ls = spf @ w + b + logit_prior
            return float(
                self.prior * np.mean(np.logaddexp(0, -lb))
                + (1 - self.prior) * np.mean(np.logaddexp(0, ls))
            )

        res = minimize(loss, x0=np.r_[np.ones(k), 0.0], method="L-BFGS-B")
        if not res.success:
            raise RuntimeError(f"fusion did not converge: {res.message}")
        self.w, self.b = res.x[:k] / scale, float(res.x[k])
        return self

    def transform(self, scores: np.ndarray) -> np.ndarray:
        if self.w is None:
            raise RuntimeError("fit() first")
        return np.atleast_2d(np.asarray(scores, dtype=np.float64)) @ self.w + self.b

    def to_dict(self) -> dict:
        return {"w": [float(x) for x in self.w], "b": self.b, "prior": self.prior}
