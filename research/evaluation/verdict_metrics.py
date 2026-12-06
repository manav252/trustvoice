"""Held-out test metrics for the three-way verdict (docs/experiment_protocol.md §8).

One function, ``verdict_report``, so every test set is reported the same way:

- **false acceptance**: spoof called "likely genuine";
- **false alarm**: bona fide called "likely synthetic";
- **not accepted**: bona fide not called "likely genuine" (false alarm + inconclusive): the
  false rejection rate when the verdict is used for authentication;
- **detected**: spoof called "likely synthetic";
- **inconclusive** share per class, and **coverage** (decisive share) overall;
- **calibration** of the LLRs, when given: Cllr and min Cllr (bits), official actDCF and
  minDCF, and a class-balanced expected calibration error (ECE) of the posterior at prior 0.5.
  Each class is weighted 0.5 so the ECE matches the prior the LLRs are interpreted at and does
  not depend on the test set's bona fide/spoof mix;
- 95 % cluster-bootstrap intervals (speakers, or whatever unit trials are correlated within).

Nothing is fitted here: thresholds and calibration come from the frozen system.
"""

from __future__ import annotations

import numpy as np

from research.evaluation import asvspoof5_metrics as a5
from research.evaluation.bootstrap import cluster_bootstrap
from research.evaluation.calibration import cllr, min_cllr

_ALIASES = {"genuine": "likely genuine", "synthetic": "likely synthetic"}
VERDICTS = ("likely genuine", "inconclusive", "likely synthetic")


def _norm(verdicts) -> np.ndarray:
    v = np.array([_ALIASES.get(str(x), str(x)) for x in verdicts], dtype=object)
    bad = set(v) - set(VERDICTS)
    if bad:
        raise ValueError(f"unknown verdicts {sorted(bad)}")
    return v


def balanced_ece(llr: np.ndarray, is_bona: np.ndarray, n_bins: int = 10) -> float:
    """ECE of p = sigmoid(llr) with each class carrying total weight 0.5, equal-width bins."""
    p = 1.0 / (1.0 + np.exp(-np.asarray(llr, dtype=np.float64)))
    y = np.asarray(is_bona, dtype=bool)
    w = np.where(y, 0.5 / max(y.sum(), 1), 0.5 / max((~y).sum(), 1))
    bins = np.minimum((p * n_bins).astype(int), n_bins - 1)
    ece = 0.0
    for b in range(n_bins):
        m = bins == b
        if m.any():
            wb = w[m].sum()
            ece += wb * abs(np.average(y[m], weights=w[m]) - np.average(p[m], weights=w[m]))
    return float(ece)


def _rates(v: np.ndarray, is_bona: np.ndarray) -> dict[str, float]:
    b, s = v[is_bona], v[~is_bona]

    def pct(x):
        return 100 * float(np.mean(x)) if x.size else float("nan")

    return {
        "false_acceptance_pct": pct(s == "likely genuine"),
        "detected_pct": pct(s == "likely synthetic"),
        "spoof_inconclusive_pct": pct(s == "inconclusive"),
        "false_alarm_pct": pct(b == "likely synthetic"),
        "not_accepted_pct": pct(b != "likely genuine"),
        "bonafide_inconclusive_pct": pct(b == "inconclusive"),
        "coverage_pct": pct(v != "inconclusive"),
    }


def verdict_report(
    keys,
    verdicts,
    clusters,
    llr=None,
    n_boot: int = 1000,
    seed: int = 1234,
) -> dict:
    """``keys``: 'bonafide'/'spoof' per trial; ``verdicts``: the three-way verdict (or the
    vote names genuine/inconclusive/synthetic); ``clusters``: correlation unit per trial
    (speaker); ``llr``: calibrated LLRs (optional, for calibration metrics)."""
    keys = np.asarray(keys)
    if set(keys) - {"bonafide", "spoof"}:
        raise ValueError("keys must be 'bonafide' or 'spoof'")
    v = _norm(verdicts)
    is_bona = keys == "bonafide"
    clusters = np.asarray(clusters)
    if not (len(v) == len(keys) == len(clusters)):
        raise ValueError("keys, verdicts and clusters differ in length")
    has_llr = llr is not None and is_bona.any() and (~is_bona).any()
    llr = np.asarray(llr, dtype=np.float64) if llr is not None else None

    def stat(idx):
        out = _rates(v[idx], is_bona[idx])
        if has_llr:
            ib = is_bona[idx]
            if ib.any() and (~ib).any():
                out["cllr_bits"] = float(cllr(llr[idx][ib], llr[idx][~ib]))
        return out

    report = {
        "n": {"bonafide": int(is_bona.sum()), "spoof": int((~is_bona).sum()),
              "clusters": int(np.unique(clusters).size)},
        "verdict_pct": {
            k: {c: round(100 * float(np.mean(v[m] == c)), 2) for c in VERDICTS}
            for k, m in (("bonafide", is_bona), ("spoof", ~is_bona)) if m.any()
        },
        "rates": {k: round(x, 2) for k, x in _rates(v, is_bona).items()},
    }  # fmt: skip
    if has_llr:
        t1 = a5.track1(llr[is_bona], llr[~is_bona])
        report["calibration"] = {
            "cllr_bits": round(float(cllr(llr[is_bona], llr[~is_bona])), 4),
            "min_cllr_bits": round(float(min_cllr(llr[is_bona], llr[~is_bona])), 4),
            "act_dcf": round(t1["act_dcf"], 4),
            "min_dcf": round(t1["min_dcf"], 4),
            "eer_percent": round(100 * t1["eer"], 3),
            "balanced_ece": round(balanced_ece(llr, is_bona), 4),
        }
    if n_boot:
        report["bootstrap"] = cluster_bootstrap(clusters, stat, n_boot=n_boot, seed=seed)
    return report
