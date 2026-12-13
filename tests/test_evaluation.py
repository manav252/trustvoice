"""Tests for calibration and the official ASVspoof 5 metric wrapper."""

from __future__ import annotations

import numpy as np
import pytest

from research.evaluation import asvspoof5_metrics as a5
from research.evaluation.calibration import LogisticCalibrator, LogisticFusion, cllr, min_cllr
from research.evaluation.metrics import compute_eer


def _gauss(n=4000, seed=0):
    # bona ~ N(+1, 1), spoof ~ N(-1, 1): true LLR = 2 * score
    rng = np.random.default_rng(seed)
    return rng.normal(1, 1, n), rng.normal(-1, 1, n)


def test_logistic_calibrator_recovers_true_llr():
    b, s = _gauss()
    cal = LogisticCalibrator().fit(b, s)
    assert cal.a == pytest.approx(2.0, rel=0.08)
    assert cal.b == pytest.approx(0.0, abs=0.08)


def test_calibration_is_invariant_to_class_ratio():
    b, s = _gauss()
    full = LogisticCalibrator().fit(b, s)
    skew = LogisticCalibrator().fit(b[:400], s)  # 10x more spoof
    assert skew.a == pytest.approx(full.a, rel=0.15)
    assert skew.b == pytest.approx(full.b, abs=0.15)


def test_calibration_fixes_a_shifted_scale():
    b, s = _gauss()
    raw_b, raw_s = 5 * b - 7, 5 * s - 7  # badly scaled scores, same ranking
    cal = LogisticCalibrator().fit(raw_b, raw_s)
    assert cllr(cal.transform(raw_b), cal.transform(raw_s)) < cllr(raw_b, raw_s)
    # calibration cannot beat the optimal monotonic map
    assert min_cllr(raw_b, raw_s) <= cllr(cal.transform(raw_b), cal.transform(raw_s)) + 1e-9


def test_fusion_k1_matches_calibrator():
    b, s = _gauss()
    f = LogisticFusion().fit(b[:, None], s[:, None])
    c = LogisticCalibrator().fit(b, s)
    assert f.w[0] == pytest.approx(c.a, rel=1e-3) and f.b == pytest.approx(c.b, abs=1e-3)


def test_fusion_of_two_independent_views_recovers_sum_of_llrs():
    # two independent views, each bona ~ N(+1,1) / spoof ~ N(-1,1): true LLR = 2*x1 + 2*x2
    b1, s1 = _gauss(seed=2)
    b2, s2 = _gauss(seed=3)
    f = LogisticFusion().fit(np.c_[b1, b2], np.c_[s1, s2])
    assert f.w == pytest.approx([2.0, 2.0], rel=0.1)
    single = LogisticCalibrator().fit(b1, s1)
    fused = cllr(f.transform(np.c_[b1, b2]), f.transform(np.c_[s1, s2]))
    assert fused < cllr(single.transform(b1), single.transform(s1))
    assert f.to_dict()["prior"] == 0.5


def test_min_cllr_extremes():
    assert min_cllr(np.array([2.0, 3.0]), np.array([0.0, 1.0])) == pytest.approx(0.0, abs=1e-6)
    rng = np.random.default_rng(1)
    x = rng.normal(size=4000)
    assert min_cllr(x[:2000], x[2000:]) == pytest.approx(1.0, abs=0.02)  # no information
    tie = np.zeros(10)
    assert min_cllr(tie, tie) == pytest.approx(1.0, abs=1e-6)  # ties carry no information


def test_cllr_of_zero_llr_is_one_bit():
    assert cllr(np.zeros(5), np.zeros(5)) == pytest.approx(1.0)


@pytest.mark.skipif(not a5.PACKAGE_DIR.exists(), reason="run scripts/fetch_aasist.sh")
def test_official_track1_matches_our_eer_and_ranges():
    b, s = _gauss(2000, seed=3)
    r = a5.track1(b, s)
    assert r["eer"] == pytest.approx(compute_eer(b, s)[0], abs=1e-12)
    assert 0 <= r["min_dcf"] <= 1 and r["act_dcf"] >= r["min_dcf"] - 1e-12


@pytest.mark.skipif(not a5.PACKAGE_DIR.exists(), reason="run scripts/fetch_aasist.sh")
def test_official_a_dcf_perfect_and_bounded():
    t = np.array([3.0, 4.0, 5.0])
    n = np.array([-1.0, 0.0])
    s = np.array([0.5, 1.0])
    assert a5.min_a_dcf(t, n, s)["min_a_dcf"] == pytest.approx(0.0, abs=1e-12)
    rng = np.random.default_rng(0)
    r = a5.min_a_dcf(rng.normal(size=300), rng.normal(size=300), rng.normal(size=300))
    assert 0 < r["min_a_dcf"] <= 1.0 + 1e-9


def test_cluster_bootstrap_mean_interval():
    from research.evaluation.bootstrap import cluster_bootstrap

    rng = np.random.default_rng(0)
    # 200 clusters of 10 trials sharing a cluster effect: trial-level resampling would be too narrow
    effect = np.repeat(rng.normal(0, 1, 200), 10)
    x = effect + rng.normal(0, 0.1, 2000)
    clusters = np.repeat(np.arange(200), 10)
    r = cluster_bootstrap(clusters, lambda i: {"mean": x[i].mean()}, n_boot=500)["mean"]
    se = 1 / np.sqrt(200)  # cluster means have SD ~1
    assert r["ci95"][0] < x.mean() < r["ci95"][1]
    assert r["sd"] == pytest.approx(se, rel=0.25)
    width_trial = 2 * 1.96 * x.std() / np.sqrt(2000)
    assert r["ci95"][1] - r["ci95"][0] > 2 * width_trial


@pytest.mark.parametrize("prior", [0.0, 1.0, -0.1, 1.5])
@pytest.mark.parametrize("cls", [LogisticCalibrator, LogisticFusion])
def test_calibrators_reject_degenerate_prior(cls, prior):
    with pytest.raises(ValueError, match="prior"):
        cls(prior=prior)
