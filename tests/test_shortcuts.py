import numpy as np
import pytest

from research.evaluation.shortcuts import band_rule_eer, integrated_loudness


@pytest.mark.parametrize("sr", [16000, 48000])
def test_loudness_of_a_1khz_sine_matches_bs1770(sr):
    # BS.1770: a 997 Hz sine at 0 dBFS peak reads -3.01 LUFS; amplitude 0.1 -> -23.01 LUFS.
    t = np.arange(5 * sr) / sr
    x = 0.1 * np.sin(2 * np.pi * 997 * t)
    assert integrated_loudness(x, sr) == pytest.approx(-23.01, abs=0.15)


def test_loudness_gating_ignores_silence():
    sr = 16000
    t = np.arange(3 * sr) / sr
    tone = 0.1 * np.sin(2 * np.pi * 997 * t)
    # Silent blocks are gated out, so 3 s or 30 s of silence give the same value (blocks that
    # straddle the tone/silence edge are partly loud and do count, as in BS.1770).
    short_gap = integrated_loudness(np.r_[tone, np.zeros(3 * sr)], sr)
    long_gap = integrated_loudness(np.r_[tone, np.zeros(30 * sr)], sr)
    assert short_gap == pytest.approx(long_gap, abs=1e-9)
    assert integrated_loudness(np.zeros(sr), sr) is None
    assert integrated_loudness(np.ones(100), sr) is None


def test_loudness_matches_pyloudnorm_when_available():
    pyln = pytest.importorskip("pyloudnorm")
    sr = 16000
    x = np.random.default_rng(0).standard_normal(4 * sr) * 0.05
    ref = pyln.Meter(sr).integrated_loudness(x)
    assert integrated_loudness(x, sr) == pytest.approx(ref, abs=0.1)


def test_band_rule_separable_and_band_shaped():
    rng = np.random.default_rng(0)
    real = rng.uniform(0, 10, 2000)
    real = real[(real < 2) | (real > 3)]
    fake = rng.uniform(2, 3, 2000)  # fakes live in a band: one threshold cannot split them
    x = np.r_[real, fake]
    bona = np.r_[np.ones(real.size, bool), np.zeros(fake.size, bool)]
    eer, rule = band_rule_eer(x, bona)
    assert eer < 0.02
    assert rule.inside == "spoof" and 1.8 <= rule.low <= 2.2 and 2.8 <= rule.high <= 3.2


def test_band_rule_is_near_chance_for_an_uninformative_feature():
    rng = np.random.default_rng(1)
    x = rng.standard_normal(20000)
    bona = rng.random(20000) < 0.5
    eer, _ = band_rule_eer(x, bona)
    assert 0.45 < eer <= 0.5
