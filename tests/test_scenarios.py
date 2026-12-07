import numpy as np
import pytest

from research.preprocessing import scenarios as sc


def _speechlike(n: int = 3 * sc.SR) -> np.ndarray:
    t = np.arange(n) / sc.SR
    env = 0.5 * (1 + np.sin(2 * np.pi * 3 * t))
    return 0.3 * env * np.sin(2 * np.pi * 220 * t)


CTX = {"babble": [_speechlike(2 * sc.SR) * (k + 1) for k in range(5)]}


@pytest.mark.parametrize("name", sorted(sc.SCENARIOS))
def test_scenario_is_deterministic_and_keeps_length(name):
    x = _speechlike()
    y = sc.apply(name, x, seed=7, ctx=CTX)
    assert np.array_equal(y, sc.apply(name, x, seed=7, ctx=CTX))
    assert np.isfinite(y).all()
    expected = {"short_2s": 2 * sc.SR, "short_1s": sc.SR}.get(name, x.size)
    assert y.size == expected


def test_mix_at_snr_hits_the_requested_ratio():
    rng = np.random.default_rng(0)
    x = _speechlike()
    n = rng.standard_normal(x.size)
    y = sc.mix_at_snr(x, n, 10.0)
    snr = 20 * np.log10(sc.rms(x) / sc.rms(y - x))
    assert abs(snr - 10.0) < 1e-6


def test_reverb_keeps_level_and_packet_loss_zeros_frames():
    rng = np.random.default_rng(0)
    x = _speechlike()
    assert abs(sc.rms(sc.reverb(x, 0.5, rng)) - sc.rms(x)) < 1e-9
    y = sc.packet_loss(np.ones(sc.SR), 1.0, rng)
    assert not y.any()
