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


CODEC_SCENARIOS = ["gsm_fr", "opus_nb12", "opus_wb24", "msbc", "aac64", "mp3_64"]


@pytest.mark.parametrize("name", CODEC_SCENARIOS)
def test_codec_output_is_time_aligned_with_input(name):
    # Band-limited noise bursts: a codec that adds unremoved priming would shift them.
    rng = np.random.default_rng(3)
    x = np.zeros(sc.SR * 2)
    for start in (2000, 9000, 17000, 25000):
        x[start : start + 1600] = 0.3 * rng.standard_normal(1600)
    x = np.convolve(x, np.ones(4) / 4, mode="same")
    y = sc.apply(name, x, 0, {})
    c = np.correlate(y, x, mode="full")
    assert abs(int(np.argmax(c)) - (x.size - 1)) <= 8


def test_pink_noise_has_no_dc_or_sub_50hz_power():
    n = sc.SR * 4
    nz = sc.pink_noise(n, np.random.default_rng(0))
    spec = np.abs(np.fft.rfft(nz)) ** 2
    f = np.fft.rfftfreq(n, 1 / sc.SR)
    assert spec[f < 50].sum() < 1e-9 * spec.sum()
    assert abs(nz.mean()) < 1e-9
