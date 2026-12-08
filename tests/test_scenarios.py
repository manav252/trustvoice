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


SR = sc.SR


def _tone(f, seconds=1.0, amp=0.1):
    t = np.arange(int(seconds * SR)) / SR
    return amp * np.sin(2 * np.pi * f * t)


def _power_at(y, f):
    spec = np.abs(np.fft.rfft(y))
    return spec[np.argmin(abs(np.fft.rfftfreq(y.size, 1 / SR) - f))]


def test_mic_response_cuts_low_and_high_frequencies():
    x = _tone(60) + _tone(1000) + _tone(7800)
    y = sc.mic_response(x, 200, 6500, 3000, 5)[4000:]
    ref = _power_at(x[4000:], 1000)
    assert _power_at(y, 60) < 0.1 * _power_at(y, 1000)
    assert _power_at(y, 7800) < 0.1 * _power_at(y, 1000)
    assert _power_at(y, 1000) > 0.3 * ref


def test_noise_suppression_lowers_noise_more_than_speech():
    rng = np.random.default_rng(0)
    x = 0.01 * rng.standard_normal(2 * SR)
    x[SR:] += _tone(500, 1.0, 0.2)  # first second noise only, then tone + noise
    y = sc.noise_suppress(x, -20)
    assert y.size == x.size and np.all(np.isfinite(y))
    assert sc.rms(y[2000 : SR - 2000]) < 0.3 * sc.rms(x[2000 : SR - 2000])
    assert sc.rms(y[SR + 2000 : -2000]) > 0.8 * sc.rms(x[SR + 2000 : -2000])


def test_agc_brings_quiet_speech_up_and_leaves_silence():
    x = np.concatenate([np.zeros(SR), _tone(300, 2.0, 0.003)])  # about -53 dBFS
    y = sc.agc(x)
    assert np.all(y[:SR] == 0)
    assert 20 * np.log10(sc.rms(y[2 * SR :])) > -40  # raised by up to 20 dB
    assert np.max(np.abs(y)) <= 10 ** (-1 / 20) + 1e-12


def test_device_scenarios_are_deterministic():
    x = np.random.default_rng(1).standard_normal(2 * SR) * 0.05
    for name in ("dev_budget_mic", "dev_noise_suppression", "dev_agc", "dev_flagship_isolation"):
        a, b = sc.apply(name, x, 7, {}), sc.apply(name, x, 7, {})
        assert a.shape == x.shape and np.array_equal(a, b) and np.all(np.isfinite(a))
