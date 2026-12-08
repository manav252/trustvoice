import numpy as np
import pytest

from research.preprocessing.loudness import (
    PEAK_CEILING,
    LevelRange,
    active_level_db,
    correct_level,
)

SR = 16000
RANGE = LevelRange(-30.0, -15.0, "test")


def _talk(level_db: float, seconds: float = 4.0, pause: bool = True) -> np.ndarray:
    """Noise bursts at a known RMS, with silent gaps that the active level must ignore."""
    rng = np.random.default_rng(0)
    x = rng.standard_normal(int(SR * seconds))
    x *= 10 ** (level_db / 20) / np.sqrt(np.mean(x**2))
    if pause:
        x[SR : 2 * SR] = 0.0  # one silent second
    return x


def test_active_level_ignores_pauses():
    assert active_level_db(_talk(-20.0)) == pytest.approx(-20.0, abs=0.3)


def test_active_level_none_for_empty_or_silent():
    assert active_level_db(np.zeros(10)) is None
    assert active_level_db(np.zeros(SR)) is None


def test_in_range_clip_is_returned_unchanged():
    x = _talk(-20.0)
    y, c = correct_level(x, RANGE)
    assert c.reason == "in_range" and c.gain_db == 0.0
    assert np.array_equal(x, y)


def test_quiet_clip_is_raised_to_the_lower_edge():
    y, c = correct_level(_talk(-50.0), RANGE)
    assert c.reason == "raised"
    assert active_level_db(y) == pytest.approx(RANGE.low_db, abs=0.3)


def test_loud_clip_is_lowered_to_the_upper_edge():
    y, c = correct_level(_talk(-5.0), RANGE)
    assert c.reason == "lowered" and c.gain_db < 0
    assert active_level_db(y) == pytest.approx(RANGE.high_db, abs=0.3)


def test_raise_never_pushes_the_peak_past_the_ceiling():
    x = _talk(-50.0)
    x[100] = 0.2  # one spike: the full +20 dB would take it to 2.0
    y, c = correct_level(x, RANGE)
    assert c.reason == "peak_limited"
    assert np.max(np.abs(y)) <= PEAK_CEILING + 1e-9


def test_silence_is_never_amplified():
    x = _talk(-90.0)
    y, c = correct_level(x, RANGE)
    assert c.reason == "silence" and np.array_equal(x, y)
