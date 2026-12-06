"""ffmpeg codec round trips: length, rate, band limits and determinism."""

from __future__ import annotations

import shutil

import numpy as np
import pytest

from research.preprocessing.codecs import CODECS, codec_roundtrip
from research.preprocessing.quality import high_band_db

pytestmark = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg")


def _speechlike(n=32000, sr=16000):
    t = np.arange(n) / sr
    rng = np.random.default_rng(0)
    # harmonics of a varying pitch plus broadband noise, 16 kHz
    f0 = 140 + 30 * np.sin(2 * np.pi * 0.7 * t)
    phase = 2 * np.pi * np.cumsum(f0) / sr
    x = sum(np.sin(k * phase) / k for k in range(1, 40))
    return (0.1 * x / np.abs(x).max() + 0.01 * rng.standard_normal(n)).astype(np.float32)


@pytest.mark.parametrize("codec", sorted(CODECS))
def test_roundtrip_shape_and_band(codec):
    x = _speechlike()
    y = codec_roundtrip(x, 16000, codec)
    assert y.shape == x.shape and y.dtype == np.float32 and np.isfinite(y).all()
    assert np.abs(y).max() > 0.01  # not silenced
    hb = high_band_db(y, 16000)
    if CODECS[codec]["sr"] == 8000:
        assert hb < -30  # nothing above 4 kHz survives
    else:
        assert hb > -30  # wideband codecs keep the 4.5-7.5 kHz band
    assert np.array_equal(y, codec_roundtrip(x, 16000, codec))  # deterministic


def test_unknown_codec():
    with pytest.raises(ValueError):
        codec_roundtrip(np.zeros(1000), 16000, "amr")
