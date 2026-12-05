"""Tests for the G.711 mu-law telephony simulation."""

import shutil
import subprocess

import numpy as np
import pytest
import soundfile as sf

from research.preprocessing.degradation import (
    float_to_pcm16,
    mulaw_decode,
    mulaw_encode,
    mulaw_roundtrip,
)
from research.preprocessing.quality import analyze_quality

SR = 16000
ALL_PCM16 = np.arange(-32768, 32768, dtype=np.int32).astype(np.int16)


def test_known_g711_codes():
    # zero -> 0xFF, full-scale positive -> 0x80, full-scale negative -> 0x00, -1 -> 0x7E
    # (values confirmed against ffmpeg on 2026-12-05).
    codes = mulaw_encode(np.array([0, 32767, -32768, -1], dtype=np.int16))
    assert codes.tolist() == [0xFF, 0x80, 0x00, 0x7E]


def test_decode_table_is_symmetric_and_monotonic():
    lin = mulaw_decode(np.arange(256, dtype=np.uint8)).astype(np.int32)
    pos = lin[128:][::-1]  # codes 0xFF..0x80 => increasing positive values
    assert np.all(np.diff(pos) > 0)
    np.testing.assert_array_equal(lin[:128], -lin[128:])
    assert lin.max() == 32124 and lin.min() == -32124


def test_encode_decode_is_idempotent():
    codes = mulaw_encode(ALL_PCM16)
    again = mulaw_encode(mulaw_decode(codes))
    np.testing.assert_array_equal(codes, again)


def test_quantisation_error_is_relative():
    x = ALL_PCM16.astype(np.int32)
    err = np.abs(mulaw_decode(mulaw_encode(ALL_PCM16)).astype(np.int32) - x)
    big = np.abs(x) > 1000
    assert (err[big] / np.abs(x[big])).max() < 0.07  # ~3% typical, segment-dependent
    # smallest G.711 step is 8; ffmpeg truncates to 14 bits first, so error stays within 1 step
    assert err[np.abs(x) < 100].max() < 8


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")
def test_bit_exact_with_ffmpeg_pcm_mulaw(tmp_path):
    src = tmp_path / "all.wav"
    sf.write(src, ALL_PCM16, 8000, subtype="PCM_16")
    raw = tmp_path / "all.ulaw"
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-y",
            "-i",
            str(src),
            "-f",
            "mulaw",
            "-c:a",
            "pcm_mulaw",
            str(raw),
        ],
        check=True,
    )
    ref = np.frombuffer(raw.read_bytes(), dtype=np.uint8)
    np.testing.assert_array_equal(mulaw_encode(ALL_PCM16), ref)
    # and decoding: ffmpeg mulaw -> s16
    dec = tmp_path / "dec.raw"
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-y",
            "-f",
            "mulaw",
            "-ar",
            "8000",
            "-ac",
            "1",
            "-i",
            str(raw),
            "-f",
            "s16le",
            str(dec),
        ],
        check=True,
    )
    np.testing.assert_array_equal(mulaw_decode(ref), np.frombuffer(dec.read_bytes(), "<i2"))


def test_roundtrip_shape_band_limit_and_snr():
    rng = np.random.default_rng(0)
    x = (0.1 * rng.standard_normal(2 * SR)).astype(np.float32)[None]
    y = mulaw_roundtrip(x, SR)
    assert y.shape == x.shape and y.dtype == np.float32
    assert analyze_quality(x, SR).bandwidth_hz > 7000
    assert analyze_quality(y, SR).bandwidth_hz < 4000  # narrowband after 8 kHz channel
    # A 1 kHz tone (inside the telephone band) survives with codec-level SNR.
    t = np.arange(2 * SR) / SR
    tone = (0.5 * np.sin(2 * np.pi * 1000 * t)).astype(np.float32)[None]
    out = mulaw_roundtrip(tone, SR)
    core = slice(800, -800)  # ignore resampler edge transients
    noise = out[0, core] - tone[0, core]
    snr = 10 * np.log10(np.mean(tone[0, core] ** 2) / np.mean(noise**2))
    assert 30 < snr < 45, snr  # G.711 is ~38 dB for loud sine waves


def test_roundtrip_is_deterministic_and_rejects_1d():
    x = np.random.default_rng(1).standard_normal((1, SR)).astype(np.float32) * 0.1
    np.testing.assert_array_equal(mulaw_roundtrip(x, SR), mulaw_roundtrip(x, SR))
    with pytest.raises(ValueError):
        mulaw_roundtrip(x[0], SR)


def test_float_to_pcm16_saturates():
    assert float_to_pcm16(np.array([1.5, -1.5, 0.0])).tolist() == [32767, -32768, 0]
