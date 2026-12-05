"""Tests for research.preprocessing: loading, transforms, segmentation, quality, validation.

Covers the Day-3 checklist: empty, corrupted, silent, stereo, different sample rates, short,
long and clipped audio, plus streaming/offline segmentation equivalence.
"""

import os

import numpy as np
import pytest
import soundfile as sf

from research.preprocessing import features
from research.preprocessing.audio_io import (
    AudioLoadError,
    inspect_audio,
    iter_audio_blocks,
    load_audio,
    wav_truncation,
)
from research.preprocessing.quality import analyze_quality
from research.preprocessing.segmentation import StreamingWindower, segment, window_bounds
from research.preprocessing.transforms import peak_normalize, resample, to_mono
from research.preprocessing.validation import ValidationPolicy, validate_audio

SR = 16000


def tone(f=440.0, dur=1.0, sr=SR, amp=0.5):
    t = np.arange(round(dur * sr)) / sr
    return (amp * np.sin(2 * np.pi * f * t)).astype(np.float32)


def speechlike(dur=2.0, sr=SR, seed=0):
    """Amplitude-modulated noise burst + pauses: has loud and quiet frames, like speech."""
    rng = np.random.default_rng(seed)
    n = round(dur * sr)
    env = (np.sin(2 * np.pi * 2 * np.arange(n) / sr) > 0).astype(np.float32)
    x = 0.1 * env * rng.standard_normal(n) + 0.001 * rng.standard_normal(n)
    return np.clip(x, -0.99, 0.99).astype(np.float32)  # stays in PCM range


def peak_hz(x, sr):
    return float(np.fft.rfftfreq(x.size, 1 / sr)[np.argmax(np.abs(np.fft.rfft(x)))])


# ---------------------------------------------------------------- loading


def test_load_mono_flac_roundtrip(tmp_path):
    x = tone()
    sf.write(tmp_path / "a.flac", x, SR, subtype="PCM_16")
    d = load_audio(tmp_path / "a.flac")
    assert d.waveform.shape == (1, SR) and d.waveform.dtype == np.float32
    assert d.original.format == "FLAC" and d.original.subtype == "PCM_16"
    assert d.processing == ()  # nothing applied implicitly
    np.testing.assert_allclose(d.waveform[0], x, atol=1 / 2**15)


def test_stereo_preserved_unless_mono_requested(tmp_path):
    left, right = tone(440), tone(880, amp=0.25)
    sf.write(tmp_path / "s.wav", np.stack([left, right], 1), SR)
    d = load_audio(tmp_path / "s.wav")
    assert d.waveform.shape == (2, SR) and d.original.channels == 2
    m = load_audio(tmp_path / "s.wav", mono=True)
    assert m.waveform.shape == (1, SR) and m.processing == ("mono:mean",)
    np.testing.assert_allclose(m.waveform[0], (left + right) / 2, atol=1e-4)
    f = load_audio(tmp_path / "s.wav", mono=True, mono_method="first")
    np.testing.assert_allclose(f.waveform[0], left, atol=1e-4)
    assert m.original.channels == 2  # original metadata kept


@pytest.mark.parametrize("sr_in", [8000, 22050, 44100, 48000])
def test_different_sample_rates_resampled_to_16k(tmp_path, sr_in):
    sf.write(tmp_path / "r.wav", tone(440, 2.0, sr_in), sr_in)
    d = load_audio(tmp_path / "r.wav", target_sr=SR)
    assert d.sample_rate == SR and d.original.sample_rate == sr_in
    assert d.num_samples == 2 * SR
    assert abs(peak_hz(d.waveform[0], SR) - 440) < 1.0
    assert d.processing == (f"resample:{sr_in}->{SR}",)


def test_no_resample_when_rate_matches(tmp_path):
    sf.write(tmp_path / "a.wav", tone(), SR)
    assert load_audio(tmp_path / "a.wav", target_sr=SR).processing == ()


def test_downsampling_removes_content_above_nyquist():
    x = tone(7000, 1.0, 44100) + tone(12000, 1.0, 44100)
    y = resample(x[None], 44100, SR)[0]
    spec = np.abs(np.fft.rfft(y))
    freqs = np.fft.rfftfreq(y.size, 1 / SR)
    assert spec[np.argmin(np.abs(freqs - 7000))] > 100 * spec[freqs > 7900].max()


# ---------------------------------------------------------------- empty / corrupted


def test_missing_file(tmp_path):
    with pytest.raises(AudioLoadError, match="not found"):
        load_audio(tmp_path / "nope.wav")


def test_zero_byte_file(tmp_path):
    (tmp_path / "e.wav").write_bytes(b"")
    with pytest.raises(AudioLoadError):
        load_audio(tmp_path / "e.wav")


def test_valid_header_zero_samples(tmp_path):
    sf.write(tmp_path / "z.wav", np.zeros(0, np.float32), SR)
    with pytest.raises(AudioLoadError, match="no audio samples"):
        load_audio(tmp_path / "z.wav")


def test_garbage_bytes(tmp_path):
    (tmp_path / "g.wav").write_bytes(os.urandom(4096))
    with pytest.raises(AudioLoadError, match="header"):
        load_audio(tmp_path / "g.wav")


def test_truncated_flac_detected(tmp_path):
    sf.write(tmp_path / "a.flac", tone(dur=3.0), SR)
    b = (tmp_path / "a.flac").read_bytes()
    (tmp_path / "t.flac").write_bytes(b[: len(b) // 2])
    with pytest.raises(AudioLoadError):
        load_audio(tmp_path / "t.flac")


def test_truncated_wav_detected(tmp_path):
    # libsndfile alone would silently return the first half of this file.
    sf.write(tmp_path / "a.wav", tone(dur=3.0), SR, subtype="PCM_16")
    b = (tmp_path / "a.wav").read_bytes()
    (tmp_path / "t.wav").write_bytes(b[: len(b) // 2])
    assert wav_truncation(tmp_path / "a.wav") is None
    declared, available = wav_truncation(tmp_path / "t.wav")
    assert available < declared
    with pytest.raises(AudioLoadError, match="truncated"):
        load_audio(tmp_path / "t.wav")
    lenient = load_audio(tmp_path / "t.wav", strict=False)
    assert "truncated" in lenient.processing and lenient.num_samples < 3 * SR


def test_inspect_does_not_decode(tmp_path):
    sf.write(tmp_path / "a.wav", tone(dur=2.5, sr=22050), 22050)
    info = inspect_audio(tmp_path / "a.wav")
    assert (info.sample_rate, info.channels, info.frames) == (22050, 1, round(2.5 * 22050))
    assert info.duration_s == pytest.approx(2.5)


# ---------------------------------------------------------------- long recordings


def test_long_recording_streamed_in_blocks(tmp_path):
    x = speechlike(dur=600.0)  # 10 minutes
    sf.write(tmp_path / "long.flac", x, SR)
    blocks = list(iter_audio_blocks(tmp_path / "long.flac", block_frames=SR * 30))
    assert len(blocks) == 20 and all(b.shape[0] == 1 for b in blocks)
    np.testing.assert_allclose(np.concatenate(blocks, axis=1)[0], x, atol=1 / 2**15)
    report = validate_audio(x[None], SR)
    assert "too_long" not in report.codes()  # 600 s is exactly the limit
    longer = validate_audio(x[None], SR, ValidationPolicy(max_duration_s=300))
    assert "too_long" in longer.codes() and longer.ok  # warning only


def test_block_overlap_validation(tmp_path):
    sf.write(tmp_path / "a.wav", tone(), SR)
    with pytest.raises(ValueError):
        list(iter_audio_blocks(tmp_path / "a.wav", 100, overlap_frames=100))


# ---------------------------------------------------------------- transforms


def test_to_mono_and_peak_normalize():
    x = np.stack([tone(), -tone()])
    assert np.allclose(to_mono(x), 0)  # anti-phase cancels: documented behaviour
    with pytest.raises(ValueError):
        to_mono(tone())  # 1-D rejected
    y = peak_normalize(tone(amp=0.1)[None])
    assert np.abs(y).max() == pytest.approx(0.99, abs=1e-6)
    silent = np.zeros((1, 100), np.float32)
    assert peak_normalize(silent) is silent


# ---------------------------------------------------------------- segmentation


def test_window_bounds_policies():
    assert window_bounds(10, 4, 2, "drop") == [(0, 4), (2, 6), (4, 8), (6, 10)]
    assert window_bounds(11, 4, 2, "drop") == [(0, 4), (2, 6), (4, 8), (6, 10)]
    assert window_bounds(11, 4, 2, "pad")[-1] == (8, 11)
    assert window_bounds(3, 4, 2, "drop") == []
    assert window_bounds(3, 4, 2, "keep") == [(0, 3)]
    with pytest.raises(ValueError):
        window_bounds(10, 4, 5)  # hop > win would skip audio


def test_segment_short_recording_padded():
    x = tone(dur=0.3)[None]
    w = segment(x, SR, win_s=1.0, hop_s=0.5, tail="pad")
    assert len(w) == 1 and w[0].samples.shape == (1, SR)
    assert w[0].padded == SR - x.shape[1] and w[0].end == x.shape[1]
    assert segment(x, SR, 1.0, 0.5, tail="drop") == []


def test_segment_overlap_and_coverage():
    x = speechlike(dur=4.3)[None]
    ws = segment(x, SR, win_s=1.0, hop_s=0.25, tail="pad")
    assert all(w.samples.shape == (1, SR) for w in ws)
    assert ws[1].start - ws[0].start == SR // 4
    covered = np.zeros(x.shape[1], bool)
    for w in ws:
        covered[w.start : w.end] = True
        np.testing.assert_array_equal(w.samples[:, : w.end - w.start], x[:, w.start : w.end])
    assert covered.all()


@pytest.mark.parametrize("tail", ["drop", "pad", "keep"])
@pytest.mark.parametrize("chunk", [1, 160, 3200, 7919, 100000])
def test_streaming_matches_offline(tail, chunk):
    x = speechlike(dur=3.7, seed=1)[None]
    offline = segment(x, SR, 1.0, 0.25, tail=tail)
    sw = StreamingWindower(SR, 1.0, 0.25, tail=tail)
    online = []
    for i in range(0, x.shape[1], chunk):
        online.extend(sw.push(x[:, i : i + chunk]))
    online.extend(sw.flush())
    assert [(w.start, w.end, w.padded) for w in online] == [
        (w.start, w.end, w.padded) for w in offline
    ]
    for a, b in zip(online, offline, strict=True):
        np.testing.assert_array_equal(a.samples, b.samples)
    assert sw.samples_seen == x.shape[1]


def test_streaming_buffer_is_bounded():
    sw = StreamingWindower(SR, 1.0, 0.5)
    for _ in range(200):
        list(sw.push(np.zeros((1, 1600), np.float32)))
    assert sw._buf.shape[1] <= sw.win + 1600


# ---------------------------------------------------------------- quality + validation


def test_clean_speechlike_passes():
    r = validate_audio(speechlike()[None], SR)
    assert r.ok and r.issues == ()
    assert r.quality.snr_estimate_db > 20


def test_silent_audio():
    r = validate_audio(np.zeros((1, 2 * SR), np.float32), SR)
    assert not r.ok and "silent" in r.codes()
    assert r.quality.silence_ratio == 1.0 and r.quality.bandwidth_hz is None


def test_mostly_silent_warning():
    x = np.zeros(10 * SR, np.float32)
    x[: SR // 2] = tone(dur=0.5)
    r = validate_audio(x[None], SR)
    assert r.ok and "mostly_silent" in r.codes()


def test_clipping_detected():
    x = np.clip(tone(f=50.0, amp=3.0, dur=1.0), -1, 1)[None]  # long flat tops
    q = analyze_quality(x, SR)
    assert q.clipped_ratio > 0.5 and q.longest_clip_run > 16
    r = validate_audio(x, SR)
    assert "clipping" in r.codes() and r.ok  # clipping is a warning, not a rejection
    assert "clipping" not in validate_audio(tone()[None], SR).codes()


def test_short_audio_rejected():
    r = validate_audio(tone(dur=0.2)[None], SR)
    assert "too_short" in r.codes() and not r.ok


def test_sample_rate_and_multichannel_rules():
    assert "sample_rate" in validate_audio(tone(sr=8000)[None], 8000).codes()
    st = np.stack([tone(), tone()])
    assert "multichannel" in validate_audio(st, SR).codes()
    assert validate_audio(st, SR, ValidationPolicy(allow_multichannel=True)).ok


def test_non_finite_and_empty():
    x = tone()[None].copy()
    x[0, 10] = np.nan
    r = validate_audio(x, SR)
    assert "non_finite" in r.codes() and r.quality.non_finite == 1
    e = validate_audio(np.zeros((1, 0), np.float32), SR)
    assert e.codes() == {"empty"}


def test_bandwidth_detects_narrowband():
    wide = np.random.default_rng(0).standard_normal(2 * SR).astype(np.float32)[None] * 0.1
    narrow = resample(resample(wide, SR, 8000), 8000, SR)  # telephony-like band limit
    assert analyze_quality(wide, SR).bandwidth_hz > 7000
    assert analyze_quality(narrow, SR).bandwidth_hz < 4000


# ---------------------------------------------------------------- features


def test_feature_shapes():
    x = speechlike(1.0)[None]
    frames = 1 + SR // 160
    assert features.log_mel(x).shape == (1, 80, frames)
    assert features.lfcc(x).shape == (1, 60, frames)
    assert features.mfcc(x).shape == (1, 40, frames)
    assert features.linear_spectrogram_db(x).shape == (1, 257, frames)
    assert np.isfinite(features.log_mel(np.zeros((1, SR), np.float32))).all()


def test_plot_audio_writes_png(tmp_path):
    from research.preprocessing.visualize import plot_audio

    out = plot_audio(speechlike(1.0)[None], SR, "test", tmp_path / "f.png", "annotation")
    assert out.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
