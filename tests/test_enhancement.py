"""Tests for research.enhancement. Model tests skip when the packages or weights are missing."""

import json
import sys

import numpy as np
import pytest
import soundfile as sf

from research.enhancement import metrics, plots
from research.enhancement.config import load_config, resolve_device
from research.enhancement.denoise import DFN_CKPT, Denoised, dfn_dir
from research.enhancement.downstream import diarize, load_diarizer
from research.enhancement.pipeline import Enhancer, InvalidAudio, load_recording
from research.preprocessing.audio_io import load_audio

SR = 16000
OUTPUTS = {
    "original_audio.wav",
    "denoised_audio.wav",
    "original_waveform.png",
    "denoised_waveform.png",
    "original_spectrogram.png",
    "denoised_spectrogram.png",
    "spectrogram_comparison.png",
    "waveform_comparison.png",
    "evaluation_metrics.json",
}


def voiced(dur=3.0, sr=SR, f0=120.0):
    """Harmonic complex with speech-like on/off bursts (not speech; enough for DSP checks)."""
    t = np.arange(round(dur * sr)) / sr
    x = sum(np.sin(2 * np.pi * f0 * k * t) / k for k in range(1, 20))
    env = np.clip(np.sin(2 * np.pi * 1.5 * t) * 3, 0, 1)
    return (0.15 * env * x).astype(np.float32)


def real_speech(sr=SR):
    """The clip shipped with the ECAPA model. A synthetic buzz will not do for DeepFilterNet: it
    is (rightly) removed as noise."""
    from research.models.speaker.ecapa import default_model_dir

    path = default_model_dir() / "example1.wav"
    if not path.exists():
        pytest.skip("run scripts/fetch_ecapa.py")
    return load_audio(path, target_sr=sr, mono=True).waveform[0]


def noise(n, level=0.02, seed=0):
    return (level * np.random.default_rng(seed).standard_normal(n)).astype(np.float32)


@pytest.fixture
def noisy_wav(tmp_path):
    x = voiced()
    path = tmp_path / "in.wav"
    sf.write(path, x + noise(len(x)), SR, subtype="PCM_16")
    return path


@pytest.fixture
def fake(monkeypatch):
    """Enhancer whose method halves the signal: tests the pipeline without any model."""
    e = Enhancer(load_config(None, {"plots": {"dpi": 40}}))
    e._denoisers["spectral_gate"] = lambda x, sr: Denoised(
        x * 0.5, "spectral_gate", 0.01, ("half",), {}
    )
    return e


# ---------------------------------------------------------------------- configuration, loading


def test_config_rejects_unknown_names_and_keeps_defaults():
    assert (
        load_config(None, {"deepfilternet": {"atten_lim_db": 12}})["deepfilternet"]["chunk_s"] == 60
    )
    for bad in ({"devise": "cpu"}, {"plots": {"dppi": 1}}, {"plots": 3}):
        with pytest.raises(ValueError):
            load_config(None, bad)


def test_missing_gpu_is_an_error_not_a_silent_fallback():
    import torch

    assert resolve_device("cpu") == "cpu"
    if not torch.cuda.is_available():
        assert resolve_device("auto") == "cpu"
        with pytest.raises(RuntimeError):
            resolve_device("cuda")


@pytest.mark.parametrize("sr", [8000, 16000, 22050, 44100, 48000])
def test_sample_rate_is_never_changed_by_loading(tmp_path, sr):
    sf.write(tmp_path / "a.wav", voiced(1.0, sr), sr)
    r = load_recording(tmp_path / "a.wav", load_config())
    assert (r.sr, len(r.samples), r.steps) == (sr, sr, ())


def test_stereo_is_mixed_and_logged(tmp_path):
    x = voiced(1.0)
    sf.write(tmp_path / "s.wav", np.stack([x, 0.5 * x], 1), SR, subtype="FLOAT")
    r = load_recording(tmp_path / "s.wav", load_config())
    assert r.info.channels == 2 and r.steps == ("mono:mean",)
    np.testing.assert_allclose(r.samples, 0.75 * x, atol=1e-6)


def test_over_full_scale_float_is_scaled_not_clipped(tmp_path):
    x = voiced(1.0) * 10
    sf.write(tmp_path / "f.wav", x, SR, subtype="FLOAT")
    r = load_recording(tmp_path / "f.wav", load_config())
    assert np.abs(r.samples).max() == pytest.approx(0.99, abs=1e-5)
    assert np.corrcoef(r.samples, x)[0, 1] > 0.99999 and r.steps[0].startswith("gain:")


def test_bad_files_give_a_clear_error(tmp_path):
    cfg = load_config()
    (tmp_path / "junk.wav").write_bytes(b"not audio at all" * 10)
    (tmp_path / "zero.wav").write_bytes(b"")
    sf.write(tmp_path / "empty.wav", np.zeros(0, np.float32), SR)
    sf.write(tmp_path / "silent.wav", np.zeros(SR, np.float32), SR)
    sf.write(tmp_path / "short.wav", voiced(0.1), SR)
    sf.write(tmp_path / "x.flac", voiced(1.0), SR)
    sf.write(tmp_path / "cut.wav", voiced(1.0), SR)
    data = (tmp_path / "cut.wav").read_bytes()
    (tmp_path / "cut.wav").write_bytes(data[: len(data) // 2])
    for name in (
        "junk.wav",
        "zero.wav",
        "empty.wav",
        "silent.wav",
        "short.wav",
        "x.flac",
        "cut.wav",
        "missing.wav",
    ):
        with pytest.raises(InvalidAudio):
            load_recording(tmp_path / name, cfg)
    with pytest.raises(InvalidAudio, match="longer"):
        load_recording(tmp_path / "silent.wav", load_config(None, {"max_duration_s": 0.5}))


# ------------------------------------------------------------------------------------- metrics


def test_si_sdr_known_value_and_scale_invariance():
    rng = np.random.default_rng(1)
    r, n = rng.standard_normal((2, 50000))
    r -= r.mean()
    n -= n.mean()
    n -= (n @ r) / (r @ r) * r  # orthogonal noise, so the ratio is exact
    n *= np.sqrt((r @ r) / (n @ n)) * 10 ** (-10 / 20)
    assert metrics.si_sdr(r, r + n) == pytest.approx(10, abs=1e-6)
    assert metrics.si_sdr(r, 0.01 * (r + n)) == pytest.approx(10, abs=1e-6)
    assert metrics.snr(r, r + n) == pytest.approx(10, abs=1e-6)


def test_reference_metrics_refuse_misaligned_audio():
    x = voiced() + noise(3 * SR)
    with pytest.raises(ValueError, match="aligned"):
        metrics.against_reference(x, np.roll(x, 800), SR)
    with pytest.raises(ValueError, match="samples"):
        metrics.against_reference(x, x[:-1], SR)


def test_lag_sign():
    x = noise(SR)
    assert metrics.lag_samples(x, np.concatenate([np.zeros(37, np.float32), x[:-37]]), SR) == 37


def test_estimates_use_the_originals_frames():
    x = voiced() + noise(3 * SR, 0.005)
    e = metrics.estimated(x, 0.5 * x, SR)
    assert e["quiet_frames_level_change_db"] == pytest.approx(-6.02, abs=0.02)
    assert e["loud_frames_level_change_db"] == pytest.approx(-6.02, abs=0.02)
    assert "not an SNR" in e["note"]


# --------------------------------------------------------------------------------------- plots


def test_spectrograms_share_one_reference_and_show_the_real_signal():
    t = np.arange(SR) / SR
    x = (0.5 * np.sin(2 * np.pi * 1000 * t)).astype(np.float32)
    s = plots.compute(x, 0.1 * x, SR, load_config()["plots"])
    assert s.original_db.shape == s.enhanced_db.shape
    assert s.original_db.max() == pytest.approx(0, abs=1e-4)
    assert s.enhanced_db.max() == pytest.approx(-20, abs=0.01)  # the level drop is not hidden
    mid = s.original_db[:, s.original_db.shape[1] // 2]
    assert np.argmax(mid) * SR / s.n_fft == pytest.approx(1000, abs=SR / s.n_fft)
    with pytest.raises(ValueError):
        plots.compute(x, x[:-1], SR, load_config()["plots"])


def test_long_recordings_stay_below_the_frame_limit():
    x = noise(SR * 20)
    s = plots.compute(x, x, SR, {**load_config()["plots"], "max_frames": 100})
    assert s.original_db.shape[1] <= 102


def test_waveform_drawing_keeps_single_sample_peaks():
    x = np.zeros(1_000_000, np.float32)
    x[123_456] = 0.9
    assert plots._envelope(x, SR)[2].max() == np.float32(0.9)


# ------------------------------------------------------------------------------------ pipeline


def test_nine_outputs_and_untouched_input(fake, noisy_wav, tmp_path):
    before = noisy_wav.read_bytes()
    r = fake.process(noisy_wav, "spectral_gate", speaker=False)
    out = tmp_path / "out"
    assert {p.name for p in r.save(out)} == OUTPUTS == {p.name for p in out.iterdir()}
    assert noisy_wav.read_bytes() == before == (out / "original_audio.wav").read_bytes()
    x, sr = sf.read(out / "denoised_audio.wav", dtype="float32")
    assert sr == SR
    np.testing.assert_allclose(x, r.audio("enhanced"), atol=1 / 32768)
    rep = json.loads((out / "evaluation_metrics.json").read_text())
    assert "need one" in rep["reference_based"]["status"]  # nothing invented without a reference
    assert rep["measured"]["delay_of_enhanced_samples"] == 0
    with pytest.raises(FileExistsError):
        r.save(out)
    r.save(out, overwrite=True)


def test_enhancement_is_optional(fake, noisy_wav):
    r = fake.process(noisy_wav, "none", speaker=False)
    np.testing.assert_array_equal(r.audio("original"), r.audio("enhanced"))
    assert r.report["enhancement"] is None
    with pytest.raises(ValueError):
        fake.process(noisy_wav, "magic")


def test_overshoot_is_scaled_down(noisy_wav):
    e = Enhancer(load_config())
    e._denoisers["spectral_gate"] = lambda x, sr: Denoised(x * 50, "spectral_gate", 0.01, (), {})
    r = e.process(noisy_wav, "spectral_gate", speaker=False)
    assert np.abs(r.audio("enhanced")).max() == pytest.approx(0.99, abs=1e-5)
    assert "peak limit" in r.report["enhancement"]["steps"][-1]


# ---------------------------------------------------------------------------------- downstream


def _two_speakers(x, sr):
    return [(1.0, 2.0, "B"), (0.0, 1.0, "A"), (2.0, 2.5, "A")]


def test_diarizer_contract(fake, noisy_wav):
    x = np.zeros(3 * SR, np.float32)
    assert diarize(None, x, SR)["status"] == "not_connected"
    d = diarize(_two_speakers, x, SR)
    assert (d["n_speakers"], d["talk_time_s"]) == (2, {"A": 1.5, "B": 1.0})
    with pytest.raises(ValueError):
        diarize(lambda x, sr: [(0, 99, "A")], x, SR)
    assert load_diarizer(None) is None and load_diarizer("json:dumps") is json.dumps
    with pytest.raises(ValueError):
        load_diarizer("json")

    got = {}
    fake.diarizer = lambda x, sr: got.setdefault(len(got), x) is None or []
    r = fake.process(noisy_wav, "spectral_gate", speaker=False)
    for which in ("original", "enhanced"):  # either version reaches the module
        assert fake.downstream(r, which)["input"] == which
    np.testing.assert_array_equal(got[0] * 0.5, got[1])


def test_existing_verification_accepts_either_version(fake, noisy_wav):
    pytest.importorskip("speechbrain")
    from research.inference.analyze import FileAnalyzer
    from research.models.speaker.ecapa import default_model_dir

    if not (default_model_dir() / "hyperparams.yaml").exists():
        pytest.skip("run scripts/fetch_ecapa.py")
    r = fake.process(noisy_wav, "spectral_gate")
    v = fake.downstream(r, "original", [str(noisy_wav)])["verification"]
    assert v["cosine"] == pytest.approx(1, abs=1e-3) and v["match"]
    # same numbers as the application's own path on the untouched file
    direct = FileAnalyzer(detectors=())
    from research.inference.analyze import _load_16k_mono

    assert (
        direct.speaker_check(_load_16k_mono(noisy_wav)[0], [str(noisy_wav)]).cosine == v["cosine"]
    )
    # ECAPA normalises level, so halving the signal must not move the embedding
    assert r.report["speaker_preservation"]["cosine_original_vs_enhanced"] > 0.99


# -------------------------------------------------------------------------------- real methods


@pytest.mark.parametrize("sr", [8000, 16000, 44100])
def test_spectral_gate(sr):
    pytest.importorskip("noisereduce")
    x = voiced(3.0, sr)
    n = noise(len(x))
    from research.enhancement.denoise import make_denoiser

    d = make_denoiser("spectral_gate", load_config())(x + n, sr)
    assert d.waveform.shape == x.shape and d.waveform.dtype == np.float32
    assert metrics.lag_samples(x + n, d.waveform, sr) == 0
    assert metrics.estimated(x + n, d.waveform, sr)["quiet_frames_level_change_db"] < -6


@pytest.fixture(scope="module")
def dfn():
    pytest.importorskip("libdf")
    if not (dfn_dir() / DFN_CKPT).exists():
        pytest.skip("run scripts/fetch_deepfilternet.py")
    from research.enhancement.denoise import make_denoiser

    return make_denoiser("deepfilternet", load_config(None, {"device": "cpu"}))


@pytest.mark.parametrize("sr", [8000, 16000, 44100, 48000])
def test_deepfilternet_keeps_length_and_timing(dfn, sr):
    clean = real_speech(sr)
    x = clean + noise(len(clean), 0.01)
    d = dfn(x, sr)
    assert d.waveform.shape == x.shape and np.isfinite(d.waveform).all()
    assert abs(metrics.lag_samples(clean, d.waveform, sr)) <= 1
    assert metrics.si_sdr(clean, d.waveform) > metrics.si_sdr(clean, x) + 3
    np.testing.assert_array_equal(d.waveform, dfn(x, sr).waveform)  # no state carried over


def test_deepfilternet_chunks_match_one_pass(dfn):
    sr = 48000
    x = np.concatenate([real_speech(sr)] * 3)
    x = x + noise(len(x), 0.005)
    whole = dfn(x, sr).waveform
    old = dict(dfn.cfg)
    try:
        dfn.cfg.update(chunk_s=3, context_s=2)
        d = dfn(x, sr)
    finally:
        dfn.cfg.update(old)
    assert d.waveform.shape == x.shape and "1 chunk(s)" not in d.steps[0]
    assert metrics.snr(whole, d.waveform) > 20


def test_deepfilternet_restores_the_thread_setting(dfn):
    import torch

    before = torch.get_num_threads()
    try:
        torch.set_num_threads(3)
        dfn(noise(SR), SR)
        assert torch.get_num_threads() == 3
    finally:
        torch.set_num_threads(before)


def test_attenuation_limit(dfn):
    x = noise(3 * 48000)
    try:
        dfn.cfg["atten_lim_db"] = 12
        y = dfn(x, 48000).waveform
    finally:
        dfn.cfg["atten_lim_db"] = None
    drop = 20 * np.log10(np.std(y[48000:]) / np.std(x[48000:]))
    assert -13 < drop < -10


# ----------------------------------------------------------------------------------- real time


def _streams():
    from research.enhancement import live

    out = [live.BandpassStream(SR)]
    if live.gtcrn_path().exists():
        out.append(live.GtcrnStream())
    return out


def test_live_blocks_of_any_size_give_the_same_audio():
    from research.enhancement.live import run_all

    x = noise(SR, 0.1)
    for s in _streams():
        whole = run_all(s, x)
        s.reset()
        cuts = np.cumsum([1, 100, 255, 256, 257, 700, 3000])
        parts = [s.push(p) for p in np.split(np.concatenate([x, np.zeros(1024, np.float32)]), cuts)]
        y = np.concatenate(parts)[s.delay :][: len(x)]
        np.testing.assert_allclose(y, whole[: len(y)], atol=1e-6)
        assert len(whole) == len(x)


def test_live_output_never_depends_on_the_future():
    x = noise(SR, 0.1)
    changed = x.copy()
    changed[SR // 2 :] = 0
    for s in _streams():
        a = s.push(x)
        s.reset()
        b = s.push(changed)
        k = SR // 2 - 256
        np.testing.assert_array_equal(a[:k], b[:k])


def test_bandpass_removes_only_what_is_outside_the_band():
    from research.enhancement.live import BandpassStream

    t = np.arange(SR) / SR
    for hz, passes in ((60, False), (1000, True), (7000, False)):
        y = BandpassStream(SR).push(np.sin(2 * np.pi * hz * t).astype(np.float32))
        level = 20 * np.log10(np.sqrt(2) * np.std(y[SR // 2 :]))
        assert (abs(level) < 0.1) if passes else (level < -40), (hz, level)
    with pytest.raises(ValueError):
        BandpassStream(6000)


@pytest.mark.parametrize("sr", [8000, 16000, 44100])
def test_gtcrn_keeps_length_timing_and_speech(sr):
    from research.enhancement.denoise import make_denoiser
    from research.enhancement.live import gtcrn_path

    if not gtcrn_path().exists():
        pytest.skip("run scripts/fetch_gtcrn.py")
    clean = real_speech(sr)
    x = clean + noise(len(clean), 0.02)
    y = make_denoiser("gtcrn", load_config())(x, sr).waveform
    assert len(y) == len(x)
    assert abs(metrics.lag_samples(clean, y, sr)) <= 1
    assert metrics.si_sdr(clean, y) > metrics.si_sdr(clean, x) + 3


def test_microphone_loop_fills_every_block(monkeypatch):
    """Stand-in for the audio device: every callback must fill its block, and errors must show."""
    import types

    from scripts import live_denoise as L

    blocks = []

    class Stream:
        def __init__(self, samplerate, blocksize, channels, dtype, callback):
            assert (samplerate, channels, dtype) == (16000, 1, "float32")
            for _ in range(20):
                out = np.full((blocksize, 1), np.nan, np.float32)
                callback(noise(blocksize, 0.1)[:, None], out, blocksize, None, None)
                blocks.append(out)

        def __enter__(self):
            raise KeyboardInterrupt

        def __exit__(self, *_):
            return False

    monkeypatch.setitem(sys.modules, "sounddevice", types.SimpleNamespace(Stream=Stream))
    for s in _streams():
        blocks.clear()
        with pytest.raises(KeyboardInterrupt):
            L.microphone(s)
        assert len(blocks) == 20 and np.isfinite(np.concatenate(blocks)).all()
