"""Live analysis: same windows as file analysis; verdict from the mean of the last 5 windows."""

from __future__ import annotations

import numpy as np
import pytest
import soundfile as sf

from research.inference import analyze as an
from research.inference.streaming import LIVE_RECENT_WINDOWS as LIVE_K
from research.inference.streaming import StreamSession


class ToyAnalyzer:
    """Scores a segment by its RMS; uses the real summarize rule with a fixed threshold."""

    def __init__(self):
        self.segments = []
        self.thresholds = {"toy": (0.05, "toy")}
        self.calibrations = {}

    def score_segments(self, segments):
        self.segments += [len(s) for s in segments]
        return {"toy": [round(float(np.sqrt(np.mean(np.square(s)))), 4) for s in segments]}

    def summarize(self, window_scores, channel=None, recent=None):
        return an.FileAnalyzer.summarize(self, window_scores, channel, recent)


def _chunks(x, rng):
    i = 0
    while i < len(x):
        n = int(rng.integers(1, 9000))
        yield x[i : i + n]
        i += n


@pytest.mark.parametrize("seconds", [1.5, 4.0375, 5.0, 7.3, 12.0])
def test_stream_windows_match_file_windows(seconds):
    rng = np.random.default_rng(0)
    x = (0.1 * rng.standard_normal(int(seconds * an.SR))).astype(np.float32)
    toy = ToyAnalyzer()
    s = StreamSession(toy)
    updates = [u for c in _chunks(x, rng) for u in s.push(c)]
    final = s.finish()
    expected = an.analysis_windows(len(x))
    assert s._bounds == expected
    assert toy.segments == [e - b for b, e in expected]
    assert final.final and final.n_windows == len(expected)
    # live updates come only from full windows; the tail (or a short clip) comes at finish
    full = an.window_bounds(len(x), an.WIN, an.HOP, tail="drop") if len(x) >= an.WIN else []
    assert all(not u.final for u in updates) and len(updates) == len(full)
    # running result after each window uses all windows so far
    assert [u.n_windows for u in updates] == list(range(1, len(updates) + 1))


def test_stream_rejects_bad_input_and_double_finish():
    s = StreamSession(ToyAnalyzer(), max_s=1.0)
    with pytest.raises(ValueError):
        s.push(np.full(10, np.nan, dtype=np.float32))
    with pytest.raises(ValueError):
        s.push(np.zeros(int(1.5 * an.SR), dtype=np.float32))
    assert s.finish().verdict == "inconclusive"
    with pytest.raises(RuntimeError):
        s.finish()
    with pytest.raises(ValueError):
        StreamSession(ToyAnalyzer(), sample_rate=4000)


def test_stream_at_48k_resamples_each_window():
    rng = np.random.default_rng(1)
    x = (0.1 * rng.standard_normal(48000 * 6)).astype(np.float32)
    toy = ToyAnalyzer()
    s = StreamSession(toy, sample_rate=48000)
    for c in _chunks(x, rng):
        s.push(c)
    s.finish()
    assert s.processing == ["resample per window:48000->16000"]
    assert toy.segments[0] == an.WIN  # one 4.04 s window at 16 kHz


def _models_fetched() -> bool:
    from research.models.antispoofing import aasist

    return (aasist._EXTERNAL / "asvspoof5" / "Baseline-AASIST" / "models" / "AASIST.py").exists()


@pytest.mark.skipif(not _models_fetched(), reason="run scripts/fetch_aasist.sh first")
def test_final_stream_verdict_equals_file_verdict(tmp_path):
    rng = np.random.default_rng(2)
    x = (0.05 * rng.standard_normal(int(7.3 * an.SR))).astype(np.float32)
    p = tmp_path / "clip.wav"
    sf.write(p, x, an.SR, subtype="FLOAT")
    fa = an.FileAnalyzer(threads=2)
    offline = fa.analyze(p)
    s = StreamSession(fa)
    for c in _chunks(x, rng):
        s.push(c)
    final = s.finish()
    for a, b in zip(final.detectors, offline.detectors, strict=True):
        np.testing.assert_allclose(a.window_scores, b.window_scores, atol=1e-3)
    live_rule, verdict = fa.summarize(
        {d.name: d.window_scores for d in offline.detectors}, offline.channel, recent=LIVE_K
    )
    assert final.verdict == verdict
    assert [d.vote for d in final.detectors] == [d.vote for d in live_rule]
    assert final.aggregation == "mean of the last 5 window scores"


@pytest.mark.skipif(not _models_fetched(), reason="run scripts/fetch_aasist.sh first")
def test_phone_band_audio_uses_narrowband_calibration_live_and_offline(tmp_path):
    import os
    from pathlib import Path

    from research.preprocessing.degradation import mulaw_roundtrip

    clip = Path(os.environ.get("TRUSTVOICE_DATA_ROOT", "/nonexistent"))
    clip = clip / "ASVspoof5" / "flac_D" / "D_0000000190.flac"  # a bona fide dev clip
    if not clip.exists():
        pytest.skip("needs TRUSTVOICE_DATA_ROOT with ASVspoof 5 dev audio")
    x, sr = sf.read(clip)
    assert sr == an.SR
    x = mulaw_roundtrip(np.tile(x, 3)[None, : int(7.3 * an.SR)], an.SR)[0]
    p = tmp_path / "phone.wav"
    sf.write(p, x, an.SR, subtype="FLOAT")
    fa = an.FileAnalyzer(threads=2)
    offline = fa.analyze(p)
    assert offline.channel["band"] == "narrowband"
    assert offline.detectors[0].threshold_source.startswith(an.MULAW_PROBE)
    assert an.NARROWBAND_CAVEAT in offline.caveats
    s = StreamSession(fa)
    for c in _chunks(x.astype(np.float32), np.random.default_rng(3)):
        s.push(c)
    final = s.finish()
    live_rule, verdict = fa.summarize(
        {d.name: d.window_scores for d in offline.detectors}, offline.channel, recent=LIVE_K
    )
    assert final.channel["band"] == "narrowband" and final.verdict == verdict
    assert final.detectors[0].vote == live_rule[0].vote
    assert final.detectors[0].threshold_source.startswith(an.MULAW_PROBE)


def test_live_verdict_follows_the_last_five_windows_not_the_whole_stream():
    """A loud start (toy 'genuine') then a quiet tail (toy 'synthetic'): the running median
    would stay 'genuine' while most windows are loud; the recent mean switches once the last
    five windows are quiet."""
    rng = np.random.default_rng(4)
    loud = 0.2 * rng.standard_normal(int(14 * an.SR))
    quiet = 0.01 * rng.standard_normal(int(12 * an.SR))
    s = StreamSession(ToyAnalyzer())
    ups = s.push(np.concatenate([loud, quiet]).astype(np.float32))
    assert ups[0].verdict == "likely genuine" and ups[0].aggregation.startswith("mean of the last")
    last = ups[-1]
    scores = last.detectors[0].window_scores
    assert np.median(scores) >= 0.05  # the whole-stream median still looks genuine
    assert last.detectors[0].file_score == round(float(np.mean(scores[-LIVE_K:])), 4)
    assert last.verdict == "likely synthetic"


def test_summarize_recent_mean_uses_only_the_last_k_scores():
    toy = ToyAnalyzer()
    res, _ = an.FileAnalyzer.summarize(toy, {"toy": [0.9, 0.9, 0.9, 0.0, 0.0]}, recent=2)
    assert res[0].file_score == 0.0 and res[0].vote == "synthetic"
    res, _ = an.FileAnalyzer.summarize(toy, {"toy": [0.9, 0.9, 0.9, 0.0, 0.0]})
    assert res[0].file_score == 0.9 and res[0].vote == "genuine"
