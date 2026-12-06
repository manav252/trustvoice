"""Live analysis: same windows and same final verdict as file analysis."""

from __future__ import annotations

import numpy as np
import pytest
import soundfile as sf

from research.inference import analyze as an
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

    def summarize(self, window_scores):
        return an.FileAnalyzer.summarize(self, window_scores)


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
    assert final.verdict == offline.verdict
    for a, b in zip(final.detectors, offline.detectors, strict=True):
        np.testing.assert_allclose(a.window_scores, b.window_scores, atol=1e-3)
        assert a.vote == b.vote
