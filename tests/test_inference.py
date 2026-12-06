"""Tests for the file-analysis pipeline (window placement, verdict rule, end-to-end if fetched)."""

from __future__ import annotations

import numpy as np
import pytest
import soundfile as sf

from research.inference import analyze as an


def test_short_clip_is_one_window():
    assert an.analysis_windows(10_000) == [(0, 10_000)]
    assert an.analysis_windows(an.WIN) == [(0, an.WIN)]


def test_tail_window_ends_at_signal_end_without_tiling():
    n = an.WIN + 5_000  # 5,000 leftover samples
    b = an.analysis_windows(n)
    assert b == [(0, an.WIN), (n - an.WIN, n)]
    assert all(e - s == an.WIN for s, e in b)


def test_exact_multiple_has_no_extra_window():
    n = an.WIN + an.HOP
    assert an.analysis_windows(n) == [(0, an.WIN), (an.HOP, an.HOP + an.WIN)]


def _r(above: bool) -> an.DetectorResult:
    return an.DetectorResult("d", 0.0, "src", [1.0], 1.0, above)


def test_verdict_rule():
    assert an._verdict([_r(True), _r(True)]) == "likely genuine"
    assert an._verdict([_r(False), _r(False)]) == "likely synthetic"
    assert an._verdict([_r(True), _r(False)]) == "inconclusive"


def test_thresholds_come_from_committed_results():
    for name in an.THRESHOLD_SOURCES:
        thr, src = an.load_threshold(name)
        assert np.isfinite(thr) and src.endswith(an.THRESHOLD_SOURCES[name][1])


def _models_fetched() -> bool:
    from research.models.antispoofing import aasist, rawnet2

    return (aasist.DEFAULT_REPO_DIR / "models" / "AASIST.py").exists() and (
        rawnet2.default_weights_path().exists()
    )


@pytest.mark.skipif(not _models_fetched(), reason="fetch AASIST and RawNet2 first")
def test_end_to_end_on_stereo_44k_file(tmp_path):
    rng = np.random.default_rng(0)
    p = tmp_path / "noise.wav"
    sf.write(p, 0.05 * rng.standard_normal((44100 * 5, 2)), 44100)
    a = an.FileAnalyzer().analyze(p)
    assert a.processing == ["mono:mean", "resample:44100->16000"]
    assert a.original_channels == 2 and a.duration_s == pytest.approx(5.0, abs=1e-3)
    assert len(a.windows) == 2 and {d.name for d in a.detectors} == {"aasist", "rawnet2"}
    assert a.verdict in {"likely genuine", "likely synthetic", "inconclusive"}
