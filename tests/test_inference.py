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


def test_calibration_loaded_from_probe_results(tmp_path, monkeypatch):
    import json

    res = {"track1": {"aasist5": {
        "calibration": {"w": [0.5], "b": -1.0, "prior": 0.5}, "cal_eer_threshold_llr": 0.25,
        "verdict_band": {"genuine_above_llr": 2.0, "synthetic_below_llr": -0.5},
    }}}  # fmt: skip
    (tmp_path / "r.json").write_text(json.dumps(res))
    monkeypatch.setattr(an, "ROOT", tmp_path)
    monkeypatch.setitem(an.CALIBRATION_SOURCES, "aasist5", ("r.json", "aasist5"))
    c = an.load_calibration("aasist5")
    assert c.llr(4.0) == pytest.approx(1.0)
    assert c.threshold_raw == pytest.approx(2.5)  # 0.5 * 2.5 - 1 = 0.25
    assert c.source == "r.json:track1.aasist5"
    assert [c.vote(x) for x in (2.0, 1.9, -0.5, -0.6)] == [
        "genuine", "inconclusive", "inconclusive", "synthetic",
    ]  # fmt: skip


def test_committed_probe_calibration_is_usable():
    c = an.load_calibration("aasist5")
    assert c.a > 0 and c.synthetic_below_llr <= c.threshold_llr <= c.genuine_above_llr


def test_verdict_with_inconclusive_votes():
    d = an.DetectorResult("aasist5", 0.0, "s", [1.0], 1.0, True, 0.3, "inconclusive")
    assert an._verdict([d]) == "inconclusive"
    assert an._verdict([_r(True)]) == "likely genuine"


def _models_fetched() -> bool:
    from research.models.antispoofing import aasist

    return (aasist._EXTERNAL / "asvspoof5" / "Baseline-AASIST" / "models" / "AASIST.py").exists()


@pytest.mark.skipif(not _models_fetched(), reason="run scripts/fetch_aasist.sh first")
def test_end_to_end_on_stereo_44k_file(tmp_path):
    rng = np.random.default_rng(0)
    p = tmp_path / "noise.wav"
    sf.write(p, 0.05 * rng.standard_normal((44100 * 5, 2)), 44100)
    a = an.FileAnalyzer().analyze(p)
    assert a.processing == ["mono:mean", "resample:44100->16000"]
    assert a.original_channels == 2 and a.duration_s == pytest.approx(5.0, abs=1e-3)
    assert len(a.windows) == 2 and [d.name for d in a.detectors] == ["aasist5"]
    d = a.detectors[0]
    assert d.file_llr is not None and d.vote in {"genuine", "synthetic", "inconclusive"}
    assert a.verdict in {"likely genuine", "likely synthetic", "inconclusive"}
