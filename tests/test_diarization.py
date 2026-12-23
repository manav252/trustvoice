"""Tests for research.diarization and the diarization error rate."""

import numpy as np
import pytest

from research.diarization.diarizer import SR, Diarizer, Settings, assign, cluster, windows
from research.evaluation.diarization_metrics import der, pooled

REF = [(0.0, 10.0, "a"), (10.0, 20.0, "b")]


# --------------------------------------------------------------------------- error rate


def test_perfect_result_with_other_names_is_zero():
    r = der(REF, [(10.0, 20.0, "x"), (0.0, 10.0, "y")], 20)
    assert r["der_pct"] == 0 and r["speakers_found"] == r["speakers_reference"] == 2


def test_each_error_type_by_hand():
    miss = der(REF, [(0, 10, "x"), (10, 15, "y")], 30)
    assert (miss["der_pct"], miss["miss_s"]) == (pytest.approx(25), pytest.approx(5))
    false = der(REF, [(0, 10, "x"), (10, 24, "y")], 30)
    assert (false["der_pct"], false["false_alarm_s"]) == (pytest.approx(20), pytest.approx(4))
    wrong = der(REF, [(0, 13, "x"), (13, 20, "y")], 30)
    assert (wrong["der_pct"], wrong["confusion_s"]) == (pytest.approx(15), pytest.approx(3))
    assert der(REF, [(0, 20, "x")], 20)["der_pct"] == pytest.approx(50)
    assert der(REF, [], 20)["der_pct"] == pytest.approx(100)


def test_overlap_counts_once_per_speaker():
    r = der([(0, 10, "a"), (5, 10, "b")], [(0, 10, "x")], 10)
    assert r["reference_s"] == pytest.approx(15) and r["miss_s"] == pytest.approx(5)


def test_collar_forgives_small_boundary_errors_only():
    hyp = [(0, 10.2, "x"), (10.2, 20, "y")]
    assert der(REF, hyp, 20)["der_pct"] == pytest.approx(1)
    assert der(REF, hyp, 20, collar=0.25)["der_pct"] == 0
    with pytest.raises(ValueError):
        der([], hyp, 20)


def test_pooling_weights_by_speech_time():
    a = der([(0, 10, "a")], [], 10)
    b = der([(0, 30, "a")], [(0, 30, "x")], 30)
    p = pooled([a, b])
    assert p["der_pct"] == 25 and p["speaker_count_exact"] == 1


# --------------------------------------------------------------------------- clustering


def test_windows_cover_every_region():
    cfg = Settings()
    regions = [(0, 5 * SR), (6 * SR, 6 * SR + 3000)]
    w = windows(regions, cfg)
    covered = np.zeros(7 * SR, bool)
    for a, b in w:
        assert any(ra <= a and b <= rb for ra, rb in regions)
        covered[a:b] = True
    assert covered[: 5 * SR].all() and covered[6 * SR : 6 * SR + 3000].all()


def voices(counts, spread=0.02, seed=0):
    rng = np.random.default_rng(seed)
    base = np.linalg.qr(rng.standard_normal((64, len(counts))))[0].T
    e = np.concatenate(
        [b + spread * rng.standard_normal((n, 64)) for b, n in zip(base, counts, strict=True)]
    )
    return e / np.linalg.norm(e, axis=1, keepdims=True), np.repeat(np.arange(len(counts)), counts)


def test_cluster_counts_speakers_and_obeys_a_given_number():
    e, truth = voices([20, 10, 15])
    w = np.full(len(e), 0.75)
    lab = cluster(e, w, Settings())
    assert len({(a, b) for a, b in zip(lab, truth, strict=True)}) == 3
    assert len(set(cluster(e, w, Settings(), 2))) == 2
    assert set(cluster(e, w, Settings(), 1)) == {0}
    assert list(cluster(e[:1], w[:1], Settings())) == [0]


def test_tiny_clusters_are_merged_but_never_all_removed():
    e, _ = voices([20, 1])
    assert len(set(cluster(e, np.full(21, 0.75), Settings()))) == 1
    assert len(set(cluster(e, np.full(21, 0.01), Settings()))) == 1


def test_assign_order_names_and_gaps():
    cfg = Settings()
    regions = [(0, 3 * SR), (3 * SR + 1600, 6 * SR), (8 * SR, 10 * SR)]
    wins = windows(regions, cfg)
    e, _ = voices([1, 1])
    lab = np.array([0 if a < 8 * SR else 1 for a, _ in wins])
    segs = assign(10 * SR, regions, wins, e[lab], lab, cfg)
    assert segs == [(0.0, 6.0, "SPEAKER_00"), (8.0, 10.0, "SPEAKER_01")]


def test_bad_settings():
    for kw in ({"hop_s": 0}, {"hop_s": 2}, {"threshold": 0}):
        with pytest.raises(ValueError):
            Settings(**kw)


# --------------------------------------------------------------------------- real models


@pytest.fixture(scope="module")
def dia():
    pytest.importorskip("silero_vad")
    from research.models.speaker.ecapa import default_model_dir

    if not (default_model_dir() / "example1.wav").exists():
        pytest.skip("run scripts/fetch_ecapa.py")
    return Diarizer()


def test_two_real_speakers_and_silence(dia):
    from research.models.speaker.ecapa import default_model_dir
    from research.preprocessing.audio_io import load_audio

    a, b = (load_audio(default_model_dir() / f, target_sr=SR, mono=True).waveform[0]
            for f in ("example1.wav", "example2.flac"))  # fmt: skip
    gap = np.zeros(SR // 2, np.float32)
    x = np.concatenate([a, gap, b, gap, a])
    ends = np.cumsum([len(a), len(gap), len(b), len(gap), len(a)]) / SR
    ref = [(0, ends[0], "A"), (ends[1], ends[2], "B"), (ends[3], ends[4], "A")]
    segs = dia(x, SR, num_speakers=2)
    r = der(ref, segs, len(x) / SR, collar=0.25)
    assert r["confusion_s"] < 0.1 and r["speakers_found"] == 2
    assert segs == dia(x, SR, num_speakers=2)
    assert dia(np.zeros(3 * SR, np.float32), SR) == []
    with pytest.raises(ValueError):
        dia(x, SR, num_speakers=0)


def test_reaches_the_pipeline_by_name():
    from research.diarization.diarizer import diarize
    from research.enhancement.config import load_config
    from research.enhancement.downstream import load_diarizer

    assert load_diarizer(load_config()["diarizer"]) is diarize


def test_timeline_has_one_row_per_speaker():
    from research.enhancement.plots import timeline

    segs = [{"start_s": a, "end_s": b, "speaker": k} for a, b, k in [*REF, (20.0, 21.0, "a")]]
    ax = timeline(segs, 25).axes[0]
    assert [t.get_text() for t in ax.get_yticklabels()] == ["a", "b"]
    assert ax.get_xlim() == (0, 25)


def test_rttm_lines(tmp_path):
    from scripts.diarize import rttm

    assert rttm("call 1", [(0.5, 2.0, "SPEAKER_00")]) == (
        "SPEAKER call_1 1 0.500 1.500 <NA> <NA> SPEAKER_00 <NA> <NA>\n"
    )
