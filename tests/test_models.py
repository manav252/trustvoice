"""Tests for the pretrained-model wrappers and evaluation metrics.

Model tests run only when the pinned official code and weights have been fetched
(scripts/fetch_aasist.sh, scripts/fetch_rawnet2.sh, scripts/fetch_ecapa.py); otherwise they skip.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from research.evaluation.metrics import compute_eer, latency_summary
from research.models.antispoofing import aasist, rawnet2
from research.models.speaker import ecapa

# ---------------------------------------------------------------- metrics (no models needed)


def test_eer_perfect_separation_is_zero():
    eer, _ = compute_eer(np.array([2.0, 3.0]), np.array([-1.0, 0.0, 1.0]))
    assert eer == 0.0


def test_eer_reversed_scores_is_one():
    eer, _ = compute_eer(np.array([-1.0, -2.0]), np.array([1.0, 2.0]))
    assert eer == 1.0


def test_eer_known_overlap():
    # one bona fide below one spoof out of 4 each -> FRR = FAR = 25 % at the crossing
    bona = np.array([0.1, 0.6, 0.7, 0.8])
    spoof = np.array([0.0, 0.05, 0.2, 0.3])
    eer, _ = compute_eer(bona, spoof)
    assert eer == pytest.approx(0.25)


def test_eer_needs_both_classes():
    with pytest.raises(ValueError):
        compute_eer(np.array([]), np.array([1.0]))


def test_latency_summary_fields():
    s = latency_summary([0.001, 0.002, 0.003])
    assert s["n"] == 3 and s["p50_ms"] == 2.0 and s["max_ms"] == 3.0


# ---------------------------------------------------------------- speaker scoring helpers


def test_cosine_and_speaker_model():
    a = np.array([1.0, 0.0])
    assert ecapa.cosine(a, a) == pytest.approx(1.0)
    assert ecapa.cosine(a, np.array([0.0, 2.0])) == pytest.approx(0.0)
    assert ecapa.cosine(a, -a) == pytest.approx(-1.0)
    # speaker model normalises before averaging, so magnitude does not weight enrollments
    m = ecapa.speaker_model(np.array([[10.0, 0.0], [0.0, 1.0]]))
    assert m == pytest.approx([0.5, 0.5])


# ---------------------------------------------------------------- official models (if fetched)


def _have_aasist() -> bool:
    return (aasist.DEFAULT_REPO_DIR / "models" / "AASIST.py").exists()


def _have_rawnet2() -> bool:
    return (rawnet2.DEFAULT_REPO_DIR / rawnet2.SUBDIR / "model.py").exists() and (
        rawnet2.default_weights_path().exists()
    )


def _have_ecapa() -> bool:
    return (ecapa.default_model_dir() / "hyperparams.yaml").exists()


@pytest.mark.skipif(not _have_aasist(), reason="run scripts/fetch_aasist.sh")
def test_aasist_loads_and_scores():
    m = aasist.OfficialAASIST("AASIST")
    assert m.num_params == 297_866
    torch.manual_seed(0)
    s = m.score_batch(0.05 * torch.randn(2, aasist.NB_SAMP))
    assert s.shape == (2,) and np.isfinite(s).all()


@pytest.mark.skipif(not _have_rawnet2(), reason="run scripts/fetch_rawnet2.sh")
def test_rawnet2_loads_scores_and_pads():
    m = rawnet2.OfficialRawNet2()
    assert m.num_params == 17_621_410
    # official pad: tile short input, cut long input
    short = np.arange(10, dtype=np.float64)
    p = m.pad(short)
    assert p.shape == (rawnet2.NB_SAMP,) and p[10] == 0 and p[19] == 9
    assert m.pad(np.zeros(70_000)).shape == (rawnet2.NB_SAMP,)
    torch.manual_seed(0)
    s = m.score_batch(0.05 * torch.randn(2, rawnet2.NB_SAMP))
    # LogSoftmax output: log-probabilities
    assert s.shape == (2,) and (s <= 0).all()


@pytest.mark.skipif(not _have_ecapa(), reason="run scripts/fetch_ecapa.py")
def test_ecapa_embedding_shape_and_input_checks():
    enc = ecapa.ECAPASpeakerEncoder()
    rng = np.random.default_rng(0)
    e = enc.embed(0.05 * rng.standard_normal(16000), 16000)
    assert e.shape == (192,) and e.dtype == np.float32
    with pytest.raises(ValueError):
        enc.embed(np.zeros(8000), 8000)
    with pytest.raises(ValueError):
        enc.embed(np.zeros((2, 16000)), 16000)


def _have_aasist5() -> bool:
    return (aasist._EXTERNAL / "asvspoof5" / "Baseline-AASIST" / "models" / "AASIST.py").exists()


@pytest.mark.skipif(not _have_aasist5(), reason="run scripts/fetch_aasist.sh")
def test_load_finetuned_weights(tmp_path):
    torch.set_num_threads(2)
    official = aasist.OfficialAASIST("AASIST-ASVspoof5")
    x = torch.from_numpy(
        np.stack([official.pad(0.05 * np.random.default_rng(i).standard_normal(48000))
                  for i in range(2)]).astype(np.float32)
    )  # fmt: skip
    ref = official.score_batch(x)

    same = tmp_path / "same.pt"
    torch.save(official.model.state_dict(), same)
    m = aasist.OfficialAASIST("AASIST-ASVspoof5")
    digest = m.load_finetuned(same)
    assert m.init_weights_sha256 == aasist.WEIGHTS_SHA256["best.pth"] != digest
    np.testing.assert_allclose(m.score_batch(x), ref, atol=1e-5)

    state = official.model.state_dict()
    k = next(k for k, v in state.items() if v.dtype.is_floating_point and v.numel() > 100)
    state[k] = state[k] + 0.1
    changed = tmp_path / "changed.pt"
    torch.save(state, changed)
    m.load_finetuned(changed)
    assert np.abs(m.score_batch(x) - ref).max() > 1e-3


def test_w2v2_aasist_pad_matches_source_eval_padding():
    from research.models.antispoofing import w2v2_aasist as w

    long = np.arange(70000, dtype=np.float64)
    assert np.array_equal(w.pad(long), long[: w.NB_SAMP])  # first samples, no random crop
    short = np.arange(3, dtype=np.float64)
    p = w.pad(short)
    assert p.shape == (w.NB_SAMP,) and np.array_equal(p[:6], [0, 1, 2, 0, 1, 2])  # tiled


def test_w2v2_aasist_missing_model_says_how_to_fetch(tmp_path):
    pytest.importorskip("onnxruntime")
    from research.models.antispoofing import w2v2_aasist as w

    with pytest.raises(FileNotFoundError, match="fetch_w2v2_aasist.py"):
        w.W2V2AASIST(tmp_path)


def _have_w2v2_and_la() -> bool:
    from research.models.antispoofing import w2v2_aasist as w
    from research.paths import data_root

    la = data_root() / "ASVspoof2019/LA/ASVspoof2019_LA_eval/flac/LA_E_5849185.flac"
    return (w.default_model_dir() / w.ONNX_FILE).exists() and la.exists()


@pytest.mark.skipif(not _have_w2v2_and_la(), reason="run scripts/fetch_w2v2_aasist.py")
def test_w2v2_aasist_reproduces_published_pytorch_score():
    import soundfile as sf

    from research.models.antispoofing import w2v2_aasist as w
    from research.paths import data_root

    x, _ = sf.read(data_root() / "ASVspoof2019/LA/ASVspoof2019_LA_eval/flac/LA_E_5849185.flac")
    cm = w.W2V2AASIST(threads=2)
    # published by the mirror (.eval_results/.../ASVspoof2019_LA/scores.txt): 6.240396
    assert cm.score_batch(cm.pad(x)[None].astype(np.float32))[0] == pytest.approx(
        6.240396, abs=0.01
    )
