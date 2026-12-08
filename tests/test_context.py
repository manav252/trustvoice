import numpy as np

from research.inference.context import load_reference, recording_context

SR = 16000


def _speech_like(seconds: float, amp: float) -> np.ndarray:
    rng = np.random.default_rng(0)
    t = np.arange(int(seconds * SR)) / SR
    env = (np.sin(2 * np.pi * 3 * t) > -0.3).astype(float)  # bursts with short pauses
    return amp * env * rng.standard_normal(t.size)


def test_reference_is_committed_and_well_formed():
    ref = load_reference()
    assert ref is not None
    for d in ref["features"].values():
        assert len(d["edges"]) == len(d["real"]) + 1 == len(d["fake"]) + 1
        assert abs(sum(d["real"]) - 1) < 1e-3 and abs(sum(d["fake"]) - 1) < 1e-3
        assert d["real_range"][0] <= d["real_range"][1]


def test_typical_clip_in_range_and_quiet_clip_flagged():
    ref = load_reference()
    typical = recording_context(_speech_like(6.0, 0.1), SR, ref)
    pos = {f["key"]: f["position"] for f in typical["features"]}
    assert pos["duration_s"] == "in_range"
    quiet = recording_context(_speech_like(6.0, 0.003), SR, ref)
    f = {f["key"]: f for f in quiet["features"]}["lufs"]
    assert f["position"] == "below" and f["value"] < f["real_range"][0]


def test_silence_gives_unknown_loudness_and_no_reference_gives_none():
    ref = load_reference()
    c = recording_context(np.zeros(3 * SR), SR, ref)
    assert {f["key"]: f["position"] for f in c["features"]}["lufs"] == "unknown"
    assert recording_context(np.zeros(SR), SR, None) is None
