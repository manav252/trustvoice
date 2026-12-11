"""Temporal aggregation methods (scripts/temporal_eval.py) on hand-checked inputs."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import temporal_eval as te  # noqa: E402

LLR = np.array([[1.0, 3.0, -2.0, 4.0]])


@pytest.mark.parametrize(
    "method,p,expected",
    [
        ("single", None, [1.0, 3.0, -2.0, 4.0]),
        ("cumulative_median", None, [1.0, 2.0, 1.0, 2.0]),
        ("cumulative_mean", None, [1.0, 2.0, 2 / 3, 1.5]),
        ("moving_average", 2, [1.0, 2.0, 0.5, 1.0]),
        ("ema", 0.5, [1.0, 2.0, 0.0, 2.0]),
        ("leaky_sum", 0.5, [1.0, 3.5, -0.25, 3.875]),
    ],
)
def test_statistics_use_only_past_windows(method, p, expected):
    np.testing.assert_allclose(te.statistic(method, p, LLR, LLR)[0], expected)
    # causality: changing a later window never changes earlier statistics
    later = LLR.copy()
    later[0, 3] = -100.0
    np.testing.assert_allclose(te.statistic(method, p, later, later)[0, :3], expected[:3])


def test_thresholds_and_verdicts():
    bona = np.linspace(-1, 9, 101)
    spoof = np.linspace(-9, 1, 101)
    hi, lo = te.thresholds(bona, spoof)
    assert hi == pytest.approx(0.5) and lo == pytest.approx(-0.5)
    v = te.verdicts(np.array([[1.0, 0.0, -1.0]]), hi, lo)
    assert v.tolist() == [["genuine", "inconclusive", "synthetic"]]


def test_first_time_and_report_switch_latency():
    ends = np.array([4.04, 6.04, 8.04, 10.04, 12.04, 14.04])
    m = np.array([[False, False, True, True, False, False], [False] * 6])
    t = te.first_time(m, ends)
    assert t[0] == pytest.approx(8.04) and np.isnan(t[1])
    v = np.array([["genuine", "genuine", "genuine", "inconclusive", "synthetic", "synthetic"]],
                 dtype=object)  # fmt: skip
    rows = [{"kind": "switch", "attack": "A11"}]
    r = te.report(v, rows, ends, 10.0)["switch"]
    assert r["detected_by_20s_pct"] == 100.0
    assert r["latency_after_switch"]["p50_s"] == pytest.approx(2.04)
    assert r["false_synthetic_before_switch_pct"] == 0.0


def test_report_without_genuine_streams_is_valid_json():
    import json

    ends = np.array([4.04, 6.04])
    v = np.array([["synthetic", "synthetic"]], dtype=object)
    r = te.report(v, [{"kind": "spoof", "attack": "A11"}], ends, 10.0)
    assert r["bonafide"]["n_streams"] == 0
    assert r["bonafide"]["final_20s"]["genuine"] is None
    assert r["bonafide"]["flips_per_stream_mean"] is None
    json.dumps(r, allow_nan=False)
