"""Held-out verdict metrics on hand-checked inputs and against committed results."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pytest

from research.evaluation.verdict_metrics import balanced_ece, verdict_report

ROOT = Path(__file__).resolve().parents[1]


def test_rates_by_hand():
    keys = ["bonafide"] * 4 + ["spoof"] * 4
    v = ["likely genuine", "inconclusive", "inconclusive", "likely synthetic",
         "likely genuine", "inconclusive", "likely synthetic", "likely synthetic"]  # fmt: skip
    r = verdict_report(keys, v, clusters=list(range(8)), n_boot=0)["rates"]
    assert r == {
        "false_acceptance_pct": 25.0, "detected_pct": 50.0, "spoof_inconclusive_pct": 25.0,
        "false_alarm_pct": 25.0, "not_accepted_pct": 75.0, "bonafide_inconclusive_pct": 50.0,
        "coverage_pct": 62.5,
    }  # fmt: skip
    # vote names are accepted too
    r2 = verdict_report(keys, [x.replace("likely ", "") for x in v], list(range(8)), n_boot=0)
    assert r2["rates"] == r


def test_bad_inputs():
    with pytest.raises(ValueError):
        verdict_report(["bonafide"], ["maybe"], [0], n_boot=0)
    with pytest.raises(ValueError):
        verdict_report(["human"], ["inconclusive"], [0], n_boot=0)
    with pytest.raises(ValueError):
        verdict_report(["spoof", "spoof"], ["inconclusive"], [0, 1], n_boot=0)


def test_balanced_ece():
    y = np.array([True] * 100 + [False] * 900)
    assert balanced_ece(np.zeros(1000), y) == pytest.approx(0.0)  # p = 0.5, balanced mix 0.5
    assert balanced_ece(np.full(1000, 50.0), y) == pytest.approx(0.5, abs=1e-6)
    # perfectly separated and confident: near zero, regardless of the 1:9 class mix
    assert balanced_ece(np.where(y, 30.0, -30.0), y) == pytest.approx(0.0, abs=1e-9)


def test_matches_committed_dev_report_verdict_shares():
    """Same verdict shares and minDCF as the committed calibration probe (aasist5, dev_report)."""
    sys.path.insert(0, str(ROOT / "scripts"))
    import calibrate_fuse as cf

    from research.inference.analyze import load_calibration

    proto = Path(os.environ.get("TRUSTVOICE_DATA_ROOT", "/nonexistent")) / "ASVspoof5/protocols"
    if not proto.exists():
        pytest.skip("needs TRUSTVOICE_DATA_ROOT with ASVspoof 5 protocols")
    cal = load_calibration("aasist5")
    spk, part = cf.track1_speakers(proto), cf.speaker_part(cf.SPLIT)
    sc = cf.read_cm(ROOT / "experiments/baseline/aasist_asvspoof5_pretrained/"
                    "asvspoof5_dev_level_subset10/scores.txt")  # fmt: skip
    ids = [u for u in sc if part.get(spk[u]) == "dev_report"]
    llr = np.array([cal.llr(sc[u][1]) for u in ids])
    r = verdict_report([sc[u][0] for u in ids], [cal.vote(x) for x in llr],
                       [spk[u] for u in ids], llr=llr, n_boot=0)  # fmt: skip
    assert r["verdict_pct"]["bonafide"]["likely synthetic"] == 3.36
    assert r["verdict_pct"]["spoof"]["likely synthetic"] == 77.41
    assert r["rates"]["false_acceptance_pct"] == 4.87
    assert r["calibration"]["min_dcf"] == pytest.approx(0.2813, abs=1e-4)
    assert r["calibration"]["act_dcf"] == pytest.approx(0.2845, abs=1e-4)
