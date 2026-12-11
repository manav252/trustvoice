"""T7 real-world set: manifest validation and scoring without audio names in the output."""

from __future__ import annotations

import csv
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import score_realworld as sr  # noqa: E402

from research.evaluation import asvspoof5_metrics as a5  # noqa: E402

ROW = {
    "file": "a.wav", "participant": "P01", "label": "bonafide", "channel": "phone_call",
    "device": "android_phone", "language": "en", "generator": "", "consent_id": "C001",
}  # fmt: skip


def _set(tmp_path, rows):
    with (tmp_path / "manifest.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=sr.COLUMNS)
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        (tmp_path / r["file"]).write_bytes(r["file"].encode())
    return tmp_path


def test_valid_manifest_reads(tmp_path):
    rows = [ROW, {**ROW, "file": "b.wav", "label": "spoof", "generator": "xtts-v2"}]
    assert len(sr.read_manifest(_set(tmp_path, rows))) == 2


@pytest.mark.parametrize(
    "change, message",
    [
        ({"consent_id": ""}, "consent"),
        ({"participant": "Jane Doe"}, "pseudonymous"),
        ({"participant": "a@b.com"}, "pseudonymous"),
        ({"label": "real"}, "label"),
        ({"label": "spoof"}, "generator"),
        ({"generator": "xtts"}, "generator"),
        ({"channel": ""}, "channel"),
    ],
)
def test_bad_rows_are_refused(tmp_path, change, message):
    with pytest.raises(ValueError, match=message):
        sr.read_manifest(_set(tmp_path, [{**ROW, **change}]))


def test_missing_file_and_duplicates_are_refused(tmp_path):
    d = _set(tmp_path, [ROW])
    (d / "a.wav").unlink()
    with pytest.raises(ValueError, match="not found"):
        sr.read_manifest(d)
    d = _set(tmp_path, [ROW, ROW])
    with pytest.raises(ValueError, match="twice"):
        sr.read_manifest(d)


def test_scores_carry_no_file_names_and_report_per_channel(tmp_path, monkeypatch):
    monkeypatch.setattr(sr, "readable", lambda path, workdir: (path, False))
    rows = [
        {**ROW, "file": f"{p}_{i}.wav", "participant": p, "channel": ch, "label": lab,
         "generator": "" if lab == "bonafide" else "tts-x"}
        for p in ("P01", "P02", "P03")
        for i, (ch, lab) in enumerate([("phone_call", "bonafide"), ("direct", "bonafide"),
                                       ("phone_call", "spoof"), ("direct", "spoof")])
    ]  # fmt: skip
    d = _set(tmp_path, rows)

    class Fake:
        def analyze(self, path):
            spoof = "_2" in path.name or "_3" in path.name
            det = SimpleNamespace(file_score=1.0 if spoof else 9.0, file_llr=-3.0 if spoof else 2.0)
            return SimpleNamespace(
                detectors=[det], duration_s=4.0,
                verdict="likely synthetic" if spoof else "inconclusive",
                channel={"band": "wideband", "high_band_db": -20.0},
            )  # fmt: skip

    clips = sr.score_rows(sr.read_manifest(d), d, Fake())
    assert not any(r["file"] in str(c) for c in clips for r in rows)
    if not a5.PACKAGE_DIR.exists():
        pytest.skip("the report uses the official metrics; run scripts/fetch_aasist.sh")
    rep = sr.report(clips, n_boot=50)
    assert rep["overall"]["n"] == {"bonafide": 6, "spoof": 6, "clusters": 3}
    assert rep["overall"]["rates"]["detected_pct"] == 100.0
    assert rep["overall"]["rates"]["false_alarm_pct"] == 0.0
    assert set(rep["per_channel"]) == {"direct", "phone_call"}


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg")
def test_m4a_is_decoded_with_ffmpeg_and_wav_is_read_directly(tmp_path):
    import numpy as np
    import soundfile as sf

    wav = tmp_path / "a.wav"
    sf.write(wav, 0.1 * np.sin(np.arange(16000) / 5), 16000)
    m4a = tmp_path / "a.m4a"
    subprocess.run(["ffmpeg", "-loglevel", "error", "-i", str(wav), str(m4a)], check=True)
    work = tmp_path / "work"
    work.mkdir()
    assert sr.readable(wav, work) == (wav, False)
    out, decoded = sr.readable(m4a, work)
    assert decoded and sf.info(out).samplerate == 16000
    (tmp_path / "bad.m4a").write_bytes(b"not audio")
    with pytest.raises(ValueError, match="not a readable"):
        sr.readable(tmp_path / "bad.m4a", work)
