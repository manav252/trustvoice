"""Tests for the ASVspoof 5 protocol parser and the metadata schema."""

import os
from pathlib import Path

import pytest

from research.datasets import asvspoof5
from research.datasets.asvspoof5 import ProtocolError, parse_track1_line
from research.datasets.manifest import read_manifest, summarize, write_manifest
from research.datasets.schema import MetadataRecord, SchemaError, overlap_between_splits

FIX = Path(__file__).parent / "fixtures" / "asvspoof5"


# ---------------- track 1 parsing ----------------


def test_train_spoof_line():
    r = parse_track1_line("T_9001 T_9000000001 F - - - AC3 A05 spoof -", "train")
    assert r.sample_id == "asvspoof5:T_9000000001"
    assert r.audio_path == "flac_T/T_9000000001.flac"
    assert (r.label, r.generator_id, r.speaker_id) == ("spoof", "A05", "T_9001")
    assert r.attack_type is None  # never inferred
    assert r.codec is None  # train supplies no codec info
    assert r.sample_rate == 16000 and r.channel_count is None and r.language is None
    assert r.extra == {"gender": "F", "attack_tag": "AC3"}


def test_bonafide_line_has_no_generator():
    r = parse_track1_line("D_9102 D_9000000002 F - - - - bonafide bonafide -", "dev")
    assert r.label == "bonafide" and r.generator_id is None
    assert "attack_tag" not in r.extra


def test_eval_codec_mapping_uses_config_and_zero_padding():
    names = asvspoof5.load_codec_names(FIX / "ASVspoof5.codec.config.csv")
    assert names[("C11", "4")] == "RN8P_bluetooth"  # trailing space stripped
    r = parse_track1_line(
        "E_9201 E_9000000002 F C05 2 E_9000000001 - bonafide bonafide -", "eval", names
    )
    assert r.codec == "mp3_wb@q2"
    assert r.extra["codec_seed"] == "E_9000000001"
    unknown = parse_track1_line(
        "E_9201 E_9000000002 F C03 1 E_9000000001 - bonafide bonafide -", "eval", names
    )
    assert unknown.codec == "C3@q1"  # falls back to the raw id, never invents a name


def test_eval_uncoded_is_explicit_none_codec():
    r = parse_track1_line("E_9201 E_9000000001 F - 0 - - bonafide bonafide -", "eval")
    assert r.codec == "none"


@pytest.mark.parametrize(
    "line,split",
    [
        ("T_9001 T_9000000001 F - - - AC3 A05 spoof", "train"),  # 9 columns
        ("T_9001 T_9000000001 F - - - AC3 A05 fake -", "train"),  # bad key
        ("T_9001 T_9000000001 F - - - AC3 bonafide spoof -", "train"),  # key/label clash
        ("T_9001 T_9000000001 F - - - - A05 spoof -", "train"),  # spoof without attack tag
        ("D_9001 D_9000000001 F - - - AC3 A05 spoof -", "train"),  # wrong split prefix
        ("T_9001 T_9000000001 X - - - AC3 A05 spoof -", "train"),  # bad gender
        ("E_9201 E_9000000001 F - 3 - - bonafide bonafide -", "eval"),  # uncoded with q!=0
        ("T_9001 T_9000000001 F - 2 - AC3 A05 spoof -", "train"),  # train with codec_q
    ],
)
def test_malformed_lines_rejected(line, split):
    with pytest.raises(ProtocolError):
        parse_track1_line(line, split)


def test_iter_track1_reports_line_number(tmp_path):
    (tmp_path / "ASVspoof5.train.tsv").write_text(
        "T_9001 T_9000000001 F - - - AC3 A05 spoof -\nT_9001 broken\n"
    )
    with pytest.raises(ProtocolError, match=r"ASVspoof5.train.tsv:2"):
        list(asvspoof5.iter_track1(tmp_path, "train"))


# ---------------- track 2 ----------------


def test_enrollment_and_trials():
    enroll = list(asvspoof5.iter_enrollment(FIX, "dev"))
    assert [len(e.audio_paths) for e in enroll] == [3, 1]
    assert enroll[0].audio_paths[0] == "flac_D/D_A9000000001.flac"
    trials = list(asvspoof5.iter_trials(FIX, "dev"))
    assert [t.asv_key for t in trials] == ["target", "nontarget", "spoof"]
    assert trials[2].sample_id == "asvspoof5:D_9000000001"
    with pytest.raises(ValueError):
        list(asvspoof5.iter_enrollment(FIX, "train"))


# ---------------- schema ----------------


def _rec(**kw):
    base = dict(
        sample_id="x:1",
        audio_path="a/1.flac",
        language=None,
        speaker_id="s1",
        source_speaker_id=None,
        label="spoof",
        attack_type=None,
        generator_id="A01",
        sample_rate=16000,
        codec=None,
        channel_count=None,
        noise_condition=None,
        split="train",
        license="test",
    )
    base.update(kw)
    return MetadataRecord(**base)


@pytest.mark.parametrize(
    "kw",
    [
        dict(sample_id="no-dataset-prefix"),
        dict(audio_path="/abs/path.flac"),
        dict(label="fake"),
        dict(split="test"),
        dict(label="bonafide"),  # bona fide with generator_id
        dict(generator_id=None),  # spoof without generator
        dict(sample_rate=0),
        dict(license=""),
    ],
)
def test_schema_rejects_invalid(kw):
    with pytest.raises(SchemaError):
        _rec(**kw)


def test_overlap_detects_leakage():
    recs = [_rec(sample_id="x:1"), _rec(sample_id="x:2", split="eval")]
    ov = overlap_between_splits(recs, "speaker_id")
    assert ov[("eval", "train")] == {"s1"}


# ---------------- manifest round trip + summary ----------------


def test_manifest_round_trip_and_summary(tmp_path):
    recs = [r for s in ("train", "dev", "eval") for r in asvspoof5.iter_track1(FIX, s)]
    path = tmp_path / "m.csv"
    assert write_manifest(recs, path) == len(recs) == 9
    assert list(read_manifest(path)) == recs
    s = summarize(recs)
    assert s["splits"]["eval"]["codec"] == {
        "RN8P_bluetooth@q4": 1,
        "mp3_wb@q2": 1,
        "none": 2,
    }
    assert all(v == 0 for v in s["speaker_overlap"].values())
    assert s["generator_overlap"]["eval|train"] == []


def test_manifest_rejects_duplicates(tmp_path):
    r = _rec()
    with pytest.raises(ValueError, match="duplicate"):
        write_manifest([r, r], tmp_path / "m.csv")


# ---------------- real protocols (only when available locally) ----------------

REAL = os.environ.get("TRUSTVOICE_ASVSPOOF5_PROTOCOLS")


@pytest.mark.skipif(not REAL, reason="set TRUSTVOICE_ASVSPOOF5_PROTOCOLS to run")
@pytest.mark.parametrize("split", ["train", "dev", "eval"])
def test_real_protocol_counts(split):
    n = sum(1 for _ in asvspoof5.iter_track1(REAL, split))
    assert n == asvspoof5.EXPECTED_ROWS[split]
