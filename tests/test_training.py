"""Fine-tuning loop: runs, checkpoints, and resumes to the same state (synthetic audio, CPU)."""

from __future__ import annotations

import json
import shutil

import numpy as np
import pytest
import soundfile as sf
import torch

from research.models.antispoofing import aasist
from research.training import finetune_cm

pytestmark = pytest.mark.skipif(
    not (aasist._EXTERNAL / "asvspoof5" / "Baseline-AASIST" / "models" / "AASIST.py").exists(),
    reason="run scripts/fetch_aasist.sh first",
)


def _fake_corpus(tmp_path, n=16):
    audio = tmp_path / "flac"
    audio.mkdir()
    rng = np.random.default_rng(0)
    lines = []
    for i in range(n):
        utt, spk = f"X_{i:04d}", f"S_{i % 4}"
        key, attack = ("bonafide", "-") if i % 2 else ("spoof", "A01")
        sf.write(audio / f"{utt}.flac", 0.05 * rng.standard_normal(16000 * 3), 16000)
        lines.append(f"{spk} {utt} F - - - - {attack} {key} -")
    proto = tmp_path / "proto.tsv"
    proto.write_text("\n".join(lines) + "\n")
    split = tmp_path / "split.json"
    split.write_text(
        json.dumps({"parts": {"dev_calibration": {"speakers": ["S_0", "S_1", "S_2", "S_3"]}}})
    )
    return audio, proto, split


def _args(tmp_path, audio, proto, split, steps):
    return [
        "--train-audio-dir", str(audio), "--train-protocol", str(proto),
        "--dev-audio-dir", str(audio), "--dev-protocol", str(proto), "--split", str(split),
        "--out-dir", str(tmp_path / "run"), "--batch-size", "4", "--epochs", "2",
        "--max-steps", str(steps), "--val-fraction", "1.0", "--val-every", "3",
        "--ckpt-every", "1", "--num-workers", "0", "--device", "cpu",
    ]  # fmt: skip


def test_train_checkpoint_resume(tmp_path):
    torch.set_num_threads(2)
    audio, proto, split = _fake_corpus(tmp_path)
    args = _args(tmp_path, audio, proto, split, steps=5)
    finetune_cm.main(args + ["--time-budget-h", "1e-9"])  # an interrupted session
    run = tmp_path / "run"
    ck = torch.load(run / "last.pt", weights_only=False)
    assert ck["state"]["step"] == 1 and ck["state"]["epoch"] == 0 and ck["state"]["total"] == 5
    info = json.loads((run / "run_info.json").read_text())
    assert (
        info["n_train"] == 16 and info["n_train_bonafide"] == 8 and info["augment"] == "telephony"
    )

    # the same command again continues into epoch 1 (4 steps per epoch). Validation runs on the
    # starting checkpoint, when time runs out, every 3 steps and at the end
    finetune_cm.main(args)
    ck = torch.load(run / "last.pt", weights_only=False)
    assert ck["state"]["step"] == 5 and ck["state"]["epoch"] == 1
    recs = [json.loads(x) for x in (run / "metrics.jsonl").read_text().splitlines()]
    vals = [r["val"] for r in recs if "val" in r]
    assert [v["step"] for v in vals] == [0, 1, 3, 5] and (run / "best.pt").exists()
    assert {"clean", "telephony"} <= set(vals[0]) and recs[-1]["done"] is True

    # a resumed run keeps its checkpoint's schedule even if the arguments change
    finetune_cm.main(_args(tmp_path, audio, proto, split, steps=8))
    assert torch.load(run / "last.pt", weights_only=False)["state"]["step"] == 5


def test_time_budget_stops_cleanly_and_resume_from_other_folder(tmp_path):
    torch.set_num_threads(2)
    audio, proto, split = _fake_corpus(tmp_path)
    args = _args(tmp_path, audio, proto, split, steps=5)
    finetune_cm.main(args + ["--time-budget-h", "1e-9"])  # stops after the first step
    run = tmp_path / "run"
    recs = [json.loads(x) for x in (run / "metrics.jsonl").read_text().splitlines()]
    assert recs[-1]["stopped"] == "time budget" and recs[-1]["step"] == 1
    assert [r["val"]["step"] for r in recs if "val" in r] == [0, 1]
    assert torch.load(run / "last.pt", weights_only=False)["state"]["step"] == 1

    # a new session: empty out-dir, checkpoint copied in from the earlier session's folder
    args2 = [a if a != str(run) else str(tmp_path / "run2") for a in args]
    finetune_cm.main(args2 + ["--resume-from", str(run)])
    ck = torch.load(tmp_path / "run2" / "last.pt", weights_only=False)
    assert ck["state"]["step"] == 5


def test_pad_random_and_augment_are_bounded():
    import random

    rng = random.Random(0)
    x = np.linspace(-1, 1, 1000)
    assert finetune_cm.pad_random(x, 64600, rng).shape == (64600,)
    y = finetune_cm.augment(0.5 * np.sin(np.arange(48000) / 10), rng, 1.0, 1.0)
    assert y.shape == (48000,) and np.abs(y).max() <= 1.0


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg")
def test_codec_augment_uses_only_training_codecs_and_keeps_shape(monkeypatch):
    import random

    from research.preprocessing import codecs

    used = []
    real = codecs.codec_roundtrip
    monkeypatch.setattr(
        codecs, "codec_roundtrip", lambda x, sr, c: used.append(c) or real(x, sr, c)
    )
    finetune_cm.check_codecs()
    used.clear()
    rng = random.Random(0)
    x = 0.5 * np.sin(np.arange(64600) / 10)
    for _ in range(40):
        y = finetune_cm.augment_codecs(x, rng)
        assert y.shape == (64600,) and np.abs(y).max() <= 1.0
    assert used and set(used) <= {"gsm_fr", "g722"}
    assert not any(c.startswith("opus") for c in finetune_cm.TRAIN_CODECS)


def _fake_la2019(tmp_path, n=8, prefix="LA_T"):
    audio = tmp_path / f"{prefix}_flac"
    audio.mkdir()
    rng = np.random.default_rng(1)
    lines = []
    for i in range(n):
        utt = f"{prefix}_{i:07d}"
        attack, key = ("-", "bonafide") if i % 4 == 0 else (f"A0{1 + i % 6}", "spoof")
        sf.write(audio / f"{utt}.flac", 0.05 * rng.standard_normal(16000 * 2), 16000)
        lines.append(f"LA_00{i % 3} {utt} - {attack} {key}")
    proto = tmp_path / f"{prefix}.txt"
    proto.write_text("\n".join(lines) + "\n")
    return audio, proto


def test_read_protocol_la2019(tmp_path):
    p = tmp_path / "p.txt"
    p.write_text("LA_0079 LA_T_1138215 - - bonafide\nLA_0079 LA_T_1000137 - A04 spoof\n")
    assert finetune_cm.read_protocol_la2019(p) == [
        ("LA_T_1138215", "LA_0079", "bonafide", "bonafide"),
        ("LA_T_1000137", "LA_0079", "A04", "spoof"),
    ]
    p.write_text("LA_0079 LA_T_1 - A04 bonafide\n")
    with pytest.raises(ValueError):
        finetune_cm.read_protocol_la2019(p)


def test_second_corpus_mixes_in_and_leaves_default_hash_unchanged(tmp_path):
    torch.set_num_threads(2)
    audio, proto, split = _fake_corpus(tmp_path)
    base = _args(tmp_path, audio, proto, split, steps=1)
    finetune_cm.main(base)
    plain = json.loads((tmp_path / "run" / "run_info.json").read_text())
    # the default hash is the hash of the ASVspoof 5 utterance ids alone, as before
    assert plain["train_ids_sha256"] == finetune_cm.list_sha256(f"X_{i:04d}" for i in range(16))
    assert "n_train_la2019" not in plain

    la_audio, la_proto = _fake_la2019(tmp_path)
    dv_audio, dv_proto = _fake_la2019(tmp_path, prefix="LA_D")
    out2 = str(tmp_path / "run2")
    args = [a if a != str(tmp_path / "run") else out2 for a in base] + [
        "--train2019-audio-dir", str(la_audio), "--train2019-protocol", str(la_proto),
        "--dev2019-audio-dir", str(dv_audio), "--dev2019-protocol", str(dv_proto),
        "--val-conditions", "clean,la2019_dev",
    ]  # fmt: skip
    finetune_cm.main(args)
    info = json.loads((tmp_path / "run2" / "run_info.json").read_text())
    assert info["n_train"] == 24 and info["n_train_asvspoof5"] == 16
    assert info["n_train_la2019"] == 8 and info["n_train_la2019_bonafide"] == 2
    assert info["n_train_bonafide"] == 8 + 2 and info["n_val_la2019"] == 8
    assert info["train_ids_sha256"] != plain["train_ids_sha256"]
    recs = [json.loads(x) for x in (tmp_path / "run2" / "metrics.jsonl").read_text().splitlines()]
    v0 = next(r["val"] for r in recs if "val" in r)
    assert set(v0) >= {"clean", "la2019_dev"} and "telephony" not in v0
    mean = (v0["clean"]["min_dcf"] + v0["la2019_dev"]["min_dcf"]) / 2
    assert v0["min_dcf"] == pytest.approx(mean, abs=1e-4)

    with pytest.raises(SystemExit):  # audio dir without protocol
        finetune_cm.main(base + ["--train2019-audio-dir", str(la_audio)])


def test_clean_eer_guard_never_keeps_a_checkpoint_worse_on_clean(tmp_path, monkeypatch):
    """Lower mean minDCF but worse clean EER than the start (run 1) is not kept as best."""
    torch.set_num_threads(2)
    audio, proto, split = _fake_corpus(tmp_path)
    seq = iter([
        {"min_dcf": 0.43, "clean": {"min_dcf": 0.33, "eer_percent": 15.2}},  # start
        {"min_dcf": 0.41, "clean": {"min_dcf": 0.35, "eer_percent": 19.7}},  # worse on clean
        {"min_dcf": 0.42, "clean": {"min_dcf": 0.32, "eer_percent": 15.0}},  # truly better
    ])  # fmt: skip
    monkeypatch.setattr(finetune_cm, "validate", lambda *a, **k: dict(next(seq)))
    finetune_cm.main(_args(tmp_path, audio, proto, split, steps=6))
    recs = [json.loads(x) for x in (tmp_path / "run" / "metrics.jsonl").read_text().splitlines()]
    vals = [r["val"] for r in recs if "val" in r]
    assert vals[1].get("clean_eer_worse_than_start") and "new_best" not in vals[1]
    assert vals[2].get("new_best") and recs[-1]["best_step"] == vals[2]["step"]
