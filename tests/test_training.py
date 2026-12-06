"""Fine-tuning loop: runs, checkpoints, and resumes to the same state (synthetic audio, CPU)."""

from __future__ import annotations

import json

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
    finetune_cm.main(_args(tmp_path, audio, proto, split, steps=2))
    run = tmp_path / "run"
    ck = torch.load(run / "last.pt", weights_only=False)
    assert ck["state"]["step"] == 2 and ck["state"]["epoch"] == 0
    info = json.loads((run / "run_info.json").read_text())
    assert (
        info["n_train"] == 16 and info["n_train_bonafide"] == 8 and info["augment"] == "telephony"
    )

    # resume with a higher budget: continues into epoch 1 (4 steps per epoch); validation runs
    # every 3 steps and at the end of each invocation
    finetune_cm.main(_args(tmp_path, audio, proto, split, steps=5))
    ck = torch.load(run / "last.pt", weights_only=False)
    assert ck["state"]["step"] == 5 and ck["state"]["epoch"] == 1
    recs = [json.loads(x) for x in (run / "metrics.jsonl").read_text().splitlines()]
    vals = [r["val"] for r in recs if "val" in r]
    assert [v["step"] for v in vals] == [2, 3, 5] and (run / "best.pt").exists()
    assert recs[-1]["done"] is True


def test_pad_random_and_augment_are_bounded():
    import random

    rng = random.Random(0)
    x = np.linspace(-1, 1, 1000)
    assert finetune_cm.pad_random(x, 64600, rng).shape == (64600,)
    y = finetune_cm.augment(0.5 * np.sin(np.arange(48000) / 10), rng, 1.0, 1.0)
    assert y.shape == (48000,) and np.abs(y).max() <= 1.0
