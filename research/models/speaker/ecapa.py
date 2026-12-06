"""Pretrained ECAPA-TDNN speaker embeddings (SpeechBrain ``speechbrain/spkrec-ecapa-voxceleb``).

Model card (at ``REVISION``): Apache-2.0; trained on VoxCeleb1 + VoxCeleb2 training data at
16 kHz; 192-dim embeddings; verification by cosine similarity; published EER 0.80 % on
VoxCeleb1-test (cleaned). VoxCeleb itself is not used or redistributed here.

Files are fetched once with ``huggingface_hub.snapshot_download`` at the pinned revision into
``$TRUSTVOICE_DATA_ROOT/models/spkrec-ecapa-voxceleb`` and loaded from there (no network at
inference). Set ``HF_HUB_DISABLE_XET=1`` if the Xet storage host is blocked.

Embeddings follow SpeechBrain's own ``SpeakerRecognition.verify_batch``:
``encode_batch(wav, normalize=False)`` then cosine similarity. Each utterance is embedded on its
own (no padding inside a batch), over its full length, so no crop or pad choice affects it.
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path

import numpy as np
import torch

REPO_ID = "speechbrain/spkrec-ecapa-voxceleb"
REVISION = "0f99f2d0ebe89ac095bcc5903c4dd8f72b367286"
EMBEDDING_CKPT_SHA256 = "0575cb64845e6b9a10db9bcb74d5ac32b326b8dc90352671d345e2ee3d0126a2"
SAMPLE_RATE = 16000
PUBLISHED = {"voxceleb1_test_cleaned_eer_percent": 0.80}


def default_model_dir() -> Path:
    root = Path(os.environ.get("TRUSTVOICE_DATA_ROOT", "/home/user/data"))
    return root / "models" / "spkrec-ecapa-voxceleb"


def fetch(model_dir: Path | None = None) -> Path:
    """Download the pinned snapshot (idempotent) and verify the embedding checkpoint."""
    from huggingface_hub import snapshot_download

    model_dir = Path(model_dir or default_model_dir())
    snapshot_download(REPO_ID, revision=REVISION, local_dir=str(model_dir))
    _check(model_dir)
    return model_dir


def _check(model_dir: Path) -> str:
    h = hashlib.sha256((model_dir / "embedding_model.ckpt").read_bytes()).hexdigest()
    if h != EMBEDDING_CKPT_SHA256:
        raise RuntimeError(f"embedding_model.ckpt sha256 {h} != pinned value")
    return h


class ECAPASpeakerEncoder:
    def __init__(self, model_dir: str | Path | None = None):
        from speechbrain.inference.speaker import EncoderClassifier

        self.model_dir = Path(model_dir or default_model_dir())
        if not (self.model_dir / "hyperparams.yaml").exists():
            raise FileNotFoundError(f"{self.model_dir}: run scripts/fetch_ecapa.py first")
        self.embedding_sha256 = _check(self.model_dir)
        # hyperparams.yaml points ``pretrained_path`` at the Hub repo id; override it with the
        # local folder so loading never touches the network (and works without an HF cache).
        self.model = EncoderClassifier.from_hparams(
            source=str(self.model_dir),
            savedir=str(self.model_dir),
            overrides={"pretrained_path": str(self.model_dir)},
            run_opts={"device": "cpu"},
        )
        self.model.eval()
        self.num_params = sum(p.numel() for p in self.model.mods.embedding_model.parameters())

    @torch.inference_mode()
    def embed(self, wav: np.ndarray, sr: int) -> np.ndarray:
        """1-D float waveform at 16 kHz -> 192-dim embedding (float32, not normalised)."""
        if sr != SAMPLE_RATE:
            raise ValueError(f"expected {SAMPLE_RATE} Hz, got {sr}; resample explicitly first")
        if wav.ndim != 1:
            raise ValueError(f"expected mono 1-D audio, got shape {wav.shape}")
        x = torch.from_numpy(np.ascontiguousarray(wav, dtype=np.float32))[None]
        return self.model.encode_batch(x, normalize=False)[0, 0].numpy().astype(np.float32)


def cosine(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Cosine similarity along the last axis (broadcasts)."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    num = (a * b).sum(-1)
    den = np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1)
    return num / np.maximum(den, 1e-12)


def speaker_model(enrollment_embeddings: np.ndarray) -> np.ndarray:
    """Average of length-normalised enrollment embeddings ([N, D] -> [D])."""
    e = np.asarray(enrollment_embeddings, dtype=np.float64)
    e = e / np.linalg.norm(e, axis=-1, keepdims=True)
    return e.mean(0)
