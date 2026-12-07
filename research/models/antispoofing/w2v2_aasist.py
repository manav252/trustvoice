"""Pretrained wav2vec 2.0 XLS-R (300M) + AASIST countermeasure, run through ONNX Runtime.

Model: Tak et al., "Automatic speaker verification spoofing and deepfake detection using
wav2vec 2.0 and data augmentation", Odyssey 2022 (arXiv 2202.12233); code
github.com/TakHemlata/SSL_Anti-spoofing (MIT). The checkpoint is the authors' ``LA_model.pth``
(trained on ASVspoof 2019 LA with RawBoost), as mirrored and exported to ONNX (FP32) by
huggingface.co/SpeechAntiSpoofingBenchmarks/W2V2-AASIST (MIT), pinned below by revision and
sha256. That mirror also publishes per-utterance scores of the PyTorch model, which
``scripts/check_w2v2_aasist.py`` uses to confirm this ONNX path reproduces them.

ONNX keeps fairseq out of the dependencies. It is for scoring only: fine-tuning would need the
PyTorch model.

Input: 16 kHz mono, first 64,600 samples, tiled if shorter (the source's eval ``pad``).
Score: logit of class 1 (bona fide); higher = more bona fide.
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path

import numpy as np
import torch

from research.paths import data_root

HF_REPO = "SpeechAntiSpoofingBenchmarks/W2V2-AASIST"
REVISION = "28cd1839f4b5c85ba7c5f09c2e12c3b1a835c4cc"
ONNX_FILE = "w2v2-aasist.onnx"
ONNX_SHA256 = "837169def567cd68d94f7b5a6bd7ef55a7b64ea9cec61364944bcb66521e92d3"
NB_SAMP = 64600


def default_model_dir() -> Path:
    return data_root() / "models" / "w2v2_aasist"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch(model_dir: Path | None = None) -> Path:
    """Download the pinned ONNX file (1.26 GB) and check its sha256."""
    from huggingface_hub import hf_hub_download

    model_dir = Path(model_dir or default_model_dir())
    model_dir.mkdir(parents=True, exist_ok=True)
    path = model_dir / ONNX_FILE
    if not path.exists():
        hf_hub_download(HF_REPO, ONNX_FILE, revision=REVISION, local_dir=model_dir)
    digest = _sha256(path)
    if digest != ONNX_SHA256:
        raise RuntimeError(f"{path}: sha256 {digest} != pinned {ONNX_SHA256}")
    return path


def pad(x: np.ndarray, max_len: int = NB_SAMP) -> np.ndarray:
    """First ``max_len`` samples, tile-repeated if shorter (source eval padding)."""
    x = np.asarray(x).reshape(-1)
    if x.shape[0] >= max_len:
        return x[:max_len]
    return np.tile(x, max_len // x.shape[0] + 1)[:max_len]


class W2V2AASIST:
    """Same interface as ``OfficialAASIST`` for the scorers: ``pad`` and ``score_batch``."""

    def __init__(self, model_dir: str | Path | None = None, threads: int | None = None):
        import onnxruntime as ort

        path = Path(model_dir or default_model_dir()) / ONNX_FILE
        if not path.exists():
            raise FileNotFoundError(f"{path}: run scripts/fetch_w2v2_aasist.py first")
        self.weights_sha256 = _sha256(path)
        if self.weights_sha256 != ONNX_SHA256:
            raise RuntimeError(f"{path}: sha256 {self.weights_sha256} != pinned {ONNX_SHA256}")
        so = ort.SessionOptions()
        so.intra_op_num_threads = threads or os.cpu_count() or 1
        self.session = ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])
        self.onnxruntime_version = ort.__version__

    def pad(self, x: np.ndarray) -> np.ndarray:
        return pad(x)

    def score_batch(self, batch: torch.Tensor | np.ndarray) -> np.ndarray:
        x = batch.numpy() if isinstance(batch, torch.Tensor) else np.asarray(batch)
        logits = self.session.run(None, {"wav": x.astype(np.float32, copy=False)})[0]
        return logits[:, 1].astype(np.float64)
