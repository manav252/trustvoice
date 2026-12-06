"""Thin wrapper around the *official* RawNet2 ASVspoof 2021 baseline (EURECOM, MIT licence).

The code is not copied into this repository. ``scripts/fetch_rawnet2.sh`` clones
``asvspoof-challenge/2021`` at the pinned commit into ``external/asvspoof2021`` (gitignored) and
downloads the pretrained DF model from asvspoof.org into ``$TRUSTVOICE_DATA_ROOT/models``.

Checkpoint: ``pre_trained_DF_RawNet2.pth``, the model the official README links for the DF
track. Per that README it was trained on the ASVspoof 2019 LA *train* partition and uses
Mel-scale sinc filters. No checksum is published with it; ``WEIGHTS_SHA256`` is the hash
recorded when it was first downloaded (2026-12-06), so later downloads can be checked against it.

Evaluation path, as in ``main.py --eval``: load at 16 kHz -> official ``pad(x, 64600)``
(first 64,600 samples, or tiled if shorter) -> float32 -> ``model(x)`` -> score = ``out[:, 1]``.
The model ends in ``LogSoftmax``, so the score is log P(bona fide), always <= 0.

Documented deviations from ``main.py``:
1. ``main.py`` is not run (it needs the dataset directory layout and trains by default).
2. Audio is read with soundfile instead of ``librosa.load(sr=16000)``. For 16 kHz input
   librosa does not resample, and both return the same float values (librosa as float32).
3. Inference runs on CPU.
"""

from __future__ import annotations

import hashlib
import importlib.util
import os
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

REPO = "https://github.com/asvspoof-challenge/2021"
COMMIT = "9b33f5eca887bd3bf629e3fb79428cd9bb7ac972"
SUBDIR = "DF/Baseline-RawNet2"
WEIGHTS_URL = "https://www.asvspoof.org/asvspoof2021/pre_trained_DF_RawNet2.zip"
ZIP_SHA256 = "db0f3e4ba6fdba23752e6e57e1507cd5b3de344d6a36c9699d4439be142dfbf5"
WEIGHTS_SHA256 = "52d8ad5f524a0f600c7c876d7a157a8f06c44a03504d0b2795c852f5e42c9127"
NB_SAMP = 64600
DEFAULT_REPO_DIR = Path(__file__).resolve().parents[3] / "external" / "asvspoof2021"


def default_weights_path() -> Path:
    root = Path(os.environ.get("TRUSTVOICE_DATA_ROOT", "/home/user/data"))
    return root / "models" / "rawnet2_df" / "pre_trained_DF_RawNet2.pth"


def _import_file(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class OfficialRawNet2:
    """Loads the official RawNet2 model class + pad() from a pinned checkout."""

    def __init__(self, repo_dir: str | Path = DEFAULT_REPO_DIR, weights: str | Path | None = None):
        code = Path(repo_dir) / SUBDIR
        if not (code / "model.py").exists():
            raise FileNotFoundError(f"official RawNet2 not found at {code}; run fetch_rawnet2.sh")
        weights = Path(weights) if weights else default_weights_path()
        digest = _sha256(weights)
        if digest != WEIGHTS_SHA256:
            raise RuntimeError(f"{weights.name} sha256 {digest} != recorded value")
        self.weights_sha256 = digest
        self.config = yaml.safe_load((code / "model_config_RawNet.yaml").read_text())["model"]

        mod = _import_file("rawnet2_official_model", code / "model.py")
        self._data_mod = _import_file("rawnet2_official_data", code / "data_utils.py")
        self.model = mod.RawNet(self.config, "cpu")
        state = torch.load(weights, map_location="cpu", weights_only=True)
        self.model.load_state_dict(state)
        self.model.eval()
        self.num_params = sum(p.numel() for p in self.model.parameters())

    def pad(self, x: np.ndarray) -> np.ndarray:
        """Official ``data_utils.pad``: first 64,600 samples, or tiled if shorter."""
        return self._data_mod.pad(x, NB_SAMP)

    @torch.inference_mode()
    def score_batch(self, batch: torch.Tensor) -> np.ndarray:
        """``[B, T]`` float32 -> bona fide scores (official: ``out[:, 1]``, a log-probability)."""
        out = self.model(batch)
        return out[:, 1].detach().cpu().numpy().ravel()
