"""Thin wrapper around the *official* AASIST implementation (clovaai/aasist, MIT licence).

The official code is not copied into this repository. ``scripts/fetch_aasist.sh`` clones it at
the pinned commit into ``external/aasist`` (gitignored); this module imports the model class,
the evaluation padding function and the metric functions from there, so the evaluation path is
the official one.

Documented deviations from ``python main.py --eval --config config/AASIST.conf``:
1. ``main.py`` itself is not run (it imports the unmaintained ``torchcontrib`` for training
   only). The same steps are reproduced: ``sf.read`` -> official ``pad(x, 64600)`` ->
   ``Tensor`` (float32) -> ``model(x)`` -> score = ``out[:, 1]``.
2. ``evaluation.py`` uses ``np.float`` (removed in NumPy 1.24). During calls into it the alias
   is temporarily set to the builtin ``float``; ``astype(np.float)`` was float64 before the
   removal, so this has no numerical effect.
3. Inference runs on CPU (published numbers came from a GPU run).
"""

from __future__ import annotations

import contextlib
import hashlib
import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType

import numpy as np
import torch

AASIST_REPO = "https://github.com/clovaai/aasist"
AASIST_COMMIT = "a04c9863f63d44471dde8a6abcb3b082b07cd1d1"
WEIGHTS_SHA256 = {
    "AASIST.pth": "51d2d9cf0738172f61e2a384ec50a54a55363240f67c971ed55a92435bc1a1c0",
    "AASIST-L.pth": "814331d088032bb4c3fa61cc014789eadeed464209dd094ab3a2dd6ffbdce27a",
}
PUBLISHED = {  # from the official README at AASIST_COMMIT
    "AASIST": {"eer_percent": 0.83, "min_tdcf": 0.0275},
    "AASIST-L": {"eer_percent": 0.99, "min_tdcf": 0.0309},
}
NB_SAMP = 64600
DEFAULT_REPO_DIR = Path(__file__).resolve().parents[3] / "external" / "aasist"


def _import_file(name: str, path: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot import {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class OfficialAASIST:
    """Loads the official model + helpers from a pinned checkout."""

    def __init__(self, variant: str = "AASIST", repo_dir: str | Path = DEFAULT_REPO_DIR):
        self.repo_dir = Path(repo_dir)
        if not (self.repo_dir / "models" / "AASIST.py").exists():
            raise FileNotFoundError(
                f"official AASIST not found at {self.repo_dir}; run scripts/fetch_aasist.sh"
            )
        self.variant = variant
        self.config = json.loads((self.repo_dir / "config" / f"{variant}.conf").read_text())
        weights = self.repo_dir / "models" / "weights" / f"{variant}.pth"
        digest = _sha256(weights)
        if digest != WEIGHTS_SHA256[weights.name]:
            raise RuntimeError(f"{weights.name} sha256 {digest} != pinned value")
        self.weights_sha256 = digest

        self._model_mod = _import_file("aasist_official_model", self.repo_dir / "models/AASIST.py")
        self._data_mod = _import_file("aasist_official_data", self.repo_dir / "data_utils.py")
        self._eval_mod = _import_file("aasist_official_eval", self.repo_dir / "evaluation.py")

        self.model = self._model_mod.Model(self.config["model_config"])
        state = torch.load(weights, map_location="cpu", weights_only=True)
        self.model.load_state_dict(state)
        self.model.eval()
        self.num_params = sum(p.numel() for p in self.model.parameters())

    def pad(self, x: np.ndarray) -> np.ndarray:
        """Official evaluation padding: first 64,600 samples, or tiled if shorter."""
        return self._data_mod.pad(x, NB_SAMP)

    @torch.inference_mode()
    def score_batch(self, batch: torch.Tensor) -> np.ndarray:
        """``[B, T]`` float32 -> bona fide scores (official: ``out[:, 1]``)."""
        _, out = self.model(batch)
        return out[:, 1].detach().cpu().numpy().ravel()

    @contextlib.contextmanager
    def _np_float_alias(self):
        added = not hasattr(np, "float")
        if added:
            np.float = float  # type: ignore[attr-defined]  # deviation 2, see module docstring
        try:
            yield
        finally:
            if added:
                del np.float  # type: ignore[attr-defined]

    def compute_eer(self, bonafide: np.ndarray, spoof: np.ndarray) -> tuple[float, float]:
        """Official ``evaluation.compute_eer`` (returns fraction, threshold)."""
        eer, thr = self._eval_mod.compute_eer(np.asarray(bonafide), np.asarray(spoof))
        return float(eer), float(thr)

    def calculate_tdcf_eer(self, cm_score_file: Path, asv_score_file: Path, out_file: Path):
        """Official ``evaluation.calculate_tDCF_EER`` -> (EER %, min t-DCF)."""
        with self._np_float_alias():
            eer, tdcf = self._eval_mod.calculate_tDCF_EER(
                cm_scores_file=str(cm_score_file),
                asv_score_file=str(asv_score_file),
                output_file=str(out_file),
                printout=True,
            )
        return float(eer), float(tdcf)
