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

Variant ``AASIST-ASVspoof5``: the ASVspoof 5 organisers' AASIST baseline
(``asvspoof-challenge/asvspoof5``, ``Baseline-AASIST``, MIT licence, NAVER copyright), trained
on ASVspoof 5 train per its config; its README reports EER 15.2 % on the ASVspoof 5
validation (dev) set. ``scripts/fetch_aasist.sh`` also clones that repo at ``ASVSPOOF5_COMMIT``
into ``external/asvspoof5``. Its evaluation path is the same as above (``sf.read`` ->
``pad(x, 64600)`` -> ``out[:, 1]``) but its model code differs, so it is imported from there.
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
ASVSPOOF5_REPO = "https://github.com/asvspoof-challenge/asvspoof5"
ASVSPOOF5_COMMIT = "fe23d3053a0889b305d98c9e4cadf418c213d972"
WEIGHTS_SHA256 = {
    "AASIST.pth": "51d2d9cf0738172f61e2a384ec50a54a55363240f67c971ed55a92435bc1a1c0",
    "AASIST-L.pth": "814331d088032bb4c3fa61cc014789eadeed464209dd094ab3a2dd6ffbdce27a",
    "best.pth": "8f10fe1d1ce3ac62c19f00b86dfaf79f86f464301d23e08726b16b02edbb601c",
}
PUBLISHED = {  # from the official READMEs at the pinned commits
    "AASIST": {"eer_percent": 0.83, "min_tdcf": 0.0275},  # ASVspoof 2019 LA eval
    "AASIST-L": {"eer_percent": 0.99, "min_tdcf": 0.0309},  # ASVspoof 2019 LA eval
    "AASIST-ASVspoof5": {"dev_eer_percent": 15.2},  # ASVspoof 5 validation set
}
NB_SAMP = 64600
_EXTERNAL = Path(__file__).resolve().parents[3] / "external"
DEFAULT_REPO_DIR = _EXTERNAL / "aasist"
# variant -> (repo dir relative to external/, config, weights)
VARIANTS = {
    "AASIST": ("aasist", "config/AASIST.conf", "models/weights/AASIST.pth"),
    "AASIST-L": ("aasist", "config/AASIST-L.conf", "models/weights/AASIST-L.pth"),
    "AASIST-ASVspoof5": (
        "asvspoof5/Baseline-AASIST",
        "config/AASIST_ASVspoof5.conf",
        "models/weights/AASIST/best.pth",
    ),
}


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

    def __init__(self, variant: str = "AASIST", repo_dir: str | Path | None = None):
        sub, conf, wpath = VARIANTS[variant]
        self.repo_dir = Path(repo_dir) if repo_dir else _EXTERNAL / sub
        if not (self.repo_dir / "models" / "AASIST.py").exists():
            raise FileNotFoundError(
                f"official AASIST not found at {self.repo_dir}; run scripts/fetch_aasist.sh"
            )
        self.variant = variant
        self.config = json.loads((self.repo_dir / conf).read_text())
        weights = self.repo_dir / wpath
        digest = _sha256(weights)
        if digest != WEIGHTS_SHA256[weights.name]:
            raise RuntimeError(f"{weights.name} sha256 {digest} != pinned value")
        self.weights_sha256 = digest

        tag = sub.replace("/", "_").replace("-", "_")
        self._model_mod = _import_file(f"{tag}_model", self.repo_dir / "models/AASIST.py")
        self._data_mod = _import_file(f"{tag}_data", self.repo_dir / "data_utils.py")
        ev = self.repo_dir / "evaluation.py"
        self._eval_mod = _import_file(f"{tag}_eval", ev) if ev.exists() else None

        self.model = self._model_mod.Model(self.config["model_config"])
        state = torch.load(weights, map_location="cpu", weights_only=True)
        self.model.load_state_dict(state)
        self.model.eval()
        self.num_params = sum(p.numel() for p in self.model.parameters())

    def load_finetuned(self, weights: str | Path) -> str:
        """Replace the official weights with a fine-tuned state dict of the same architecture
        (e.g. ``best.pt`` from ``research/training/finetune_cm.py``). Returns its sha256; the
        official weights' hash stays in ``init_weights_sha256``."""
        weights = Path(weights)
        state = torch.load(weights, map_location="cpu", weights_only=True)
        self.model.load_state_dict(state)  # strict: same architecture and keys
        self.model.eval()
        self.init_weights_sha256 = self.weights_sha256
        self.weights_sha256 = _sha256(weights)
        return self.weights_sha256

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
