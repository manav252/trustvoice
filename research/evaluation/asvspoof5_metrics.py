"""Official ASVspoof 5 metrics, imported from the organisers' evaluation package.

Source: ``asvspoof-challenge/asvspoof5`` ``evaluation-package`` at ``ASVSPOOF5_COMMIT``, cloned
by ``scripts/fetch_aasist.sh`` into ``external/asvspoof5``. The package has no licence file,
so none of its code is copied here; it is imported unmodified from the pinned checkout.

Track 1 (countermeasure), as in the package's ``calculate_minDCF_EER_CLLR_actDCF``:
  minDCF (primary), EER, Cllr, actDCF; cost model Pspoof = 0.05, Cmiss = 1, Cfa = 10.
Track 2 (spoofing-aware speaker verification): min a-DCF with the package's default
  ``CostModel`` (Ptrg 0.9, Pnontrg 0.05, Pspf 0.05, Cmiss 1, Cfa_asv 10, Cfa_cm 20).

Cllr and actDCF treat scores as log-likelihood ratios (natural log). Raw detector outputs
(e.g. AASIST logits) are not calibrated LLRs, so for them these two numbers measure
miscalibration as much as discrimination; minDCF and EER do not depend on calibration.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType

import numpy as np

from research.models.antispoofing.aasist import ASVSPOOF5_COMMIT

PACKAGE_DIR = Path(__file__).resolve().parents[2] / "external" / "asvspoof5" / "evaluation-package"
TRACK1_COST = {"Pspoof": 0.05, "Cmiss": 1, "Cfa": 10}

_mods: dict[str, ModuleType] = {}


def _mod(name: str) -> ModuleType:
    if name not in _mods:
        path = PACKAGE_DIR / f"{name}.py"
        if not path.exists():
            raise FileNotFoundError(f"{path} missing; run scripts/fetch_aasist.sh")
        spec = importlib.util.spec_from_file_location(f"asvspoof5_eval_{name}", path)
        if spec is None or spec.loader is None:
            raise ImportError(path)
        m = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = m
        spec.loader.exec_module(m)
        _mods[name] = m
    return _mods[name]


def track1(bonafide: np.ndarray, spoof: np.ndarray) -> dict[str, float]:
    """minDCF, EER (fraction), Cllr (bits), actDCF with the official functions."""
    cm = _mod("calculate_modules")
    bona = np.asarray(bonafide, dtype=np.float64)
    spf = np.asarray(spoof, dtype=np.float64)
    eer, frr, far, thr, eer_thr = cm.compute_eer(bona, spf)
    min_dcf, min_dcf_thr = cm.compute_mindcf(
        frr, far, thr, TRACK1_COST["Pspoof"], TRACK1_COST["Cmiss"], TRACK1_COST["Cfa"]
    )
    act_dcf, act_thr = cm.compute_actDCF(
        bona, spf, TRACK1_COST["Pspoof"], TRACK1_COST["Cmiss"], TRACK1_COST["Cfa"]
    )
    return {
        "min_dcf": float(min_dcf),
        "min_dcf_threshold": float(min_dcf_thr),
        "eer": float(eer),
        "eer_threshold": float(eer_thr),
        "cllr_bits": float(cm.calculate_CLLR(bona, spf)),
        "act_dcf": float(act_dcf),
        "act_dcf_threshold": float(act_thr),
        "package_commit": ASVSPOOF5_COMMIT,
    }


def min_a_dcf(target: np.ndarray, nontarget: np.ndarray, spoof: np.ndarray) -> dict[str, float]:
    """Track 2 primary metric with the package's default cost model."""
    a = _mod("a_dcf")
    r = a._calculate_a_dcf(
        np.asarray(target, dtype=np.float64),
        np.asarray(nontarget, dtype=np.float64),
        np.asarray(spoof, dtype=np.float64),
        a.CostModel(),
        printres=False,
    )
    return {
        "min_a_dcf": float(r["min_a_dcf"]),
        "threshold": float(r["min_a_dcf_thresh"]),
        "package_commit": ASVSPOOF5_COMMIT,
    }
