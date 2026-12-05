"""Smoke test: the research environment is importable and functional."""

import importlib.util
from pathlib import Path

import torch
import torchaudio

ROOT = Path(__file__).resolve().parents[1]


def _load_check_module():
    spec = importlib.util.spec_from_file_location(
        "check_environment", ROOT / "scripts" / "check_environment.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_torch_torchaudio_versions_match():
    # torchaudio's native extension is ABI-coupled to torch: major.minor.patch must match.
    t = torch.__version__.split("+")[0]
    ta = torchaudio.__version__.split("+")[0]
    assert t == ta, f"torch {t} vs torchaudio {ta}"


def test_functional_checks_pass():
    results = _load_check_module().run_functional_checks()
    assert abs(results["resample_peak_hz"] - 440.0) < 2.0
    assert results["mel_shape"][1] == 80
