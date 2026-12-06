"""Every experiment config validates and points at files that exist in the repository."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = sorted((ROOT / "research" / "configs").glob("*.yaml"))
_spec = importlib.util.spec_from_file_location("run_experiment", ROOT / "scripts/run_experiment.py")
run_experiment = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(run_experiment)


def test_there_are_configs():
    assert CONFIGS


@pytest.mark.parametrize("path", CONFIGS, ids=[p.stem for p in CONFIGS])
def test_config_is_valid(path):
    cfg = run_experiment.load(path)
    assert cfg["name"] == path.stem
    for key in ("subset_ids",):
        if cfg.get(key):
            assert (ROOT / cfg[key]).exists(), cfg[key]
    compare = cfg.get("evaluate", {}).get("compare_with")
    if compare:
        assert compare.startswith("experiments/")


def test_invalid_config_is_rejected(tmp_path):
    p = tmp_path / "bad.yaml"
    p.write_text("name: bad\nkind: cm_scoring\nmodel: nope\n")
    with pytest.raises(SystemExit):
        run_experiment.load(p)
