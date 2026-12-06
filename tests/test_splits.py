"""Tests for seeded subsets and speaker-disjoint splits."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

from research.datasets.splits import group_subset, speaker_disjoint_split, stratified_subset

ROOT = Path(__file__).resolve().parents[1]


def test_stratified_subset_per_stratum_counts_and_determinism():
    items = [(f"id{i:03d}", "a" if i < 60 else "b") for i in range(100)]
    s1 = stratified_subset(items, lambda x: x[1], lambda x: x[0], 0.1, seed=7)
    s2 = stratified_subset(list(reversed(items)), lambda x: x[1], lambda x: x[0], 0.1, seed=7)
    assert s1 == s2 == sorted(s1)  # input order does not matter
    assert sum(i < "id060" for i in s1) == 6 and len(s1) == 10
    assert stratified_subset(items, lambda x: x[1], lambda x: x[0], 0.1, seed=8) != s1


def test_stratified_subset_rejects_bad_fraction():
    with pytest.raises(ValueError):
        stratified_subset([], lambda x: x, str, 0.0, 1)


def test_speaker_split_is_disjoint_and_complete():
    spk = [f"S{i}" for i in range(11)] * 3  # duplicates are fine
    parts = speaker_disjoint_split(spk, {"cal": 0.5, "rep": 0.5}, seed=1)
    a, b = set(parts["cal"]), set(parts["rep"])
    assert not a & b and a | b == set(spk) and abs(len(a) - len(b)) <= 1
    assert parts == speaker_disjoint_split(reversed(spk), {"cal": 0.5, "rep": 0.5}, seed=1)
    with pytest.raises(ValueError):
        speaker_disjoint_split(spk, {"a": 0.5, "b": 0.6}, seed=1)


def test_group_subset_keeps_groups_whole():
    groups = {f"g{i}": [f"g{i}_a", f"g{i}_b"] for i in range(10)}
    ids = group_subset(groups, 0.3, seed=2)
    assert len(ids) == 6
    for members in groups.values():
        assert set(members) <= set(ids) or not set(members) & set(ids)


@pytest.mark.skipif(
    not (ROOT / "datasets/manifests/asvspoof5/dev.csv").exists(),
    reason="needs the ASVspoof 5 dev manifest (scripts/build_asvspoof5_manifest.py)",
)
def test_committed_asvspoof5_subset_regenerates_exactly():
    spec = importlib.util.spec_from_file_location("make_splits", ROOT / "scripts/make_splits.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    from research.datasets.manifest import read_manifest

    ids = m.a5_dev_subset(list(read_manifest(m.A5_DEV)))
    assert "\n".join(ids) + "\n" == m.OUT_A5.read_text()
