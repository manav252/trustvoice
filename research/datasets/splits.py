"""Seeded, reproducible data splits and subsets (see docs/experiment_protocol.md §5).

- ``stratified_subset``: a fixed fraction of every stratum (e.g. label x attack), sampled with
  ``random.Random(seed)``. The committed id lists under ``experiments/`` were made with exactly
  this procedure; ``tests/test_splits.py`` checks they regenerate byte for byte.
- ``speaker_disjoint_split``: assigns whole speakers to named parts, so no speaker appears in
  two parts (used to split ASVspoof 5 dev into a calibration half and a reporting half).
- ``group_subset``: samples whole groups (e.g. ASVspoof 5 eval ``codec_seed``), so coded copies
  of one source utterance never straddle a boundary.
"""

from __future__ import annotations

import random
from collections import defaultdict
from collections.abc import Callable, Hashable, Iterable, Sequence
from typing import TypeVar

T = TypeVar("T")


def stratified_subset(
    items: Iterable[T],
    stratum: Callable[[T], Hashable],
    item_id: Callable[[T], str],
    fraction: float,
    seed: int,
) -> list[str]:
    """Sorted ids of a seeded ``fraction`` (rounded per stratum) of every stratum."""
    if not 0 < fraction <= 1:
        raise ValueError("fraction must be in (0, 1]")
    groups: dict[Hashable, list[str]] = defaultdict(list)
    for it in items:
        groups[stratum(it)].append(item_id(it))
    rng = random.Random(seed)
    ids: list[str] = []
    for key in sorted(groups):  # strata in a fixed order so the rng stream is reproducible
        members = sorted(groups[key])
        ids += rng.sample(members, round(fraction * len(members)))
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate ids across strata")
    return sorted(ids)


def speaker_disjoint_split(
    speakers: Iterable[str], parts: dict[str, float], seed: int
) -> dict[str, list[str]]:
    """Shuffle the sorted unique speakers with ``seed`` and cut them by ``parts`` fractions.

    Returns part name -> sorted speaker ids. Fractions must sum to 1; every speaker lands in
    exactly one part.
    """
    if abs(sum(parts.values()) - 1) > 1e-9:
        raise ValueError("part fractions must sum to 1")
    spk = sorted(set(speakers))
    random.Random(seed).shuffle(spk)
    out: dict[str, list[str]] = {}
    start = 0
    names = list(parts)
    for i, name in enumerate(names):
        end = len(spk) if i == len(names) - 1 else start + round(parts[name] * len(spk))
        out[name] = sorted(spk[start:end])
        start = end
    return out


def group_subset(groups: dict[str, Sequence[str]], fraction: float, seed: int) -> list[str]:
    """Sorted member ids of a seeded ``fraction`` of whole groups."""
    keys = sorted(groups)
    chosen = random.Random(seed).sample(keys, round(fraction * len(keys)))
    return sorted(m for k in chosen for m in groups[k])
