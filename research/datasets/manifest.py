"""Read/write manifests (CSV, one MetadataRecord per row) and summarise them."""

from __future__ import annotations

import csv
from collections import Counter
from collections.abc import Iterable, Iterator
from dataclasses import fields
from pathlib import Path
from typing import Any

from research.datasets.schema import MetadataRecord, overlap_between_splits

COLUMNS = [f.name for f in fields(MetadataRecord)]


def write_manifest(records: Iterable[MetadataRecord], path: str | Path) -> int:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    seen: set[str] = set()
    with open(path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=COLUMNS)
        writer.writeheader()
        for r in records:
            if r.sample_id in seen:
                raise ValueError(f"duplicate sample_id {r.sample_id}")
            seen.add(r.sample_id)
            writer.writerow(r.to_row())
            n += 1
    return n


def read_manifest(path: str | Path) -> Iterator[MetadataRecord]:
    with open(path, newline="") as fh:
        reader = csv.DictReader(fh)
        if reader.fieldnames != COLUMNS:
            raise ValueError(f"{path}: columns {reader.fieldnames} != expected {COLUMNS}")
        for row in reader:
            yield MetadataRecord.from_row(row)


def summarize(records: list[MetadataRecord]) -> dict[str, Any]:
    """Counts per split plus speaker/generator disjointness. Pure description, no metrics."""
    out: dict[str, Any] = {"total": len(records), "splits": {}}
    for split in sorted({r.split for r in records}):
        rs = [r for r in records if r.split == split]
        out["splits"][split] = {
            "n": len(rs),
            "label": dict(Counter(r.label for r in rs)),
            "speakers": len({r.speaker_id for r in rs}),
            "generators": sorted({r.generator_id for r in rs if r.generator_id}),
            "codec": dict(sorted(Counter(r.codec or "unspecified" for r in rs).items())),
        }
    out["speaker_overlap"] = {
        f"{a}|{b}": len(v) for (a, b), v in overlap_between_splits(records, "speaker_id").items()
    }
    out["generator_overlap"] = {
        f"{a}|{b}": sorted(v)
        for (a, b), v in overlap_between_splits(records, "generator_id").items()
    }
    return out
