"""Standardised metadata schema shared by every dataset adapter.

Field semantics (applies to all datasets):

- ``sample_id``         Globally unique: ``"<dataset>:<native utterance id>"``.
- ``audio_path``        Path *relative to the dataset root*; never absolute, so manifests are
                        portable. Resolve with :func:`resolve_audio_path`.
- ``language``          BCP-47 code (``"en"``, ``"hi"``); ``None`` if the source does not
                        state it.
- ``speaker_id``        Identity heard in the utterance. For spoofs this is the *target* identity
                        the attack imitates (the protocol's speaker column).
- ``source_speaker_id`` For voice conversion: whose speech was converted. ``None`` if unknown.
- ``label``             ``"bonafide"`` or ``"spoof"``.
- ``attack_type``       Coarse family (e.g. ``"tts"``, ``"vc"``, ``"adversarial"``) **only**
                        when the dataset documents it. ``None`` otherwise; never inferred.
- ``generator_id``      Dataset-native attack/system id (e.g. ASVspoof ``A05``); ``None`` for
                        bona fide.
- ``sample_rate``       Rate in Hz as *declared by the dataset documentation*; Day-3 audio
                        validation checks it against the file header.
- ``codec``             Normalised codec/channel condition (e.g. ``"mp3_wb@q2"``); ``"none"``
                        when the dataset states the file is uncoded, ``None`` when unknown.
- ``channel_count``     Number of channels if documented, else ``None``.
- ``noise_condition``   Documented noise/augmentation condition, else ``None``.
- ``split``             ``"train"`` | ``"dev"`` | ``"eval"`` (dataset's official partition).
- ``license``           Licence string for this sample's dataset.
- ``extra``             Dataset-specific fields preserved verbatim (never used for labels).

``None`` always means "not provided by the source". Unknown values are never guessed.
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any

LABELS = frozenset({"bonafide", "spoof"})
SPLITS = frozenset({"train", "dev", "eval"})

REQUIRED_FIELDS = (
    "sample_id",
    "audio_path",
    "language",
    "speaker_id",
    "source_speaker_id",
    "label",
    "attack_type",
    "generator_id",
    "sample_rate",
    "codec",
    "channel_count",
    "noise_condition",
    "split",
    "license",
)


class SchemaError(ValueError):
    """Raised when a record violates the metadata schema."""


@dataclass(frozen=True, slots=True)
class MetadataRecord:
    sample_id: str
    audio_path: str
    language: str | None
    speaker_id: str | None
    source_speaker_id: str | None
    label: str
    attack_type: str | None
    generator_id: str | None
    sample_rate: int | None
    codec: str | None
    channel_count: int | None
    noise_condition: str | None
    split: str
    license: str
    extra: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        validate_record(self)

    def to_row(self) -> dict[str, Any]:
        """Flat dict for CSV output; ``extra`` is JSON-encoded, ``None`` becomes ''."""
        row = asdict(self)
        row["extra"] = json.dumps(self.extra, sort_keys=True, separators=(",", ":"))
        return {k: ("" if v is None else v) for k, v in row.items()}

    @classmethod
    def from_row(cls, row: dict[str, str]) -> MetadataRecord:
        """Inverse of :meth:`to_row`."""
        int_fields = {"sample_rate", "channel_count"}
        kwargs: dict[str, Any] = {}
        for f in fields(cls):
            raw = row.get(f.name, "")
            if f.name == "extra":
                kwargs[f.name] = json.loads(raw) if raw else {}
            elif raw == "":
                kwargs[f.name] = None
            elif f.name in int_fields:
                kwargs[f.name] = int(raw)
            else:
                kwargs[f.name] = raw
        return cls(**kwargs)


def validate_record(r: MetadataRecord) -> None:
    if not r.sample_id or ":" not in r.sample_id:
        raise SchemaError(f"sample_id must be '<dataset>:<id>', got {r.sample_id!r}")
    if not r.audio_path:
        raise SchemaError(f"{r.sample_id}: empty audio_path")
    if Path(r.audio_path).is_absolute():
        raise SchemaError(f"{r.sample_id}: audio_path must be relative, got {r.audio_path!r}")
    if r.label not in LABELS:
        raise SchemaError(f"{r.sample_id}: label {r.label!r} not in {sorted(LABELS)}")
    if r.split not in SPLITS:
        raise SchemaError(f"{r.sample_id}: split {r.split!r} not in {sorted(SPLITS)}")
    if r.label == "bonafide" and (r.generator_id is not None or r.attack_type is not None):
        raise SchemaError(f"{r.sample_id}: bona fide sample must not have generator/attack type")
    if r.label == "spoof" and r.generator_id is None:
        raise SchemaError(f"{r.sample_id}: spoof sample requires generator_id")
    for name in ("sample_rate", "channel_count"):
        v = getattr(r, name)
        if v is not None and (not isinstance(v, int) or v <= 0):
            raise SchemaError(f"{r.sample_id}: {name} must be a positive int or None, got {v!r}")
    if not r.license:
        raise SchemaError(f"{r.sample_id}: license is required")


def resolve_audio_path(record: MetadataRecord, dataset_root: str | Path) -> Path:
    return Path(dataset_root) / record.audio_path


def check_unique_ids(records: Iterable[MetadataRecord]) -> None:
    seen: set[str] = set()
    for r in records:
        if r.sample_id in seen:
            raise SchemaError(f"duplicate sample_id {r.sample_id}")
        seen.add(r.sample_id)


def overlap_between_splits(
    records: Iterable[MetadataRecord], key: str, ignore: Iterable[Any] = (None,)
) -> dict[tuple[str, str], set[Any]]:
    """Values of ``key`` (e.g. ``speaker_id``, ``generator_id``) shared by different splits.

    An empty result for every pair means the splits are disjoint on that key.
    """
    ignore_set = set(ignore)
    by_split: dict[str, set[Any]] = {}
    for r in records:
        v = getattr(r, key)
        if v not in ignore_set:
            by_split.setdefault(r.split, set()).add(v)
    names = sorted(by_split)
    return {(a, b): by_split[a] & by_split[b] for i, a in enumerate(names) for b in names[i + 1 :]}
