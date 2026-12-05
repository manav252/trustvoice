"""ASVspoof 5 protocol parser -> standardised :class:`MetadataRecord` manifests.

Source: Zenodo record 10.5281/zenodo.14498691 (v0.1). Format verified on 2026-12-05 against the
real protocol files (md5s listed in ``PROTOCOL_MD5``), not only the README, which has
inconsistencies (it says "FIVE columns" for the 10-column files and uses outdated file names).

Track-1 files (``ASVspoof5.{train,dev.track_1,eval.track_1}.tsv``), space separated, 10 columns:
    SPEAKER_ID FLAC_FILE_NAME SPEAKER_GENDER CODEC CODEC_Q CODEC_SEED
    ATTACK_TAG ATTACK_LABEL KEY TMP

Observed facts the parser enforces (see docs/dataset_protocol.md):
  * KEY == "bonafide"  <=>  ATTACK_LABEL == "bonafide"  <=>  ATTACK_TAG == "-"
  * train/dev: CODEC and CODEC_Q are always "-" (no codec condition supplied).
  * eval: CODEC "-" pairs with CODEC_Q "0" (uncoded); coded files reference an eval CODEC_SEED.
  * Protocol codec ids are zero-padded ("C05"); the codec config CSV uses "C5".

Track-2: ``*.track_2.trial.tsv`` (TARGET_SPEAKER_ID FLAC_FILE_NAME TARGET_GENDER ATTACK_LABEL
ASV_KEY) and ``*.track_2.enroll.tsv`` (TARGET_SPEAKER_ID comma-separated FLAC names).
Enrollment utterances are NOT listed in track 1 and carry no CM label in the protocol, so they
are exposed as :class:`EnrollmentEntry` and never turned into labelled CM records.
"""

from __future__ import annotations

import csv
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

from research.datasets.schema import MetadataRecord

DATASET = "asvspoof5"
LICENSE = "ODC-By-1.0 (database); CC-BY-4.0 (bona fide speech)"
# README: "Speech waveform data are in FLAC format ... The sampling rate is 16 kHz."
DECLARED_SAMPLE_RATE = 16000

TRACK1_FILES = {
    "train": "ASVspoof5.train.tsv",
    "dev": "ASVspoof5.dev.track_1.tsv",
    "eval": "ASVspoof5.eval.track_1.tsv",
}
# Directory each partition unpacks into (README section 1).
AUDIO_DIRS = {"train": "flac_T", "dev": "flac_D", "eval": "flac_E_eval"}
CODEC_CONFIG_FILE = "ASVspoof5.codec.config.csv"

PROTOCOL_MD5 = {
    "ASVspoof5.train.tsv": "cbfa08e2fab1423e828f102bc97a22f0",
    "ASVspoof5.dev.track_1.tsv": "e949dee1091a49b04943c548b5cf9860",
    "ASVspoof5.dev.track_2.enroll.tsv": "11d144e71599f455265bfaa229a3168f",
    "ASVspoof5.dev.track_2.trial.tsv": "86b20750e7df2c5607401a98225b8606",
    "ASVspoof5.eval.track_1.tsv": "50c0591d45a282cb787a5a4614394f67",
    "ASVspoof5.eval.track_2.enroll.tsv": "fb754cb8905e7d0816cccaca2d8ffd5f",
    "ASVspoof5.eval.track_2.trial.tsv": "de83d6de35d80b58e932fe4ecfccc6e4",
}
EXPECTED_ROWS = {"train": 182357, "dev": 140950, "eval": 680774}

TRACK1_COLUMNS = (
    "speaker_id",
    "file",
    "gender",
    "codec",
    "codec_q",
    "codec_seed",
    "attack_tag",
    "attack_label",
    "key",
    "tmp",
)
ASV_KEYS = frozenset({"target", "nontarget", "spoof"})


class ProtocolError(ValueError):
    """A protocol line does not match the verified ASVspoof 5 format."""


def _norm_codec_id(codec_id: str) -> str:
    """'C05' -> 'C5', 'C11' -> 'C11'."""
    if not codec_id.startswith("C") or not codec_id[1:].isdigit():
        raise ProtocolError(f"unexpected codec id {codec_id!r}")
    return f"C{int(codec_id[1:])}"


def load_codec_names(path: str | Path) -> dict[tuple[str, str], str]:
    """Map (codec id, quality) -> codec name from ASVspoof5.codec.config.csv.

    Only the main table is read (it stops at the blank ``,,,`` row). Names are stripped (the CSV
    has trailing spaces, e.g. ``'MST '``). The C7 sub-table (mp3+encodec combinations) is not used
    because its CODEC_Q values are not unique per combination.
    """
    names: dict[tuple[str, str], str] = {}
    with open(path, newline="") as fh:
        reader = csv.reader(fh)
        header = next(reader)
        if [h.strip() for h in header[:3]] != ["ID", "CODEC", "CODEC_Q"]:
            raise ProtocolError(f"unexpected codec config header {header}")
        for row in reader:
            if not row or not row[0].strip():
                break
            names[(row[0].strip(), row[2].strip())] = row[1].strip()
    return names


def _codec_field(split: str, codec: str, codec_q: str, codec_names: dict | None) -> str | None:
    if codec == "-":
        if split == "eval":
            if codec_q != "0":
                raise ProtocolError(f"eval uncoded row with CODEC_Q={codec_q!r} (expected '0')")
            return "none"
        if codec_q != "-":
            raise ProtocolError(f"{split} row with CODEC '-' but CODEC_Q={codec_q!r}")
        return None  # train/dev: the protocol supplies no codec information
    cid = _norm_codec_id(codec)
    name = (codec_names or {}).get((cid, codec_q))
    return f"{name}@q{codec_q}" if name else f"{cid}@q{codec_q}"


def parse_track1_line(
    line: str,
    split: str,
    codec_names: dict[tuple[str, str], str] | None = None,
    language: str | None = None,
) -> MetadataRecord:
    parts = line.split()
    if len(parts) != len(TRACK1_COLUMNS):
        raise ProtocolError(f"expected {len(TRACK1_COLUMNS)} columns, got {len(parts)}: {line!r}")
    c = dict(zip(TRACK1_COLUMNS, parts, strict=True))

    if c["key"] not in ("bonafide", "spoof"):
        raise ProtocolError(f"bad KEY {c['key']!r}")
    is_bona = c["key"] == "bonafide"
    if is_bona != (c["attack_label"] == "bonafide") or is_bona != (c["attack_tag"] == "-"):
        raise ProtocolError(f"KEY/ATTACK_LABEL/ATTACK_TAG inconsistent: {line!r}")
    prefix = {"train": "T_", "dev": "D_", "eval": "E_"}[split]
    if not (c["file"].startswith(prefix) and c["speaker_id"].startswith(prefix)):
        raise ProtocolError(f"ids do not match split {split!r}: {line!r}")
    if c["gender"] not in ("F", "M"):
        raise ProtocolError(f"bad gender {c['gender']!r}")

    extra = {"gender": c["gender"]}
    if c["codec"] != "-":
        extra.update(codec_id=c["codec"], codec_q=c["codec_q"], codec_seed=c["codec_seed"])
    if not is_bona:
        extra["attack_tag"] = c["attack_tag"]  # attacker adaptation condition (AC1-AC3)

    return MetadataRecord(
        sample_id=f"{DATASET}:{c['file']}",
        audio_path=f"{AUDIO_DIRS[split]}/{c['file']}.flac",
        language=language,
        speaker_id=c["speaker_id"],
        source_speaker_id=None,
        label=c["key"],
        attack_type=None,  # not in the protocol; needs a cited mapping from the database paper
        generator_id=None if is_bona else c["attack_label"],
        sample_rate=DECLARED_SAMPLE_RATE,
        codec=_codec_field(split, c["codec"], c["codec_q"], codec_names),
        channel_count=None,
        noise_condition=None,
        split=split,
        license=LICENSE,
        extra=extra,
    )


def iter_track1(
    protocol_dir: str | Path, split: str, language: str | None = None
) -> Iterator[MetadataRecord]:
    protocol_dir = Path(protocol_dir)
    codec_path = protocol_dir / CODEC_CONFIG_FILE
    codec_names = load_codec_names(codec_path) if codec_path.exists() else None
    with open(protocol_dir / TRACK1_FILES[split]) as fh:
        for lineno, line in enumerate(fh, 1):
            if not line.strip():
                continue
            try:
                yield parse_track1_line(line, split, codec_names, language)
            except ValueError as exc:
                raise ProtocolError(f"{TRACK1_FILES[split]}:{lineno}: {exc}") from exc


@dataclass(frozen=True, slots=True)
class EnrollmentEntry:
    split: str
    target_speaker_id: str
    audio_paths: tuple[str, ...]  # relative to dataset root


@dataclass(frozen=True, slots=True)
class TrialEntry:
    split: str
    target_speaker_id: str
    sample_id: str
    target_gender: str
    attack_label: str
    asv_key: str  # target | nontarget | spoof


def iter_enrollment(protocol_dir: str | Path, split: str) -> Iterator[EnrollmentEntry]:
    if split not in ("dev", "eval"):
        raise ValueError("track-2 enrollment exists only for dev and eval")
    path = Path(protocol_dir) / f"ASVspoof5.{split}.track_2.enroll.tsv"
    with open(path) as fh:
        for lineno, line in enumerate(fh, 1):
            parts = line.split()
            if not parts:
                continue
            if len(parts) != 2:
                raise ProtocolError(f"{path.name}:{lineno}: expected 2 columns: {line!r}")
            files = tuple(f for f in parts[1].split(",") if f)
            if not files:
                raise ProtocolError(f"{path.name}:{lineno}: no enrollment files")
            yield EnrollmentEntry(
                split, parts[0], tuple(f"{AUDIO_DIRS[split]}/{f}.flac" for f in files)
            )


def iter_trials(protocol_dir: str | Path, split: str) -> Iterator[TrialEntry]:
    if split not in ("dev", "eval"):
        raise ValueError("track-2 trials exist only for dev and eval")
    path = Path(protocol_dir) / f"ASVspoof5.{split}.track_2.trial.tsv"
    with open(path) as fh:
        for lineno, line in enumerate(fh, 1):
            parts = line.split()
            if not parts:
                continue
            if len(parts) != 5:
                raise ProtocolError(f"{path.name}:{lineno}: expected 5 columns: {line!r}")
            tgt, file, gender, attack, key = parts
            if key not in ASV_KEYS:
                raise ProtocolError(f"{path.name}:{lineno}: bad ASV key {key!r}")
            if (key == "spoof") != (attack != "bonafide"):
                raise ProtocolError(f"{path.name}:{lineno}: ASV key/attack inconsistent")
            yield TrialEntry(split, tgt, f"{DATASET}:{file}", gender, attack, key)
