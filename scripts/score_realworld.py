#!/usr/bin/env python
"""Score a consented real-world recording set (test set T7) through the app's analysis path.

Protocol: ``docs/realworld_collection.md``. The set lives outside git, in
``$TRUSTVOICE_DATA_ROOT/realworld/<set>/``: the audio files and ``manifest.csv`` with columns

    file, participant, label, channel, device, language, generator, consent_id

- ``participant``: a pseudonymous id (``P01``), never a name or contact detail;
- ``label``: ``bonafide`` or ``spoof``; ``generator``: the TTS/cloning system for spoofs
  (empty for bona fide);
- ``channel``: how the audio travelled (``direct``, ``phone_call``, ``whatsapp_voice``, ...);
  ``device``: what recorded it (``laptop_mic``, ``android_phone``, ...);
- ``consent_id``: the signed consent form's id. Rows without one are refused.

Each clip goes through ``FileAnalyzer.analyze``, as the web page analyses an upload. Output,
with no audio and no file names (a clip is named by the first 12 hex of its sha256):
``experiments/realworld/<set>/{clips.tsv, results.json}``, with ``verdict_report``
(participant-level intervals) overall and per channel, and the system fingerprint.

This script never deletes or changes the audio. Deleting it after scoring, as the consent form
says, is the data owner's step.

    TRUSTVOICE_DATA_ROOT=/data python scripts/score_realworld.py --set pilot1
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from research.evaluation.verdict_metrics import verdict_report  # noqa: E402

COLUMNS = ("file", "participant", "label", "channel", "device", "language", "generator",
           "consent_id")  # fmt: skip
PSEUDONYM = re.compile(r"^[A-Za-z]{1,3}\d{1,4}$")  # P01, PX123


def read_manifest(set_dir: Path) -> list[dict[str, str]]:
    """Validated manifest rows. Raises ValueError on the first problem, naming the row."""
    with (set_dir / "manifest.csv").open(newline="") as fh:
        reader = csv.DictReader(fh)
        missing = set(COLUMNS) - set(reader.fieldnames or ())
        if missing:
            raise ValueError(f"manifest.csv lacks columns {sorted(missing)}")
        rows = [{k: (r[k] or "").strip() for k in COLUMNS} for r in reader]
    if not rows:
        raise ValueError("manifest.csv has no rows")
    seen = set()
    for i, r in enumerate(rows, start=2):  # line 1 is the header
        where = f"manifest.csv line {i}"
        if not r["consent_id"]:
            raise ValueError(f"{where}: no consent_id; clips without consent are not scored")
        if not PSEUDONYM.match(r["participant"]):
            raise ValueError(f"{where}: participant must be a pseudonymous id like P01")
        if r["label"] not in ("bonafide", "spoof"):
            raise ValueError(f"{where}: label must be bonafide or spoof")
        if (r["label"] == "spoof") != bool(r["generator"]):
            raise ValueError(f"{where}: generator is required for spoofs and empty for bona fide")
        if not r["channel"] or not r["device"]:
            raise ValueError(f"{where}: channel and device are required")
        if r["file"] in seen:
            raise ValueError(f"{where}: {r['file']} listed twice")
        seen.add(r["file"])
        if not (set_dir / r["file"]).is_file():
            raise ValueError(f"{where}: {r['file']} not found")
    return rows


def readable(path: Path, workdir: Path) -> tuple[Path, bool]:
    """``path`` if libsndfile reads it, else an ffmpeg-decoded 16-bit WAV in ``workdir`` (the
    web backend's rule). Returns (path to analyse, decoded with ffmpeg?)."""
    from research.preprocessing.audio_io import AudioLoadError, inspect_audio

    try:
        inspect_audio(path)
        return path, False
    except AudioLoadError:
        ffmpeg = shutil.which("ffmpeg")
        if not ffmpeg:
            raise ValueError(
                f"{path.name}: cannot decode (install ffmpeg for m4a/aac/webm)"
            ) from None
        wav = workdir / "decoded.wav"
        p = subprocess.run(
            [ffmpeg, "-nostdin", "-loglevel", "error", "-y", "-i", str(path),
             "-c:a", "pcm_s16le", str(wav)],
            capture_output=True, text=True, timeout=120,
        )  # fmt: skip
        if p.returncode != 0:
            raise ValueError(f"{path.name}: not a readable audio file") from None
        return wav, True


def score_rows(rows: list[dict[str, str]], set_dir: Path, analyzer) -> list[dict]:
    """One output row per clip, without the file name. Decoded copies live in a temporary
    folder that is removed afterwards; the originals are only read."""
    out = []
    with tempfile.TemporaryDirectory(prefix="trustvoice-t7-") as tmp:
        for r in rows:
            path = set_dir / r["file"]
            src, decoded = readable(path, Path(tmp))
            a = analyzer.analyze(src)
            d = a.detectors[0]
            out.append({
                "clip": hashlib.sha256(path.read_bytes()).hexdigest()[:12],
                "participant": r["participant"], "key": r["label"], "channel": r["channel"],
                "device": r["device"], "language": r["language"], "generator": r["generator"],
                "duration_s": a.duration_s, "score": d.file_score, "llr": d.file_llr,
                "verdict": a.verdict, "band": a.channel["band"],
                "high_band_db": a.channel["high_band_db"], "ffmpeg_decoded": decoded,
            })  # fmt: skip
    return out


def report(rows: list[dict], n_boot: int = 1000) -> dict:
    def rep(sel):
        return verdict_report(
            [r["key"] for r in sel], [r["verdict"] for r in sel],
            [r["participant"] for r in sel], llr=[r["llr"] for r in sel], n_boot=n_boot,
        )  # fmt: skip

    channels = sorted({r["channel"] for r in rows})
    return {
        "overall": rep(rows),
        "per_channel": {c: rep([r for r in rows if r["channel"] == c]) for c in channels},
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument(
        "--set", required=True, help="folder name under $TRUSTVOICE_DATA_ROOT/realworld"
    )
    ap.add_argument("--threads", type=int, default=2)
    args = ap.parse_args()
    if not os.environ.get("TRUSTVOICE_DATA_ROOT"):
        raise SystemExit("set TRUSTVOICE_DATA_ROOT")
    if not re.fullmatch(r"[A-Za-z0-9_-]+", args.set):
        raise SystemExit("--set: letters, digits, _ and - only")
    set_dir = Path(os.environ["TRUSTVOICE_DATA_ROOT"]) / "realworld" / args.set
    try:
        rows = read_manifest(set_dir)
    except ValueError as e:
        raise SystemExit(str(e)) from None

    from research.inference.analyze import FileAnalyzer

    fa = FileAnalyzer(("aasist5",), threads=args.threads)
    clips = score_rows(rows, set_dir, fa)
    out = ROOT / "experiments" / "realworld" / args.set
    out.mkdir(parents=True, exist_ok=True)
    with (out / "clips.tsv").open("w") as fh:
        keys = list(clips[0])
        fh.write("\t".join(keys) + "\n")
        fh.writelines("\t".join(str(c[k]) for k in keys) + "\n" for c in clips)
    result = {
        "experiment": f"T7 real-world recordings, set {args.set!r} (FileAnalyzer.analyze)",
        "protocol": "docs/realworld_collection.md",
        "fingerprint": fa.fingerprint(),
        **report(clips),
    }
    (out / "results.json").write_text(json.dumps(result, indent=2) + "\n")
    o = result["overall"]
    print(json.dumps({k: o[k] for k in ("n", "verdict_pct", "rates")}, indent=1))


if __name__ == "__main__":
    main()
