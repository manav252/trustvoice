#!/usr/bin/env python
"""Make cloned-voice spoof clips of a consenting participant for test set T7 (Qwen3-TTS).

Protocol: ``docs/realworld_collection.md``. The participant records the reference sentence
(line ``R`` of ``datasets/realworld/sentences_en.txt``) once; this script clones their voice
from it and renders sentences 01-10, the same text they record as real clips. Real and fake
then differ only in source.

Writes into ``$TRUSTVOICE_DATA_ROOT/realworld/<set>/`` (outside git): one WAV per sentence
(``<participant>_qwen3tts_<nn>.wav``) and the matching rows of ``manifest.csv``
(label ``spoof``, channel ``direct``, device ``generated``, generator with model revision),
plus ``<participant>_qwen3tts.json`` recording how they were made. Existing files are never
overwritten. Clips without a consent id are refused, as in ``score_realworld.py``.

Runs in its own environment (Qwen3-TTS pins its own transformers):

    uv venv -p 3.11 ~/venvs/qwen-tts && uv pip install --python ~/venvs/qwen-tts/bin/python \
        qwen-tts==0.1.1
    TRUSTVOICE_DATA_ROOT=/data ~/venvs/qwen-tts/bin/python scripts/make_clone_set.py \
        --set pilot1 --participant P01 --consent-id C001 --reference p01_reference.wav

Generator: Qwen3-TTS-12Hz-0.6B-Base (Apache-2.0), Hu et al. 2026, arXiv 2601.15621. Supports 10
languages, not Hindi.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SENTENCES = ROOT / "datasets" / "realworld" / "sentences_en.txt"
MODEL_ID = "Qwen/Qwen3-TTS-12Hz-0.6B-Base"
MODEL_REVISION = "5d83992436eae1d760afd27aff78a71d676296fc"
GENERATOR = f"qwen3-tts-12hz-0.6b-base@{MODEL_REVISION[:7]}"
COLUMNS = ("file", "participant", "label", "channel", "device", "language", "generator",
           "consent_id")  # fmt: skip
PSEUDONYM = re.compile(r"^[A-Za-z]{1,3}\d{1,4}$")


def read_sentences(path: Path = SENTENCES) -> dict[str, str]:
    """{'R': reference text, '01': ..., '10': ...} from the tab-separated list."""
    out = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip() and not line.startswith("#"):
            key, text = line.split("\t", 1)
            out[key] = text.strip()
    if "R" not in out:
        raise ValueError(f"{path}: no reference sentence (line starting with R)")
    return out


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def plan(set_dir: Path, participant: str, keys: list[str]) -> list[tuple[str, Path]]:
    """(sentence key, output path) per clip; refuses to overwrite anything."""
    out = [(k, set_dir / f"{participant.lower()}_qwen3tts_{k}.wav") for k in keys]
    exists = [p.name for _, p in out if p.exists()]
    if exists:
        raise SystemExit(f"refusing to overwrite existing clips: {exists}")
    return out


def append_manifest(set_dir: Path, rows: list[dict[str, str]]) -> None:
    path = set_dir / "manifest.csv"
    new = not path.exists()
    if not new:
        with path.open(newline="") as fh:
            have = {r["file"] for r in csv.DictReader(fh)}
        dup = [r["file"] for r in rows if r["file"] in have]
        if dup:
            raise SystemExit(f"manifest.csv already lists {dup}")
    with path.open("a", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=COLUMNS)
        if new:
            w.writeheader()
        w.writerows(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--set", required=True, help="folder name under realworld/")
    ap.add_argument("--participant", required=True, help="pseudonymous id, e.g. P01")
    ap.add_argument("--consent-id", required=True, help="the signed consent form's id")
    ap.add_argument("--reference", required=True, help="reference recording, in the set folder")
    ap.add_argument("--reference-text", help="transcript of the reference (default: sentence R)")
    ap.add_argument(
        "--x-vector-only",
        action="store_true",
        help="clone from the speaker embedding only, no transcript (lower quality)",
    )
    ap.add_argument("--language", default="English", help="Qwen3-TTS language name")
    ap.add_argument("--lang-code", default="en", help="manifest language code")
    ap.add_argument("--sentences", nargs="*", help="keys to render (default: all but R)")
    ap.add_argument("--model-dir", type=Path, help="local copy of the pinned model")
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--threads", type=int, default=os.cpu_count())
    args = ap.parse_args()

    if not PSEUDONYM.match(args.participant):
        raise SystemExit("participant must be a pseudonymous id like P01")
    if not args.consent_id.strip():
        raise SystemExit("a consent id is required")
    base = os.environ.get("TRUSTVOICE_DATA_ROOT")
    if not base:
        raise SystemExit("set TRUSTVOICE_DATA_ROOT")
    set_dir = Path(base) / "realworld" / args.set
    ref = set_dir / args.reference
    if not ref.is_file():
        raise SystemExit(f"{ref}: reference recording not found")
    text = read_sentences()
    keys = args.sentences or [k for k in text if k != "R"]
    unknown = [k for k in keys if k not in text or k == "R"]
    if unknown:
        raise SystemExit(f"unknown sentence keys: {unknown}")
    todo = plan(set_dir, args.participant, keys)
    ref_text = args.reference_text or text["R"]

    import soundfile as sf
    import torch
    from qwen_tts import Qwen3TTSModel

    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    model_dir = args.model_dir or Path(base) / "models" / "qwen3_tts_0.6b_base"
    src = str(model_dir) if model_dir.exists() else MODEL_ID
    kw = {} if model_dir.exists() else {"revision": MODEL_REVISION}
    t0 = time.time()
    model = Qwen3TTSModel.from_pretrained(src, device_map="cpu", dtype=torch.float32, **kw)
    print(f"model loaded in {time.time() - t0:.0f} s", flush=True)

    rows, made = [], []
    for k, out in todo:
        t1 = time.time()
        wavs, sr = model.generate_voice_clone(
            text=text[k],
            language=args.language,
            ref_audio=str(ref),
            ref_text=None if args.x_vector_only else ref_text,
            x_vector_only_mode=args.x_vector_only,
        )
        sf.write(out, wavs[0], sr)
        secs = len(wavs[0]) / sr
        print(f"{out.name}: {secs:.1f} s of audio in {time.time() - t1:.0f} s", flush=True)
        rows.append({
            "file": out.name, "participant": args.participant, "label": "spoof",
            "channel": "direct", "device": "generated", "language": args.lang_code,
            "generator": GENERATOR, "consent_id": args.consent_id,
        })  # fmt: skip
        made.append({"file": out.name, "sentence": k, "sha256": sha256(out),
                     "sample_rate": sr, "duration_s": round(secs, 3)})  # fmt: skip
    append_manifest(set_dir, rows)
    record = set_dir / f"{args.participant.lower()}_qwen3tts.json"
    if record.exists():
        record = record.with_name(f"{record.stem}_{int(time.time())}.json")
    record.write_text(json.dumps({
        "generator": GENERATOR, "model": MODEL_ID, "revision": MODEL_REVISION,
        "licence": "Apache-2.0", "mode": "voice clone (generate_voice_clone)",
        "reference_sha256": sha256(ref),
        "reference_text": "none (x-vector only)" if args.x_vector_only
        else "sentence R" if not args.reference_text else "given",
        "language": args.language, "seed": args.seed, "device": "cpu float32",
        "consent_id": args.consent_id, "clips": made,
    }, indent=2) + "\n")  # fmt: skip
    print(f"{len(made)} clips written to {set_dir}; manifest rows appended")


if __name__ == "__main__":
    main()
