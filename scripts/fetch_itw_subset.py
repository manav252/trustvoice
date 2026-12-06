#!/usr/bin/env python
"""Fetch a seeded subset of In-the-Wild without downloading the whole 8.2 GB ZIP.

In-the-Wild (Hugging Face ``mueller91/In-The-Wild``, CC BY-SA 4.0 per the authors' card;
evaluation only, never training) is one ZIP. A ZIP's directory sits at its end, so with HTTP
range requests we can read ``meta.csv`` and then only the members we sample. Per label
(bona fide / spoof), a seeded ``--fraction`` of the files is drawn.

Writes under ``$TRUSTVOICE_DATA_ROOT/InTheWild/`` (never in git): ``meta.csv``, ``wavs/<file>``,
and ``subset_seed1234.txt`` (one file name per line), plus the ZIP's size and member CRCs, which
``zipfile`` checks on every read.

    TRUSTVOICE_DATA_ROOT=/data python scripts/fetch_itw_subset.py [--fraction 0.1]
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import os
import random
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from indicsynth_pilot import RangeFile  # noqa: E402

URL = "https://huggingface.co/datasets/mueller91/In-The-Wild/resolve/main/release_in_the_wild.zip"
ZIP_SIZE = 8161489023  # from the Hub API, checked before reading
SEED = 1234


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--fraction", type=float, default=0.1)
    args = ap.parse_args()
    if not os.environ.get("TRUSTVOICE_DATA_ROOT"):
        raise SystemExit("set TRUSTVOICE_DATA_ROOT")
    out = Path(os.environ["TRUSTVOICE_DATA_ROOT"]) / "InTheWild"
    (out / "wavs").mkdir(parents=True, exist_ok=True)

    rf = RangeFile(URL)
    if rf.size != ZIP_SIZE:
        raise SystemExit(f"ZIP size {rf.size} != expected {ZIP_SIZE}: the release changed")
    zf = zipfile.ZipFile(io.BufferedReader(rf, buffer_size=1 << 20))
    names = {Path(n).name: n for n in zf.namelist() if not n.endswith("/")}
    meta_bytes = zf.read(names["meta.csv"])
    (out / "meta.csv").write_bytes(meta_bytes)
    rows = list(csv.DictReader(io.StringIO(meta_bytes.decode())))
    labels = sorted({r["label"] for r in rows})
    rng = random.Random(SEED)
    picked = []
    for lab in labels:
        files = sorted(r["file"] for r in rows if r["label"] == lab)
        picked += sorted(rng.sample(files, round(args.fraction * len(files))))
    (out / f"subset_seed{SEED}.txt").write_text("\n".join(picked) + "\n")
    for i, f in enumerate(picked):
        dest = out / "wavs" / f
        if not dest.exists():
            tmp = dest.with_suffix(".part")
            tmp.write_bytes(zf.read(names[f]))  # zipfile verifies the member CRC
            tmp.rename(dest)
        if i % 200 == 0 or i == len(picked) - 1:
            print(f"{i + 1}/{len(picked)} files", flush=True)
    info = {
        "source": URL,
        "zip_size": rf.size,
        "members": len(names),
        "meta_rows": len(rows),
        "labels": {lab: sum(r["label"] == lab for r in rows) for lab in labels},
        "seed": SEED,
        "fraction": args.fraction,
        "subset_size": len(picked),
    }
    (out / f"subset_seed{SEED}.json").write_text(json.dumps(info, indent=2) + "\n")
    print(json.dumps(info))


if __name__ == "__main__":
    main()
