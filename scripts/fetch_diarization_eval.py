#!/usr/bin/env python
"""Fetch a few labelled conversations (about 0.4 GB) for scripts/diarization_eval.py.

Reads single recordings out of the Hugging Face parquet copies with range requests:
- vox_dev: the first 12 VoxConverse dev recordings (used to set the clustering threshold)
- vox_test: the first recording of 8 of the 11 VoxConverse test files (used once, for the result)
- ami_test: the first meeting of 2 AMI test files, single distant microphone
Both corpora are CC BY 4.0. Audio goes to $TRUSTVOICE_DATA_ROOT/diarization_eval, never to Git.
"""

from __future__ import annotations

import io
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "research/training")]

import pyarrow.parquet as pq  # noqa: E402
import ssl_cm as S  # noqa: E402

from research.paths import data_root  # noqa: E402

PLAN = {
    "vox_dev": [("voxconverse", "data/dev-00000-of-00005.parquet", 12)],
    "vox_test": [("voxconverse", f"data/test-{i:05d}-of-00011.parquet", 1) for i in range(8)],
    "ami_test": [("ami", f"sdm/test-{i:05d}-of-00003.parquet", 1) for i in range(2)],
}


def main() -> int:
    for split, sources in PLAN.items():
        out = data_root() / "diarization_eval" / split
        out.mkdir(parents=True, exist_ok=True)
        for repo, file, n in sources:
            ids = [f"{Path(file).name.split('-of-')[0]}_{i:02d}" for i in range(n)]
            if all((out / f"{k}.json").exists() for k in ids):
                continue
            url = f"{S.HF}/datasets/diarizers-community/{repo}/resolve/main/{file}"
            f = pq.ParquetFile(
                io.BufferedReader(S.RangeFile(url), 1 << 22), pre_buffer=False, buffer_size=1 << 22
            )
            for key, batch in zip(ids, f.iter_batches(batch_size=1), strict=False):
                r = batch.to_pylist()[0]
                (out / f"{key}.wav").write_bytes(r["audio"]["bytes"])
                segs = [list(s) for s in zip(r["timestamps_start"], r["timestamps_end"],
                                             r["speakers"], strict=True)]  # fmt: skip
                meta = {"source": f"{repo}/{file}", "name": r["audio"]["path"], "segments": segs}
                (out / f"{key}.json").write_text(json.dumps(meta))
                print(split, key, f"{len(r['audio']['bytes']) / 1e6:.0f} MB", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
