#!/usr/bin/env python
"""Download the DeepFilterNet3 weights (8 MB, MIT or Apache-2.0) into the data root.

TRUSTVOICE_DATA_ROOT=/data python scripts/fetch_deepfilternet.py
"""

from __future__ import annotations

import hashlib
import io
import sys
import urllib.request
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from research.enhancement.denoise import DFN_CKPT, DFN_URL, DFN_ZIP_SHA256, dfn_dir  # noqa: E402


def main() -> int:
    out = dfn_dir()
    if (out / DFN_CKPT).exists():
        print(f"already there: {out}")
        return 0
    data = urllib.request.urlopen(DFN_URL, timeout=120).read()
    got = hashlib.sha256(data).hexdigest()
    if got != DFN_ZIP_SHA256:
        print(f"checksum mismatch: {got}, expected {DFN_ZIP_SHA256}; nothing written")
        return 1
    out.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(io.BytesIO(data)) as z:  # members are all under DeepFilterNet3/
        z.extractall(out.parent)
    print(f"saved {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
