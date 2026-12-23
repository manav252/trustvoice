#!/usr/bin/env python
"""Download the streaming GTCRN model (0.5 MB, MIT) into the data root.

TRUSTVOICE_DATA_ROOT=/data python scripts/fetch_gtcrn.py
"""

from __future__ import annotations

import hashlib
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from research.enhancement.live import GTCRN_SHA256, GTCRN_URL, gtcrn_path  # noqa: E402


def main() -> int:
    out = gtcrn_path()
    if out.exists():
        print(f"already there: {out}")
        return 0
    data = urllib.request.urlopen(GTCRN_URL, timeout=60).read()
    got = hashlib.sha256(data).hexdigest()
    if got != GTCRN_SHA256:
        print(f"checksum mismatch: {got}, expected {GTCRN_SHA256}; nothing written")
        return 1
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(data)
    print(f"saved {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
