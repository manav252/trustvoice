#!/usr/bin/env python
"""Download the pinned XLS-R + AASIST ONNX model (1.26 GB) and verify its sha256.

python scripts/fetch_w2v2_aasist.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from research.models.antispoofing.w2v2_aasist import REVISION, fetch  # noqa: E402

if __name__ == "__main__":
    p = fetch()
    print(f"W2V2-AASIST ready at {p} (revision {REVISION})")
