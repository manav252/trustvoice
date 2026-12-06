#!/usr/bin/env python
"""Download the pinned SpeechBrain ECAPA-TDNN snapshot and verify it.

HF_HUB_DISABLE_XET=1 python scripts/fetch_ecapa.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from research.models.speaker.ecapa import REVISION, fetch  # noqa: E402

if __name__ == "__main__":
    d = fetch()
    print(f"ECAPA-TDNN ready at {d} (revision {REVISION})")
