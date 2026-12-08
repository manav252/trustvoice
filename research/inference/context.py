"""Where a recording sits against the data the detector's calibration was fitted on.

Trivial features (duration, loudness, pauses) of the uploaded recording, set against the real
and fake distributions of the ASVspoof 5 ``dev_calibration`` speakers
(``experiments/shortcuts/reference.json``, from ``scripts/build_shortcut_reference.py``).
Motivated by arXiv 2612.07089: features like these partly separate real from fake in common
datasets, so a recording far outside the real range is a reason to trust the score less. The
values are measured on the recording as uploaded, before the level correction.

This is context for the reader, not part of the verdict.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from research.evaluation.shortcuts import clip_features

ROOT = Path(__file__).resolve().parents[2]
REFERENCE = "experiments/shortcuts/reference.json"


def load_reference(root: Path = ROOT) -> dict | None:
    p = root / REFERENCE
    return json.loads(p.read_text()) if p.exists() else None


def recording_context(wav: np.ndarray, sr: int, ref: dict | None) -> dict | None:
    """-> {"source", "n", "features": [{key, label, unit, value, position, ...reference}]}.

    ``position`` is ``below`` / ``above`` when the value is outside the real clips' 1st..99th
    percentile, ``in_range`` otherwise, ``unknown`` when the feature is undefined (silence)."""
    if ref is None:
        return None
    vals = clip_features(wav, sr)
    out = []
    for key, d in ref["features"].items():
        v = vals[key]
        lo, hi = d["real_range"]
        if not math.isfinite(v):
            pos, v = "unknown", None
        else:
            pos = "below" if v < lo else "above" if v > hi else "in_range"
            v = round(float(v), 4)
        out.append({"key": key, "value": v, "position": pos, **d})
    return {"source": ref["source"], "n": ref["n"], "features": out}
