#!/usr/bin/env python
"""Reference distributions for the app's "where your recording sits" panel.

For a few trivial features (duration, loudness, silence ratio) this writes the real and fake
histograms of the ASVspoof 5 ``dev_calibration`` speakers, the same speakers the deployed
calibration is fitted on, from ``experiments/shortcuts/asvspoof5_dev_subset10/features.tsv``
(``scripts/shortcut_audit.py``). The app marks an uploaded recording's value on them and warns
when it lies outside the range of the real clips (1st..99th percentile).

The band-rule EER beside each feature (on the same speakers) says how much the feature alone
separates the classes in this data: near 50 % means it does not.

Output: ``experiments/shortcuts/reference.json``.

    python scripts/build_shortcut_reference.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from research.evaluation.shortcuts import band_rule_eer  # noqa: E402

SRC = ROOT / "experiments/shortcuts/asvspoof5_dev_subset10/features.tsv"
OUT = ROOT / "experiments/shortcuts/reference.json"
PART = "dev_calibration"
N_BINS = 30
SHOWN = {
    "duration_s": ("Duration", "s"),
    "lufs": ("Loudness", "LUFS"),
    "sil_ratio": ("Pauses", "share of silent frames"),
}


def main() -> None:
    lines = SRC.read_text().splitlines()
    head = lines[0].split("\t")
    rows = [dict(zip(head, ln.split("\t"), strict=True)) for ln in lines[1:]]
    rows = [r for r in rows if r["part"] == PART]
    bona = np.array([r["key"] == "bonafide" for r in rows])
    feats = {}
    for f, (label, unit) in SHOWN.items():
        v = np.array([float(r[f]) for r in rows])
        ok = np.isfinite(v)
        lo, hi = np.percentile(v[ok], [0.5, 99.5])
        edges = np.linspace(lo, hi, N_BINS + 1)
        hist = {}
        for name, m in (("real", bona), ("fake", ~bona)):
            h, _ = np.histogram(np.clip(v[ok & m], lo, hi), bins=edges)
            hist[name] = [round(float(c), 5) for c in h / max((ok & m).sum(), 1)]
        eer, _ = band_rule_eer(v[ok], bona[ok])
        p01, p99 = np.percentile(v[ok & bona], [1, 99])
        feats[f] = {
            "label": label,
            "unit": unit,
            "edges": [round(float(e), 4) for e in edges],
            **hist,
            "real_range": [round(float(p01), 4), round(float(p99), 4)],
            "band_rule_eer_percent": round(100 * eer, 1),
        }
    OUT.write_text(json.dumps({
        "source": f"{SRC.relative_to(ROOT)} ({PART} speakers)",
        "note": "Share of clips per bin, each class normalised to its own total; values outside "
                "the 0.5..99.5 % range are counted in the end bins.",
        "n": {"real": int(bona.sum()), "fake": int((~bona).sum())},
        "features": feats,
    }, indent=1) + "\n")  # fmt: skip
    print(f"wrote {OUT.relative_to(ROOT)}: n={int(bona.sum())} real, {int((~bona).sum())} fake")
    for f, d in feats.items():
        print(f"  {f:10s} real range {d['real_range']}  band EER {d['band_rule_eer_percent']} %")


if __name__ == "__main__":
    main()
