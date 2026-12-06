#!/usr/bin/env python
"""Cross-corpus check of the exploratory A12 veto rule on ASVspoof 2019 LA eval (existing scores).

The rules (``scripts/a12_analysis.py``, ``veto_rule``) were fitted on ASVspoof 5 dev_calibration:
aasist5's three-way band, plus "synthetic" when the 2019-trained AASIST is below its q-th
percentile on ASVspoof 5 calibration bona fide. Here the frozen raw-score thresholds are applied,
unchanged, to the ASVspoof 2019 LA eval trials that both detectors scored (aasist5: the seeded
10 % subset). Nothing is refitted.

What this can and cannot show:

- whether the false alarm budget on real speech carries over to another corpus;
- how the veto changes detection of the LA eval attacks (A07-A19).
- It is **not** an unseen-attack test for the veto: the 2019 AASIST was trained on ASVspoof 2019
  LA train, the same corpus (the LA README describes eval A16 and A19 exactly as train A04 and
  A06), so its contribution here is optimistic. aasist5 has never seen this corpus.

Output: ``experiments/fusion/asvspoof2019_la_eval_veto/results.json``.

    TRUSTVOICE_DATA_ROOT=/data python scripts/veto_crosscorpus.py
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import calibrate_fuse as cf  # noqa: E402

from research.evaluation.bootstrap import cluster_bootstrap  # noqa: E402

A5 = "experiments/baseline/aasist_asvspoof5_pretrained/asvspoof2019_la_eval_subset10/scores.txt"
A1 = "experiments/baseline/aasist_pretrained/asvspoof2019_la_eval/scores.txt"
RULES = "experiments/fusion/asvspoof5_dev_a12/results.json"
OUT = ROOT / "experiments/fusion/asvspoof2019_la_eval_veto/results.json"
LABELS = ("genuine", "inconclusive", "synthetic")


def main() -> None:
    data = Path(os.environ.get("TRUSTVOICE_DATA_ROOT", "")) / "ASVspoof2019" / "LA"
    proto = data / "ASVspoof2019_LA_cm_protocols" / "ASVspoof2019.LA.cm.eval.trl.txt"
    if not proto.exists():
        raise SystemExit("set TRUSTVOICE_DATA_ROOT (needs ASVspoof2019/LA protocols)")
    meta = {}
    for line in proto.read_text().splitlines():
        f = line.split()
        meta[f[1]] = (f[0], f[3] if f[4] == "spoof" else "bonafide")
    a5, a1 = cf.read_cm(ROOT / A5), cf.read_cm(ROOT / A1)
    utts = sorted(set(a5) & set(a1))
    att = np.array([meta[u][1] for u in utts])
    spk = np.array([meta[u][0] for u in utts])
    is_b = att == "bonafide"
    s5 = np.array([a5[u][1] for u in utts])
    s1 = np.array([a1[u][1] for u in utts])
    rules = json.loads((ROOT / RULES).read_text())["veto_rule"]
    attacks = sorted(set(att[~is_b]))

    out_rules = {}
    for name, r in rules.items():
        if not name.startswith("veto_"):
            continue
        syn = s5 < r["aasist5_synthetic_below_raw"]
        if r["aasist_veto_below_raw"] is not None:
            syn |= s1 < r["aasist_veto_below_raw"]
        gen = (s5 >= r["genuine_at_or_above_raw"]) & ~syn
        v = np.where(syn, "synthetic", np.where(gen, "genuine", "inconclusive"))

        def stat(ix, v=v):
            b, s = ix[is_b[ix]], ix[~is_b[ix]]
            return {
                "bonafide_called_synthetic_pct": 100 * float((v[b] == "synthetic").mean()),
                "bonafide_called_genuine_pct": 100 * float((v[b] == "genuine").mean()),
                "spoof_detected_pct": 100 * float((v[s] == "synthetic").mean()),
                "spoof_called_genuine_pct": 100 * float((v[s] == "genuine").mean()),
            }

        out_rules[name] = {
            "bonafide": {c: round(100 * float((v[is_b] == c).mean()), 2) for c in LABELS},
            "spoof": {c: round(100 * float((v[~is_b] == c).mean()), 2) for c in LABELS},
            "per_attack": {
                a: {
                    "detected_pct": round(100 * float((v[att == a] == "synthetic").mean()), 2),
                    "called_genuine_pct": round(100 * float((v[att == a] == "genuine").mean()), 2),
                }
                for a in attacks
            },
            "bootstrap": cluster_bootstrap(spk, stat, n_boot=1000),
        }
        b = out_rules[name]["bootstrap"]
        print(name, {k: (x["value"], x["ci95"]) for k, x in b.items()}, flush=True)

    out = {
        "experiment": "cross-corpus check of the A12 veto rules on ASVspoof 2019 LA eval",
        "scores": {"aasist5": A5, "aasist": A1},
        "rules_from": RULES,
        "n": {"bonafide": int(is_b.sum()), "spoof": int((~is_b).sum()),
              "speakers": int(np.unique(spk).size)},  # fmt: skip
        "caveat": "the 2019 AASIST was trained on ASVspoof 2019 LA train (same corpus); not an "
        "unseen-attack test for the veto. Thresholds frozen from ASVspoof 5 dev_calibration.",
        "bootstrap_method": "speaker-level, 1000 resamples",
        "rules": out_rules,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main()
