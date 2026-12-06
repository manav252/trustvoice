#!/usr/bin/env python
"""EER (overall and per attack) for one or two AASIST-format score files, written to JSON.

One file:  pooled EER, per-attack EER (each attack vs all bona fide), and optionally the
           official ``calculate_tDCF_EER`` (EER %, min t-DCF) when ``--asv-scores`` is given.
Two files (``--compare``): restricts both to their common ids, checks keys agree, and reports
           EER for each on exactly the same trials, plus the score shift.

    python scripts/evaluate_scores.py --scores clean.txt --out results.json \
        [--asv-scores <LA asv eval scores>] [--compare mulaw.txt --names clean mulaw]
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from research.evaluation import asvspoof5_metrics  # noqa: E402
from research.evaluation.calibration import min_cllr  # noqa: E402
from research.evaluation.metrics import compute_eer  # noqa: E402


def _rel(p: Path) -> str:
    """Path relative to the repository when inside it (no machine paths in results)."""
    try:
        return str(p.resolve().relative_to(ROOT))
    except ValueError:
        return str(p)


def read_scores(path: Path) -> dict[str, tuple[str, str, float]]:
    out = {}
    for line in path.read_text().splitlines():
        utt, attack, key, score = line.split()
        if utt in out:
            raise SystemExit(f"{path}: duplicate id {utt}")
        out[utt] = (attack, key, float(score))
    return out


def summarise(rows: dict[str, tuple[str, str, float]]) -> dict:
    bona = np.array([s for _, k, s in rows.values() if k == "bonafide"])
    spoof = np.array([s for _, k, s in rows.values() if k == "spoof"])
    eer, thr = compute_eer(bona, spoof)
    by_attack = defaultdict(list)
    for a, k, s in rows.values():
        if k == "spoof":
            by_attack[a].append(s)
    per_attack = {
        a: {"n": len(v), "eer_percent": round(100 * compute_eer(bona, np.array(v))[0], 3)}
        for a, v in sorted(by_attack.items())
    }
    out = {
        "n_bonafide": int(bona.size),
        "n_spoof": int(spoof.size),
        "eer_percent": round(100 * eer, 4),
        "eer_threshold": round(thr, 6),
        "min_cllr_bits": round(min_cllr(bona, spoof), 4),
        "per_attack": per_attack,
    }
    if asvspoof5_metrics.PACKAGE_DIR.exists():
        t1 = asvspoof5_metrics.track1(bona, spoof)
        out["asvspoof5_track1_raw_scores"] = {
            "min_dcf": round(t1["min_dcf"], 4),
            "eer_percent": round(100 * t1["eer"], 4),
            "cllr_bits": round(t1["cllr_bits"], 4),
            "act_dcf": round(t1["act_dcf"], 4),
            "note": "cllr/act_dcf treat raw scores as LLRs (not calibrated)",
            "package_commit": t1["package_commit"],
        }
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--scores", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--asv-scores", type=Path, help="ASVspoof 2019 ASV score file for t-DCF")
    ap.add_argument("--compare", type=Path, help="second score file on (a superset of) same ids")
    ap.add_argument("--names", nargs=2, default=["a", "b"])
    ap.add_argument("--subset-ids", type=Path, help="restrict to these ids")
    args = ap.parse_args()

    a = read_scores(args.scores)
    if args.subset_ids:
        keep = set(args.subset_ids.read_text().split())
        missing = keep - a.keys()
        if missing:
            raise SystemExit(f"{len(missing)} subset ids missing from {args.scores}")
        a = {u: a[u] for u in keep}
    report: dict = {"scores": _rel(args.scores)}

    if args.compare:
        b = read_scores(args.compare)
        common = sorted(a.keys() & b.keys())
        if len(common) != len(b):
            raise SystemExit(f"{len(b) - len(common)} ids of {args.compare} not in {args.scores}")
        bad = [u for u in common if a[u][1] != b[u][1]]
        if bad:
            raise SystemExit(f"labels disagree for {len(bad)} ids, e.g. {bad[0]}")
        a = {u: a[u] for u in common}
        b = {u: b[u] for u in common}
        diff = np.array([b[u][2] - a[u][2] for u in common])
        report.update(
            n_common=len(common),
            **{args.names[0]: summarise(a), args.names[1]: summarise(b)},
            score_shift={
                "mean": round(float(diff.mean()), 4),
                "median": round(float(np.median(diff)), 4),
                "mean_bonafide": round(
                    float(np.mean([b[u][2] - a[u][2] for u in common if a[u][1] == "bonafide"])), 4
                ),
                "mean_spoof": round(
                    float(np.mean([b[u][2] - a[u][2] for u in common if a[u][1] == "spoof"])), 4
                ),
            },
        )
    else:
        report.update(summarise(a))
        if args.asv_scores:
            from research.models.antispoofing.aasist import OfficialAASIST

            m = OfficialAASIST("AASIST")
            off_eer, tdcf = m.calculate_tdcf_eer(
                args.scores, args.asv_scores, args.out.with_suffix(".official.txt")
            )
            report["official"] = {"eer_percent": round(off_eer, 4), "min_tdcf": round(tdcf, 4)}

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k != "per_attack"}, indent=1)[:3000])
    return 0


if __name__ == "__main__":
    sys.exit(main())
