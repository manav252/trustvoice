#!/usr/bin/env python
"""In-the-Wild through the app's own analysis path, reported with the held-out verdict report.

``scripts/veto_crosscorpus.py --corpus itw`` applied frozen thresholds to scores from the
official scorer (one padded 4 s crop per clip). The app does more: windows, median, phone-band
routing, calibrated three-way verdict. This script runs a seeded sample of the In-the-Wild 10 %
subset (``--per-label`` real and fake clips) through ``FileAnalyzer.analyze``, as the web page
analyses an upload. It reports ``verdict_report`` (docs/experiment_protocol.md §8) with
speaker-level intervals and the system fingerprint.

In-the-Wild is evaluation only (CC BY-SA 4.0 per the authors' card); audio stays in
``$TRUSTVOICE_DATA_ROOT/InTheWild``. Output (no audio):
``experiments/realworld/in_the_wild_app_path/{clips.tsv, results.json}``.

    TRUSTVOICE_DATA_ROOT=/data python scripts/itw_app_path.py [--per-label 300]
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from research.evaluation.verdict_metrics import verdict_report  # noqa: E402

IDS = ROOT / "experiments/baseline/aasist_pretrained/in_the_wild_subset10_seed1234.txt"
OUT = ROOT / "experiments/realworld/in_the_wild_app_path"
SEED = 1234


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--per-label", type=int, default=300)
    ap.add_argument("--threads", type=int, default=1)
    args = ap.parse_args()
    if not os.environ.get("TRUSTVOICE_DATA_ROOT"):
        raise SystemExit("set TRUSTVOICE_DATA_ROOT")
    data = Path(os.environ["TRUSTVOICE_DATA_ROOT"]) / "InTheWild"
    with (data / "meta.csv").open() as fh:
        meta = {r["file"]: r for r in csv.DictReader(fh)}
    subset = IDS.read_text().split()
    rng = random.Random(SEED)
    picked = []
    for lab in ("bona-fide", "spoof"):
        files = sorted(f for f in subset if meta[f]["label"] == lab)
        picked += sorted(rng.sample(files, min(args.per_label, len(files))))

    from research.inference.analyze import FileAnalyzer

    fa = FileAnalyzer(("aasist5",), threads=args.threads)
    OUT.mkdir(parents=True, exist_ok=True)
    rows, t0 = [], time.time()
    for i, f in enumerate(picked):
        a = fa.analyze(data / "wavs" / f)
        d = a.detectors[0]
        rows.append({
            "file": f, "speaker": meta[f]["speaker"],
            "key": "bonafide" if meta[f]["label"] == "bona-fide" else "spoof",
            "duration_s": a.duration_s, "n_windows": len(d.window_scores),
            "score": d.file_score, "llr": d.file_llr, "verdict": a.verdict,
            "band": a.channel["band"], "high_band_db": a.channel["high_band_db"],
        })  # fmt: skip
        if i % 100 == 0 or i == len(picked) - 1:
            print(f"{i + 1}/{len(picked)} clips ({time.time() - t0:.0f} s)", flush=True)
    with (OUT / "clips.tsv").open("w") as fh:
        keys = list(rows[0])
        fh.write("\t".join(keys) + "\n")
        fh.writelines("\t".join(str(r[k]) for k in keys) + "\n" for r in rows)

    def report(sel):
        return verdict_report(
            [r["key"] for r in sel],
            [r["verdict"] for r in sel],
            [r["speaker"] for r in sel],
            llr=[r["llr"] for r in sel],
        )

    result = {
        "experiment": "In-the-Wild through the app's analysis path (FileAnalyzer.analyze)",
        "dataset": "huggingface.co/datasets/mueller91/In-The-Wild, CC BY-SA 4.0 per card, "
        "evaluation only",
        "sample": {"from": str(IDS.relative_to(ROOT)), "seed": SEED, "per_label": args.per_label},
        "fingerprint": fa.fingerprint(),
        "report": report(rows),
        "routed_to_phone_calibration_pct": {
            k: round(
                100
                * sum(r["band"] == "narrowband" for r in rows if r["key"] == k)
                / max(1, sum(r["key"] == k for r in rows)),
                2,
            )
            for k in ("bonafide", "spoof")
        },  # fmt: skip
        "wall_s": round(time.time() - t0, 1),
    }
    (OUT / "results.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: result["report"][k] for k in ("n", "verdict_pct", "rates")}, indent=1))
    print("routed:", result["routed_to_phone_calibration_pct"])


if __name__ == "__main__":
    main()
