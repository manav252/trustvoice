#!/usr/bin/env python
"""Predictions on the Podonos audio deepfake detection benchmark, in its submission format.

The benchmark (github.com/podonos/audio-dfd-benchmark, code MIT, data "for research and
benchmarking purposes only") publishes 4,524 clips per track with hidden labels: ``dataset``
(studio, six formats), ``dataset_8k_nb`` (narrowband phone codecs) and ``dataset_16k_wb``
(wideband mobile codecs). Scores come only from Podonos, who score an emailed
``predictions.csv`` (``filename,label,latency_ms,audio_duration_sec``); this script cannot
compute accuracy.

Each clip is downloaded, decoded to 16 kHz mono with ffmpeg (as the benchmark's own
``scripts/convert_audio.py`` does for open-source detectors), scored through
``FileAnalyzer.analyze`` exactly as the app does, and deleted, so disk use stays small.
Label: "fake" when the calibrated log-likelihood ratio is above 0, else "real". latency_ms is
the analysis time on this machine's CPU (decoding excluded, model load excluded).

Output (no audio): ``experiments/podonos/<track>/predictions.csv`` (submission format) and
``scores.tsv`` (raw scores and the app's three-way verdict). Re-running resumes.

    python scripts/podonos_predict.py --track dataset [--limit 100]
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

REPO = "podonos/audio-dfd-benchmark"
TREE = f"https://api.github.com/repos/{REPO}/git/trees/main?recursive=1"
RAW = f"https://raw.githubusercontent.com/{REPO}/main/"
TRACKS = ("dataset", "dataset_8k_nb", "dataset_16k_wb")


def file_list(track: str, listing: Path | None) -> list[str]:
    if listing:
        names = [x.strip() for x in listing.read_text().splitlines() if x.strip()]
    else:
        names = [t["path"] for t in json.load(urllib.request.urlopen(TREE, timeout=120))["tree"]]
    names = [n.split("/", 1)[1] for n in names if n.startswith(track + "/") and n.count("/") == 1]
    return sorted(names, key=lambda n: int(n.split(".")[0]))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--track", choices=TRACKS, default="dataset")
    ap.add_argument("--listing", type=Path, help="file with repo paths (e.g. git ls-tree output)")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()

    out = ROOT / "experiments/podonos" / args.track
    out.mkdir(parents=True, exist_ok=True)
    names = file_list(args.track, args.listing)
    if args.limit:
        names = names[: args.limit]
    scores_path = out / "scores.tsv"
    done = set()
    if scores_path.exists():
        done = {ln.split("\t")[0] for ln in scores_path.read_text().splitlines()[1:]}
    else:
        scores_path.write_text(
            "filename\tlabel\tlatency_ms\taudio_duration_sec\tscore\tllr\tverdict\tband\n"
        )

    from research.inference.analyze import FileAnalyzer

    fa = FileAnalyzer(("aasist5",), threads=args.threads)
    tmp = Path(tempfile.mkdtemp(prefix="podonos_"))
    t0, n_new = time.time(), 0
    with scores_path.open("a") as fh:
        for name in names:
            if name in done:
                continue
            src, wav = tmp / name, tmp / "clip.wav"
            url = RAW + f"{args.track}/{name}"
            src.write_bytes(urllib.request.urlopen(url, timeout=120).read())
            subprocess.run(
                ["ffmpeg", "-v", "error", "-y", "-i", str(src)]
                + ["-ac", "1", "-ar", "16000", str(wav)],
                check=True,
            )
            t = time.perf_counter()
            a = fa.analyze(wav)
            ms = (time.perf_counter() - t) * 1000
            d = a.detectors[0]
            label = "fake" if d.file_llr > 0 else "real"
            fh.write(
                f"{name}\t{label}\t{ms:.1f}\t{a.duration_s}\t{d.file_score:.5f}\t{d.file_llr:.4f}"
                f"\t{a.verdict}\t{a.channel['band']}\n"
            )
            fh.flush()
            src.unlink()
            wav.unlink()
            n_new += 1
            if n_new % 100 == 0:
                print(f"{n_new} new clips ({time.time() - t0:.0f} s)", flush=True)
    tmp.rmdir()

    rows = [ln.split("\t") for ln in scores_path.read_text().splitlines()[1:]]
    rows.sort(key=lambda r: int(r[0].split(".")[0]))
    with (out / "predictions.csv").open("w") as fh:
        fh.write("filename,label,latency_ms,audio_duration_sec\n")
        fh.writelines(f"{r[0]},{r[1]},{r[2]},{r[3]}\n" for r in rows)
    fake = sum(r[1] == "fake" for r in rows)
    print(f"{len(rows)} clips; predicted fake {fake} ({100 * fake / max(len(rows), 1):.1f} %); "
          "the true split is 50/50")  # fmt: skip


if __name__ == "__main__":
    main()
