#!/usr/bin/env python
"""Hindi pilot: the app's verdicts on IndicSynth Hindi synthetic speech (spoof side only).

IndicSynth (Hugging Face ``vdivyasharma/IndicSynth``, CC BY-NC 4.0, research use) stores each
language as parquet shards of 100-clip row groups. Instead of downloading the 56 GB Hindi set,
this script:

1. profiles every shard's metadata columns with HTTP range requests (no audio);
2. draws a seeded sample of row groups, balanced over the generators and spread over shards
   (the dataset lists XTTS v2, VITS and FreeVC24, but profiling found no VITS clips in the Hindi
   metadata: 101,188 XTTS v2 and 104,650 FreeVC24 clips, so the VITS slot draws nothing), and
   downloads only those row groups (cached under
   ``$TRUSTVOICE_DATA_ROOT/IndicSynth/Hindi/sample/``, never in git);
3. runs every clip through ``FileAnalyzer.analyze`` exactly as the app does (original file
   bytes, mono, 16 kHz, windows, median, phone-band routing, calibrated three-way verdict).

Output (no audio): ``experiments/hindi/indicsynth_pilot/`` with per-clip scores and a summary
per generator, with 95 % bootstrap intervals over target speakers. Only spoofs are measured:
genuine Hindi (Kathbath, gated) is needed for false alarms on real Hindi voices.

    TRUSTVOICE_DATA_ROOT=/data python scripts/indicsynth_pilot.py [--groups-per-generator 4]
"""

from __future__ import annotations

import argparse
import io
import json
import os
import random
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from research.evaluation.bootstrap import cluster_bootstrap  # noqa: E402

REPO = "vdivyasharma/IndicSynth"
API = f"https://huggingface.co/api/datasets/{REPO}/tree/main/Hindi"
FILE = f"https://huggingface.co/datasets/{REPO}/resolve/main/{{path}}"
META_COLS = ["Generative Model", "Source Speaker_ID", "Target Speaker ID", "Gender"]
OUT = ROOT / "experiments/hindi/indicsynth_pilot"
SEED = 1234


class RangeFile(io.RawIOBase):
    """Read-only, seekable view of a remote file through HTTP Range requests."""

    def __init__(self, url: str):
        req = urllib.request.Request(url, method="HEAD")
        with urllib.request.urlopen(req, timeout=60) as r:
            self.url, self.size = r.geturl(), int(r.headers["Content-Length"])
        self.pos = 0

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, off, whence=0):
        self.pos = {0: off, 1: self.pos + off, 2: self.size + off}[whence]
        return self.pos

    def readinto(self, b):
        n = min(len(b), self.size - self.pos)
        if n <= 0:
            return 0
        for attempt in range(5):
            try:
                req = urllib.request.Request(
                    self.url, headers={"Range": f"bytes={self.pos}-{self.pos + n - 1}"}
                )
                with urllib.request.urlopen(req, timeout=120) as r:
                    data = r.read()
                break
            except OSError:
                if attempt == 4:
                    raise
                time.sleep(5 * (attempt + 1))
        b[: len(data)] = data
        self.pos += len(data)
        return len(data)


def shards() -> list[str]:
    with urllib.request.urlopen(API, timeout=60) as r:
        return sorted(x["path"] for x in json.load(r) if x["path"].endswith(".parquet"))


def profile(paths: list[str], cache: Path) -> list[dict]:
    import pyarrow.parquet as pq

    if cache.exists():
        return json.loads(cache.read_text())
    rows = []
    for i, p in enumerate(paths):
        f = pq.ParquetFile(RangeFile(FILE.format(path=p)))
        for g in range(f.metadata.num_row_groups):
            t = f.read_row_group(g, columns=META_COLS).to_pydict()
            rows.append({
                "shard": p, "row_group": g, "n": len(t["Generative Model"]),
                "generators": sorted(set(t["Generative Model"])),
                "target_speakers": sorted({int(x) for x in t["Target Speaker ID"]}),
            })  # fmt: skip
        print(f"profiled {i + 1}/{len(paths)} shards", flush=True)
    cache.write_text(json.dumps(rows))
    return rows


def sample_groups(prof: list[dict], per_gen: int) -> list[dict]:
    """Seeded: per generator, row groups from distinct shards (single-generator groups only)."""
    rng = random.Random(SEED)
    picked = []
    for gen in ("xtts_v2", "vits", "freevc24"):
        cands = [r for r in prof if r["generators"] == [gen]]
        by_shard: dict[str, list[dict]] = {}
        for r in cands:
            by_shard.setdefault(r["shard"], []).append(r)
        chosen_shards = rng.sample(sorted(by_shard), min(per_gen, len(by_shard)))
        picked += [rng.choice(by_shard[s]) for s in chosen_shards]
    return picked


def fetch_group(g: dict, cache_dir: Path):
    import pyarrow.parquet as pq

    out = cache_dir / f"{Path(g['shard']).stem}_rg{g['row_group']:03d}.parquet"
    if not out.exists():
        f = pq.ParquetFile(RangeFile(FILE.format(path=g["shard"])))
        pq.write_table(f.read_row_group(g["row_group"]), out)
    return pq.read_table(out).to_pylist(), out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--groups-per-generator", type=int, default=4)
    ap.add_argument("--clips-per-group", type=int, default=50)
    ap.add_argument("--threads", type=int, default=2)
    args = ap.parse_args()
    data = Path(os.environ.get("TRUSTVOICE_DATA_ROOT", "")) / "IndicSynth" / "Hindi"
    if not os.environ.get("TRUSTVOICE_DATA_ROOT"):
        raise SystemExit("set TRUSTVOICE_DATA_ROOT")
    (data / "sample").mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    prof = profile(shards(), data / "profile.json")
    groups = sample_groups(prof, args.groups_per_generator)

    import soundfile as sf

    from research.inference.analyze import FileAnalyzer

    fa = FileAnalyzer(("aasist5",), threads=args.threads)
    rng = random.Random(SEED)
    clips = []
    tmpdir = Path(tempfile.mkdtemp(prefix="indicsynth_"))
    for g in groups:
        rows, cached = fetch_group(g, data / "sample")
        idx = sorted(rng.sample(range(len(rows)), min(args.clips_per_group, len(rows))))
        for i in idx:
            r = rows[i]
            tmp = tmpdir / "clip.wav"
            tmp.write_bytes(r["audio"]["bytes"])
            info = sf.info(tmp)
            a = fa.analyze(tmp)
            d = a.detectors[0]
            clips.append({
                "id": f"{cached.stem}/{i}", "generator": r["Generative Model"],
                "target_speaker": int(r["Target Speaker ID"]), "gender": r["Gender"],
                "sample_rate": info.samplerate, "duration_s": round(info.duration, 3),
                "score": d.file_score, "llr": d.file_llr, "vote": d.vote, "verdict": a.verdict,
                "band": a.channel["band"], "high_band_db": a.channel["high_band_db"],
            })  # fmt: skip
            tmp.unlink()
        print(f"{len(clips)} clips scored ({time.time() - t0:.0f} s)", flush=True)
    tmpdir.rmdir()

    with (OUT / "clips.tsv").open("w") as fh:
        keys = list(clips[0])
        fh.write("\t".join(keys) + "\n")
        fh.writelines("\t".join(str(c[k]) for k in keys) + "\n" for c in clips)

    def summary(sel: list[dict]) -> dict:
        v = np.array([c["verdict"] for c in sel])
        spk = np.array([c["target_speaker"] for c in sel])

        def stat(idx):
            return {
                "likely_synthetic_pct": 100 * float((v[idx] == "likely synthetic").mean()),
                "likely_genuine_pct": 100 * float((v[idx] == "likely genuine").mean()),
            }

        return {
            "n_clips": len(sel),
            "n_target_speakers": int(np.unique(spk).size),
            "verdicts_pct": {k: round(100 * float((v == k).mean()), 2)
                             for k in ("likely genuine", "inconclusive", "likely synthetic")},
            "routed_to_phone_calibration_pct": round(
                100 * float(np.mean([c["band"] == "narrowband" for c in sel])), 2),
            "median_score": round(float(np.median([c["score"] for c in sel])), 4),
            "sample_rates": sorted({c["sample_rate"] for c in sel}),
            "median_duration_s": round(float(np.median([c["duration_s"] for c in sel])), 2),
            "bootstrap": cluster_bootstrap(spk, stat, n_boot=1000),
        }  # fmt: skip

    gens = sorted({c["generator"] for c in clips})
    result = {
        "experiment": "IndicSynth Hindi pilot: app verdicts on synthetic Hindi speech",
        "dataset": f"huggingface.co/datasets/{REPO} (Hindi), CC BY-NC 4.0, research use",
        "note": "spoof side only; no genuine Hindi yet (Kathbath is gated)",
        "sample": {"seed": SEED, "groups_per_generator": args.groups_per_generator,
                   "clips_per_group": args.clips_per_group,
                   "row_groups": [f"{g['shard']}#rg{g['row_group']}" for g in groups],
                   "profile": {"shards": len({r['shard'] for r in prof}),
                               "row_groups": len(prof), "clips": sum(r["n"] for r in prof)}},
        "detector": "aasist5 via research.inference.analyze.FileAnalyzer.analyze (app path)",
        "reference_asvspoof5_dev_report_spoofs": {
            "likely synthetic": 75.68, "likely genuine": 5.23,
            "source": "experiments/fusion/asvspoof5_dev_probe"},
        "overall": summary(clips),
        "by_generator": {g: summary([c for c in clips if c["generator"] == g]) for g in gens},
        "wall_s": round(time.time() - t0, 1),
    }  # fmt: skip
    (OUT / "results.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: result[k] for k in ("overall",)}, indent=1)[:1500])
    for g in gens:
        print(g, result["by_generator"][g]["verdicts_pct"])


if __name__ == "__main__":
    main()
