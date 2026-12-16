#!/usr/bin/env python
"""Estimate the *real half* of Podonos accuracy for an ssl_cm checkpoint.

The Podonos benchmark labels are private, but its README names the sources of its real clips:
VCTK, LJ Speech and LibriTTS. This scores random clips of those public corpora with the
checkpoint and reports how many are called real at the decision threshold fixed beforehand
(``experiments/ssl_cm/<run>/threshold.json``) and at logit 0.

Measurement only: these corpora are never used to train or to pick a threshold (that would
tune on the benchmark's own real sources). The fake half cannot be estimated this way.

Sources (Hugging Face parquet mirrors, read with HTTP range requests; nothing is kept):
- LJ Speech: MikhailT/lj-speech (LJ Speech is public domain)
- VCTK: sanchit-gandhi/vctk (VCTK 0.92, CC BY 4.0)
- LibriTTS: mythicinfinity/libritts, test.clean and test.other (CC BY 4.0)

    python scripts/podonos_real_proxy.py --ckpt best.pt --run v1 --per-source 300
"""

from __future__ import annotations

import argparse
import io
import json
import math
import random
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "research/training"))

import ssl_cm as S  # noqa: E402
from eval_ssl_cm import Scorer, decode  # noqa: E402

SOURCES = {  # name: (repo, shard prefixes)
    "ljspeech": ("MikhailT/lj-speech", ["data/full-"]),
    "vctk": ("sanchit-gandhi/vctk", ["data/train-"]),
    "libritts": ("mythicinfinity/libritts", ["data/test.clean/", "data/test.other/"]),
}


def wilson(k: int, n: int) -> tuple[float, float]:
    if n == 0:
        return float("nan"), float("nan")
    z, p = 1.96, k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return 100 * (c - h), 100 * (c + h)


def files(repo: str, prefix: str) -> list[str]:
    d = prefix.rstrip("-/").rsplit("/", 1)[0] if prefix.endswith("-") else prefix.rstrip("/")
    r = S.http(f"{S.HF}/api/datasets/{repo}/tree/main/{d}")
    return sorted(x["path"] for x in json.load(r)
                  if x["path"].startswith(prefix) and x["path"].endswith(".parquet"))  # fmt: skip


def sample(repo: str, prefixes: list[str], n: int, rnd: random.Random):
    """Yield (key, speaker, audio bytes): a few clips from many random row groups."""
    import pyarrow.parquet as pq

    shards = [f for p in prefixes for f in files(repo, p)]
    rnd.shuffle(shards)
    shards = shards[:4]
    per_shard = n // len(shards) + 1
    got = 0
    for f in shards:
        pf = pq.ParquetFile(
            io.BufferedReader(S.RangeFile(f"{S.HF}/datasets/{repo}/resolve/main/{f}"), 1 << 22)
        )
        names = pf.schema_arrow.names
        spk_col = next((c for c in ("speaker_id", "speaker") if c in names), None)
        rgs = list(range(pf.metadata.num_row_groups))
        rnd.shuffle(rgs)
        took = 0
        for g in rgs:
            if took >= per_shard or got >= n:
                break
            t = pf.read_row_group(g, columns=["audio"] + ([spk_col] if spk_col else []))
            idx = list(range(t.num_rows))
            rnd.shuffle(idx)
            for i in idx[:10]:  # at most 10 clips per row group, for spread
                a = t.column("audio")[i].as_py()
                spk = str(t.column(spk_col)[i].as_py()) if spk_col else "lj"
                yield f"{f.rsplit('/', 1)[-1]}:{g}:{i}", spk, a["bytes"]
                took += 1
                got += 1
                if took >= per_shard or got >= n:
                    break


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--run", required=True)
    ap.add_argument("--per-source", type=int, default=300)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--name", default="podonos_real_proxy", help="output folder name")
    a = ap.parse_args()
    run_dir = ROOT / "experiments/ssl_cm" / a.run
    thr = json.loads((run_dir / "threshold.json").read_text())["threshold_logit"]
    out = run_dir / a.name
    out.mkdir(parents=True, exist_ok=True)
    score = Scorer(a.ckpt, a.threads)
    tsv = out / "scores.tsv"
    done = {}
    if tsv.exists():
        for ln in tsv.read_text().splitlines()[1:]:
            s, k, spk, z = ln.split("\t")
            done[(s, k)] = (spk, float(z))
    else:
        tsv.write_text("source\tkey\tspeaker\tlogit\n")
    with tsv.open("a") as fh:
        for name, (repo, prefixes) in SOURCES.items():
            rnd = random.Random(f"proxy-{name}")
            n = 0
            for key, spk, data in sample(repo, prefixes, a.per_source, rnd):
                n += 1
                if (name, key) in done:
                    continue
                z, _ = score(decode(data))
                done[(name, key)] = (spk, z)
                fh.write(f"{name}\t{key}\t{spk}\t{z:.4f}\n")
                fh.flush()
                if n % 50 == 0:
                    print(f"{name}: {n}", flush=True)
    res = {"threshold_logit": thr, "note": "share of real clips called real; measurement only",
           "sources": {}}  # fmt: skip
    allz = []
    for name in SOURCES:
        z = np.array([v[1] for (s, _), v in done.items() if s == name])
        allz.append(z)
        k_thr, k0 = int((z <= thr).sum()), int((z <= 0).sum())
        res["sources"][name] = {
            "n": len(z), "speakers": len({v[0] for (s, _), v in done.items() if s == name}),
            "called_real_at_threshold_pct": round(100 * k_thr / len(z), 1),
            "ci95_wilson": [round(x, 1) for x in wilson(k_thr, len(z))],
            "called_real_at_0_pct": round(100 * k0 / len(z), 1),
            "median_logit": round(float(np.median(z)), 2),
        }  # fmt: skip
    z = np.concatenate(allz)
    res["pooled"] = {"n": len(z), "called_real_at_threshold_pct":
                     round(100 * float((z <= thr).mean()), 1),
                     "called_real_at_0_pct": round(100 * float((z <= 0).mean()), 1)}  # fmt: skip
    (out / "summary.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
