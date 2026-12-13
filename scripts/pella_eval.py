#!/usr/bin/env python
"""Pella v3 (the strongest downloadable detector on the Podonos board) on our labelled test sets.

Pella v3: Hugging Face ``Sadanie/pellav3-audio-deepfake-detector``, Pella Community License
(free under $5M annual revenue; gated). 1.54 B parameters (XLS-R 1B + w2v-BERT 2.0), 6.2 GB fp32.
The authors' ``pellav3_infer.py`` is used unchanged (its decoding, 4 s windows every 2 s, loudness
normalisation, mean logit); FAKE at logit >= 0 (p_fake >= 0.5), as the authors' script.

Sets (``--set``):
- ``itw``: In-the-Wild seeded 10 % subset (3,178 clips, real and fake; the same subset as
  docs/MODEL_BENCHMARK.md), EER and accuracy at the authors' threshold, 95 % bootstrap over
  speakers.
- ``mlaad``: the clips of ``experiments/hindi/mlaad_indian_pilot/clips.tsv`` (fake only, 11 Indian
  languages): share called FAKE per language and model.
- ``indicsynth``: not wired (its clips are not kept on disk).

Weights and code live in ``$TRUSTVOICE_DATA_ROOT/models/pellav3/`` (never in git); ``pydeps/``
there holds pyloudnorm. Output: ``experiments/pella/<set>/`` (scores.tsv, results.json).
Re-running resumes.

    TRUSTVOICE_DATA_ROOT=/data python scripts/pella_eval.py --set itw [--limit 200]
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from research.evaluation.bootstrap import cluster_bootstrap  # noqa: E402


def eer(scores: np.ndarray, fake: np.ndarray) -> float:
    order = np.argsort(-scores)
    f, r = fake[order], ~fake[order]
    fnr = 1 - np.cumsum(f) / max(f.sum(), 1)
    fpr = np.cumsum(r) / max(r.sum(), 1)
    i = int(np.argmin(np.abs(fnr - fpr)))
    return float(100 * (fnr[i] + fpr[i]) / 2)


def items(name: str, data: Path, limit: int) -> list[dict]:
    if name == "itw":
        d = data / "InTheWild"
        meta = {}
        for ln in (d / "meta.csv").read_text().splitlines()[1:]:
            f, spk, lab = ln.rsplit(",", 2)[0], ln.rsplit(",", 2)[1], ln.rsplit(",", 2)[2]
            meta[f] = (spk, lab)
        names = [
            x.strip() for x in (d / "subset_seed1234.txt").read_text().splitlines() if x.strip()
        ]
        out = [{"id": n, "path": d / "wavs" / n, "group": meta[n][0], "fake": meta[n][1] == "spoof"}
               for n in names]  # fmt: skip
    elif name == "mlaad":
        tsv = ROOT / "experiments/hindi/mlaad_indian_pilot/clips.tsv"
        rows = [ln.split("\t") for ln in tsv.read_text().splitlines()]
        h = {k: i for i, k in enumerate(rows[0])}
        out = [
            {"id": r[h["id"]], "path": data / "MLAAD/fake" / r[h["id"]],
             "group": f"{r[h['lang']]}/{r[h['model']]}", "fake": True}
            for r in rows[1:]
        ]  # fmt: skip
    else:
        raise SystemExit(f"unknown set {name}")
    if limit:
        out = random.Random(1234).sample(out, min(limit, len(out)))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--set", default="itw", choices=("itw", "mlaad"))
    ap.add_argument("--limit", type=int, default=0, help="seeded random subset of this size")
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()
    if not os.environ.get("TRUSTVOICE_DATA_ROOT"):
        raise SystemExit("set TRUSTVOICE_DATA_ROOT")
    data = Path(os.environ["TRUSTVOICE_DATA_ROOT"])
    mdir = data / "models/pellav3"
    sys.path[:0] = [str(mdir / "pydeps"), str(mdir)]
    import torch

    torch.set_num_threads(args.threads)
    import pellav3_infer as P

    out = ROOT / "experiments/pella" / args.set
    out.mkdir(parents=True, exist_ok=True)
    todo = items(args.set, data, args.limit)
    path = out / "scores.tsv"
    done = {}
    if path.exists():
        for ln in path.read_text().splitlines()[1:]:
            c = ln.split("\t")
            done[c[0]] = c
    else:
        path.write_text("id\tgroup\tfake\tlogit\tduration_s\tmodel_s\n")

    t0 = time.time()
    # Same as P.load_model, but without holding two 6.2 GB copies in memory: build the model on
    # the meta device and take the memory-mapped weights as its parameters.
    with torch.device("meta"):
        model = P.Detector()
    sd = torch.load(mdir / "pellav3_detector.pt", map_location="cpu", mmap=True, weights_only=True)
    model.load_state_dict(sd.get("model", sd), strict=True, assign=True)
    model, device = model.eval(), "cpu"
    print(
        f"model loaded in {time.time() - t0:.0f} s; {len(todo) - len(done)} clips to score",
        flush=True,
    )
    with path.open("a") as fh:
        for k, it in enumerate(x for x in todo if x["id"] not in done):
            z, d, s = P.score(model, device, str(it["path"]))
            fh.write(f"{it['id']}\t{it['group']}\t{int(it['fake'])}\t{z:.4f}\t{d:.3f}\t{s:.2f}\n")
            fh.flush()
            if (k + 1) % 25 == 0:
                print(f"{k + 1} scored ({time.time() - t0:.0f} s)", flush=True)

    wanted = {x["id"] for x in todo}
    rows = [ln.split("\t") for ln in path.read_text().splitlines()[1:]]
    rows = [r for r in rows if r[0] in wanted]
    z = np.array([float(r[3]) for r in rows])
    fake = np.array([r[2] == "1" for r in rows])
    grp = np.array([r[1] for r in rows])
    called = z >= 0
    res = {
        "model": "Pella v3 (Sadanie/pellav3-audio-deepfake-detector), authors' inference code, CPU",
        "set": args.set, "n_clips": len(rows), "limit": args.limit,
        "median_model_s_per_clip": round(float(np.median([float(r[5]) for r in rows])), 2),
    }  # fmt: skip
    if fake.all():

        def stat(idx):
            return {"called_fake_pct": 100 * float(called[idx].mean())}

        res["called_fake_pct"] = round(100 * float(called.mean()), 2)
        res["bootstrap_over_models"] = cluster_bootstrap(grp, stat, n_boot=1000)
        langs = sorted({g.split("/")[0] for g in grp})
        res["by_language"] = {
            x: round(100 * float(called[np.char.startswith(grp, x + "/")].mean()), 1) for x in langs
        }
        res["by_model"] = {
            g: round(100 * float(called[grp == g].mean()), 1) for g in sorted(set(grp))
        }
    else:

        def stat(idx):
            return {
                "eer_pct": eer(z[idx], fake[idx]),
                "accuracy_pct": 100 * float((called[idx] == fake[idx]).mean()),
                "fpr_pct": 100 * float(called[idx][~fake[idx]].mean()),
                "fnr_pct": 100 * float((~called[idx])[fake[idx]].mean()),
            }

        res["n_fake"], res["n_real"] = int(fake.sum()), int((~fake).sum())
        res["metrics"] = cluster_bootstrap(grp, stat, n_boot=1000)
    (out / "results.json").write_text(json.dumps(res, indent=2) + "\n")
    print(json.dumps(res, indent=1)[:2500])


if __name__ == "__main__":
    main()
