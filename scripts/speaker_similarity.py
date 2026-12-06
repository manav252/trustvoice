#!/usr/bin/env python
"""Speaker-similarity test: pretrained ECAPA-TDNN on ASVspoof 5 Track 2 (SASV) dev trials.

Selects a seeded subset of enrolled speakers and, per speaker, a fixed number of target,
non-target and spoof trials. Embeds every enrollment and test utterance (full length,
resumable cache), builds each speaker model as the mean of its length-normalised enrollment
embeddings, scores trials by cosine similarity, and reports:

  SV-EER    target vs non-target  (can it tell speakers apart?)
  SPF-EER   target vs spoof       (can it tell the real speaker from a spoof of them?)
  rates at the SV-EER threshold, including the share of spoofs accepted as the target.

    python scripts/speaker_similarity.py --data-root $DATA/ASVspoof5 \
        --out-dir experiments/baseline/ecapa_pretrained/asvspoof5_dev_sasv_subset
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from collections import defaultdict
from multiprocessing import get_context
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from research.evaluation import asvspoof5_metrics  # noqa: E402
from research.evaluation.metrics import compute_eer  # noqa: E402
from research.models.speaker import ecapa  # noqa: E402

ENROLL = "protocols/ASVspoof5.dev.track_2.enroll.tsv"
TRIALS = "protocols/ASVspoof5.dev.track_2.trial.tsv"
CLASSES = ("target", "nontarget", "spoof")


def select(data_root: Path, n_speakers: int, per_class: int, seed: int):
    enroll = {}
    for line in (data_root / ENROLL).read_text().splitlines():
        spk, utts = line.split()
        enroll[spk] = utts.split(",")
    by_spk = defaultdict(lambda: defaultdict(list))
    for line in (data_root / TRIALS).read_text().splitlines():
        spk, utt, _gender, attack, key = line.split()
        if key not in CLASSES:
            raise ValueError(f"unexpected trial key: {line!r}")
        by_spk[spk][key].append((spk, utt, attack, key))
    eligible = sorted(s for s in enroll if all(len(by_spk[s][c]) >= per_class for c in CLASSES))
    rng = random.Random(seed)
    speakers = sorted(rng.sample(eligible, n_speakers))
    trials = []
    for s in speakers:
        for c in CLASSES:
            trials += rng.sample(sorted(by_spk[s][c]), per_class)
    return speakers, {s: enroll[s] for s in speakers}, trials, len(eligible)


_ENC = None


def _init(model_dir: str, threads: int) -> None:
    global _ENC
    import torch

    torch.set_num_threads(threads)
    _ENC = ecapa.ECAPASpeakerEncoder(model_dir)


def _embed(job: tuple[str, str]) -> tuple[str, np.ndarray, float]:
    import soundfile as sf

    utt, path = job
    x, sr = sf.read(path)
    return utt, _ENC.embed(x, sr), len(x) / sr


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data-root", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--n-speakers", type=int, default=100)
    ap.add_argument("--per-class", type=int, default=10)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--model-dir", type=Path, default=ecapa.default_model_dir())
    args = ap.parse_args()

    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    speakers, enroll, trials, n_eligible = select(
        args.data_root, args.n_speakers, args.per_class, args.seed
    )
    (out / "trials.tsv").write_text("".join(" ".join(t) + "\n" for t in trials))
    utts = sorted({u for us in enroll.values() for u in us} | {t[1] for t in trials})
    print(
        f"{len(speakers)} speakers (of {n_eligible} eligible), {len(trials)} trials, "
        f"{len(utts)} utterances to embed"
    )

    # resumable embedding cache: one .npz per finished chunk
    cache = out / "embeddings"
    cache.mkdir(exist_ok=True)
    emb: dict[str, np.ndarray] = {}
    dur: dict[str, float] = {}
    for f in sorted(cache.glob("chunk_*.npz")):
        z = np.load(f)
        for u, e, d in zip(z["utts"], z["emb"], z["dur"], strict=True):
            emb[str(u)] = e
            dur[str(u)] = float(d)
    todo = [u for u in utts if u not in emb]
    print(f"cached {len(emb)}, embedding {len(todo)} now with {args.workers} workers x 1 thread")
    t0 = time.perf_counter()
    if todo:
        jobs = [(u, str(args.data_root / "flac_D" / f"{u}.flac")) for u in todo]
        ctx = get_context("spawn")
        chunk_u, chunk_e, chunk_d = [], [], []
        k = len(list(cache.glob("chunk_*.npz")))
        with ctx.Pool(args.workers, _init, (str(args.model_dir), 1)) as pool:
            for i, (u, e, d) in enumerate(pool.imap(_embed, jobs, chunksize=4), 1):
                emb[u], dur[u] = e, d
                chunk_u.append(u)
                chunk_e.append(e)
                chunk_d.append(d)
                if len(chunk_u) == 200 or i == len(jobs):
                    np.savez(
                        cache / f"chunk_{k:04d}.npz",
                        utts=np.array(chunk_u),
                        emb=np.stack(chunk_e),
                        dur=np.array(chunk_d),
                    )
                    k += 1
                    chunk_u, chunk_e, chunk_d = [], [], []
                    el = time.perf_counter() - t0
                    print(
                        f"{i}/{len(jobs)} embedded, {i / el:.2f} utt/s, "
                        f"eta {(len(jobs) - i) / (i / el) / 60:.1f} min",
                        flush=True,
                    )
    embed_s = time.perf_counter() - t0
    if not todo and (out / "results.json").exists():  # all cached: keep the original timing
        embed_s = json.loads((out / "results.json").read_text())["embedding"]["wall_s_this_run"]

    models = {s: ecapa.speaker_model(np.stack([emb[u] for u in us])) for s, us in enroll.items()}
    scored = [(s, u, a, k, float(ecapa.cosine(models[s], emb[u]))) for s, u, a, k in trials]
    lines = [f"{s} {u} {a} {k} {c:.6f}\n" for s, u, a, k, c in scored]
    (out / "scores.tsv").write_text("".join(lines))

    cls = {c: np.array([x[4] for x in scored if x[3] == c]) for c in CLASSES}
    sv_eer, sv_thr = compute_eer(cls["target"], cls["nontarget"])
    spf_eer, spf_thr = compute_eer(cls["target"], cls["spoof"])
    by_attack = defaultdict(list)
    for _, _, a, k, c in scored:
        if k == "spoof":
            by_attack[a].append(c)
    report = {
        "model": f"{ecapa.REPO_ID}@{ecapa.REVISION}",
        "embedding_sha256": ecapa.EMBEDDING_CKPT_SHA256,
        "data": "ASVspoof 5 dev, Track 2 protocols",
        "selection": {
            "n_speakers": len(speakers),
            "eligible_speakers": n_eligible,
            "per_class": args.per_class,
            "seed": args.seed,
        },
        "n_trials": {c: int(v.size) for c, v in cls.items()},
        "scoring": "cosine(mean of length-normalised enrollment embeddings, test embedding)",
        "sv_eer_percent": round(100 * sv_eer, 3),
        "sv_eer_threshold": round(sv_thr, 4),
        "spf_eer_percent": round(100 * spf_eer, 3),
        "spf_eer_threshold": round(spf_thr, 4),
        "at_sv_eer_threshold": {
            "target_rejected_percent": round(100 * float((cls["target"] < sv_thr).mean()), 2),
            "nontarget_accepted_percent": round(
                100 * float((cls["nontarget"] >= sv_thr).mean()), 2
            ),
            "spoof_accepted_percent": round(100 * float((cls["spoof"] >= sv_thr).mean()), 2),
            "spoof_accepted_by_attack_percent": {
                a: round(100 * float((np.array(v) >= sv_thr).mean()), 1)
                for a, v in sorted(by_attack.items())
            },
        },
        "asvspoof5_track2_min_a_dcf_asv_only": round(
            asvspoof5_metrics.min_a_dcf(cls["target"], cls["nontarget"], cls["spoof"])["min_a_dcf"],
            4,
        ),
        "mean_cosine": {c: round(float(v.mean()), 4) for c, v in cls.items()},
        "embedding": {
            "n_utterances": len(utts),
            "audio_hours": round(sum(dur[u] for u in utts) / 3600, 2),
            "wall_s_this_run": round(embed_s, 1),
            "workers": args.workers,
            "cpu_count": os.cpu_count(),
        },
    }
    (out / "results.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
