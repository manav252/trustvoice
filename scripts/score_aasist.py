#!/usr/bin/env python
"""Score a dataset with an official pretrained countermeasure (AASIST or RawNet2). Resumable.

Output: ``<out>`` in the official AASIST score format, one line per utterance:
    ``<utt_id> <attack|-> <bonafide|spoof> <score>``
plus ``<out>.meta.json`` (model commit, weights hash, data, degradation, subset, versions).
Re-running with the same arguments skips utterances already in ``<out>``; running with
different settings against an existing ``<out>`` is refused.

    python scripts/score_aasist.py --dataset asvspoof2019_la_eval \
        --data-root $TRUSTVOICE_DATA_ROOT/ASVspoof2019 --out experiments/baseline/<run>/scores.txt
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import sys
import time
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from research.datasets.manifest import read_manifest  # noqa: E402
from research.models.antispoofing import rawnet2  # noqa: E402
from research.models.antispoofing.aasist import AASIST_COMMIT, OfficialAASIST  # noqa: E402
from research.preprocessing.codecs import CODECS, codec_roundtrip, ffmpeg_version  # noqa: E402
from research.preprocessing.degradation import mulaw_roundtrip  # noqa: E402
from research.preprocessing.loudness import LevelRange, correct_level  # noqa: E402
from research.preprocessing.quality import high_band_db  # noqa: E402

LA_PROTOCOL = "LA/ASVspoof2019_LA_cm_protocols/ASVspoof2019.LA.cm.eval.trl.txt"
LA_AUDIO = "LA/ASVspoof2019_LA_eval/flac"


def load_trials(dataset: str, data_root: Path) -> list[tuple[str, str, str, Path]]:
    """-> [(utt_id, attack or '-', key, audio_path)] in protocol order."""
    trials = []
    if dataset == "asvspoof2019_la_eval":
        for line in (data_root / LA_PROTOCOL).read_text().splitlines():
            parts = line.split()
            if not parts:
                continue
            if len(parts) != 5 or parts[4] not in ("bonafide", "spoof"):
                raise ValueError(f"unexpected protocol line: {line!r}")
            _, utt, _, attack, key = parts
            trials.append((utt, attack, key, data_root / LA_AUDIO / f"{utt}.flac"))
    elif dataset == "asvspoof5_dev":
        for r in read_manifest(ROOT / "datasets/manifests/asvspoof5/dev.csv"):
            utt = r.sample_id.split(":", 1)[1]
            trials.append((utt, r.generator_id or "-", r.label, data_root / r.audio_path))
    elif dataset == "in_the_wild":  # data_root = $TRUSTVOICE_DATA_ROOT/InTheWild
        import csv

        with (data_root / "meta.csv").open() as fh:
            for r in csv.DictReader(fh):
                key = {"bona-fide": "bonafide", "spoof": "spoof"}[r["label"]]
                attack = "-" if key == "bonafide" else "ITW"  # generators are not labelled
                trials.append((r["file"], attack, key, data_root / "wavs" / r["file"]))
    else:
        raise ValueError(dataset)
    return trials


def file_sha256(path: Path | None) -> str | None:
    return hashlib.sha256(path.read_bytes()).hexdigest() if path else None


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument(
        "--model", default="aasist", choices=["aasist", "aasist5", "rawnet2", "w2v2_aasist"]
    )
    ap.add_argument(
        "--dataset", required=True, choices=["asvspoof2019_la_eval", "asvspoof5_dev", "in_the_wild"]
    )
    ap.add_argument("--data-root", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument(
        "--degrade",
        default="none",
        choices=["none", "mulaw", *CODECS],
        help="simulated channel: mulaw (our G.711) or an ffmpeg codec round trip",
    )
    ap.add_argument("--subset-ids", type=Path, help="file with one utt_id per line")
    ap.add_argument(
        "--high-band-out",
        type=Path,
        help="also write 'utt high_band_db' of the (degraded) clip, for bandwidth routing",
    )
    ap.add_argument(
        "--weights", type=Path,
        help="fine-tuned state dict for --model aasist/aasist5 (e.g. finetune_cm best.pt)",
    )  # fmt: skip
    ap.add_argument("--weights-sha256", help="refuse to score unless --weights has this sha256")
    ap.add_argument(
        "--level-target-db",
        type=float,
        help="set the active speech level of the scored crop (first 64,600 samples, after any "
        "degradation) to this dBFS, as the app does (research.preprocessing.loudness)",
    )
    ap.add_argument("--limit", type=int, help="score at most N (more) utterances, e.g. timing")
    ap.add_argument("--batch-size", type=int, default=24)  # official config value
    ap.add_argument("--threads", type=int, default=os.cpu_count())
    ap.add_argument("--io-workers", type=int, default=8, help="threads prefetching audio")
    ap.add_argument("--num-shards", type=int, default=1, help="split trials across processes")
    ap.add_argument("--shard-index", type=int, default=0, help="this process scores trials[i::n]")
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    trials = load_trials(args.dataset, args.data_root)
    if args.subset_ids:
        keep = set(args.subset_ids.read_text().split())
        trials = [t for t in trials if t[0] in keep]
        if len(trials) != len(keep):
            raise SystemExit(f"subset has {len(keep)} ids but {len(trials)} found in protocol")

    if not 0 <= args.shard_index < args.num_shards:
        raise SystemExit("need 0 <= --shard-index < --num-shards")
    trials = trials[args.shard_index :: args.num_shards]

    if args.model == "aasist":
        cm = OfficialAASIST("AASIST")
        model_meta = {"model": "AASIST (official pretrained)", "aasist_commit": AASIST_COMMIT}
        score_desc = "out[:, 1] (bona fide logit)"
    elif args.model == "aasist5":
        from research.models.antispoofing.aasist import ASVSPOOF5_COMMIT

        cm = OfficialAASIST("AASIST-ASVspoof5")
        model_meta = {
            "model": "AASIST ASVspoof 5 baseline (official pretrained)",
            "commit": ASVSPOOF5_COMMIT,
        }
        score_desc = "out[:, 1] (bona fide logit)"
    elif args.model == "w2v2_aasist":
        from research.models.antispoofing import w2v2_aasist

        cm = w2v2_aasist.W2V2AASIST(threads=args.threads)
        model_meta = {
            "model": "wav2vec 2.0 XLS-R + AASIST, LA (Tak et al. 2022), ONNX FP32",
            "hf_repo": w2v2_aasist.HF_REPO,
            "revision": w2v2_aasist.REVISION,
            "onnxruntime": cm.onnxruntime_version,
        }
        score_desc = "logits[:, 1] (bona fide logit)"
    else:
        cm = rawnet2.OfficialRawNet2()
        model_meta = {"model": "RawNet2 DF (official pretrained)", "commit": rawnet2.COMMIT}
        score_desc = "out[:, 1] (log P(bona fide))"
    if args.weights:
        if args.model in ("rawnet2", "w2v2_aasist"):
            raise SystemExit("--weights is supported for aasist and aasist5 only")
        digest = cm.load_finetuned(args.weights)
        if args.weights_sha256 and digest != args.weights_sha256:
            raise SystemExit(f"{args.weights}: sha256 {digest} != --weights-sha256")
        model_meta = {
            **model_meta,
            "model": model_meta["model"].replace("(official pretrained)", "(fine-tuned)"),
            "init_weights_sha256": cm.init_weights_sha256,
            "weights_file": args.weights.name,
        }
    meta = {
        **model_meta,
        "weights_sha256": cm.weights_sha256,
        "dataset": args.dataset,
        "n_trials": len(trials),
        "degrade": args.degrade,
        **(
            {"codec": CODECS[args.degrade], "ffmpeg": ffmpeg_version()}
            if args.degrade in CODECS
            else {}
        ),  # fmt: skip
        "subset_ids_sha256": file_sha256(args.subset_ids),
        "input": "sf.read -> official pad(64600) -> float32",
        **(
            {"level_target_db": args.level_target_db, "level": "loudness.correct_level on crop"}
            if args.level_target_db is not None
            else {}
        ),  # fmt: skip
        "score": score_desc,
        "batch_size": args.batch_size,
        "shard": f"{args.shard_index}/{args.num_shards}",
    }
    meta_path = args.out.with_suffix(args.out.suffix + ".meta.json")
    done: set[str] = set()
    if args.out.exists():
        old = json.loads(meta_path.read_text())
        diff = {k: (old.get(k), v) for k, v in meta.items() if old.get(k) != v}
        if diff:
            raise SystemExit(f"refusing to resume: settings differ from existing run: {diff}")
        lines = args.out.read_text().splitlines()
        good = [ln for ln in lines if len(ln.split()) == 4]
        if len(good) != len(lines):  # drop a partially written final line
            args.out.write_text("".join(ln + "\n" for ln in good))
        done = {ln.split()[0] for ln in good}
        print(f"resuming: {len(done)} already scored")
    else:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        meta_path.write_text(
            json.dumps(
                {
                    **meta,
                    "env": {
                        "torch": torch.__version__,
                        "python": platform.python_version(),
                        "threads": torch.get_num_threads(),
                        "cpu_count": os.cpu_count(),
                        "device": "cpu",
                    },
                },
                indent=2,
            )
            + "\n"
        )

    todo = [t for t in trials if t[0] not in done]
    if args.limit is not None:
        todo = todo[: args.limit]
    print(
        f"{len(trials)} trials, {len(done)} done, scoring {len(todo)} now "
        f"(degrade={args.degrade}, batch={args.batch_size}, threads={torch.get_num_threads()})"
    )

    t_start = time.perf_counter()
    n = 0

    level = (
        LevelRange(args.level_target_db, args.level_target_db)
        if args.level_target_db is not None
        else None
    )

    def load(path: Path) -> tuple[np.ndarray, float | None]:
        x, sr = sf.read(str(path))  # float64, as in the official loader
        if sr != 16000 or x.ndim != 1:
            raise SystemExit(f"{path}: expected 16 kHz mono, got sr={sr} shape={x.shape}")
        if args.degrade == "mulaw":
            x = mulaw_roundtrip(x[None].astype(np.float32), sr)[0].astype(np.float64)
        elif args.degrade in CODECS:
            x = codec_roundtrip(x, sr, args.degrade).astype(np.float64)
        hb = high_band_db(x, sr) if args.high_band_out else None
        if level is not None:  # the app corrects each <= 64,600-sample window before pad
            x = correct_level(x[:64600], level)[0]
        return cm.pad(x), hb

    batches = [todo[i : i + args.batch_size] for i in range(0, len(todo), args.batch_size)]
    # Reads are latency-bound on network disks: load batch b+1 in threads while b is scored.
    pool = ThreadPoolExecutor(args.io_workers)

    def submit(b: int) -> list[Future]:
        return [pool.submit(load, t[3]) for t in batches[b]] if b < len(batches) else []

    pending = submit(0)
    hb_fh = open(args.high_band_out, "a") if args.high_band_out else None  # noqa: SIM115
    with open(args.out, "a") as fh, pool:
        for b, chunk in enumerate(batches):
            loaded = [f.result() for f in pending]
            xs = [x for x, _ in loaded]
            if hb_fh:
                pairs = zip(chunk, loaded, strict=True)
                hb_fh.write("".join(f"{t[0]} {h}\n" for t, (_, h) in pairs))
                hb_fh.flush()
            pending = submit(b + 1)
            i = b * args.batch_size
            scores = cm.score_batch(torch.from_numpy(np.stack(xs)).float())
            fh.write(
                "".join(
                    f"{u} {a} {k} {s:.8f}\n" for (u, a, k, _), s in zip(chunk, scores, strict=True)
                )
            )
            fh.flush()
            os.fsync(fh.fileno())
            n += len(chunk)
            if (i // args.batch_size) % 50 == 0 or n == len(todo):
                el = time.perf_counter() - t_start
                rate = n / el
                eta = (len(todo) - n) / rate if rate else float("nan")
                print(
                    f"{n}/{len(todo)} scored, {rate:.1f} utt/s, elapsed {el / 60:.1f} min, "
                    f"eta {eta / 60:.1f} min",
                    flush=True,
                )
    el = time.perf_counter() - t_start
    print(f"done: {n} utterances in {el:.1f}s ({n / el if el else 0:.2f} utt/s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
