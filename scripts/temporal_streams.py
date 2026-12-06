#!/usr/bin/env python
"""Build constructed 20 s ASVspoof 5 dev streams and score their overlapping live windows.

Live analysis scores a 4.04 s window every 2 s. To study how evidence should be combined
over time (``docs/fusion_spec.md`` §5) we need per-window scores of longer recordings, which
ASVspoof 5 does not have (clips are about 7 s). So each stream is *constructed* by
concatenating clips of one speaker, without gaps:

- ``bonafide``: bona fide clips of one speaker;
- ``spoof``: clips of one attack (A09-A16, balanced) targeting one speaker;
- ``switch``: 10 s of the speaker's bona fide speech, then 10 s of one attack against them
  (a call where a cloned voice takes over).

Streams are cut to 20.04 s = 9 full windows (64,600 samples, hop 32,000; window k ends at
4.04 + 2k s), and scored with the organisers' AASIST-ASVspoof5 exactly as in live analysis.
Speakers come from ``dev_calibration`` or ``dev_report`` (speaker-disjoint), so aggregation
parameters can be fitted on one and reported on the other. Concatenation joins are audible
discontinuities that real calls do not have; results are labelled as constructed streams.

Output (no audio): ``experiments/temporal/asvspoof5_dev_streams/streams.jsonl``, one stream
per line with its clips, attack and the 9 window scores. Resumable.

    TRUSTVOICE_DATA_ROOT=/data python scripts/temporal_streams.py [--per-split 160]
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
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import calibrate_fuse as cf  # noqa: E402

from research.inference.analyze import HOP, SR, WIN  # noqa: E402

ATTACKS = ("A09", "A10", "A11", "A12", "A13", "A14", "A15", "A16")
N_WIN = 9
LENGTH = WIN + HOP * (N_WIN - 1)  # 320,600 samples = 20.0375 s
SWITCH = 10 * SR
OUT = ROOT / "experiments/temporal/asvspoof5_dev_streams/streams.jsonl"
SEED = 1234


def build_plan(protocol: Path, per_split: int) -> list[dict]:
    """Seeded stream definitions: per split, per_split bona fide, per_split spoof (balanced
    over attacks) and per_split // 2 switch streams. Clips are listed in order; enough are
    listed to fill 20 s (clips are about 7 s; the loader stops when the stream is full)."""
    part = cf.speaker_part(cf.SPLIT)
    bona: dict[tuple[str, str], list[str]] = {}
    spoof: dict[tuple[str, str, str], list[str]] = {}
    for line in protocol.read_text().splitlines():
        f = line.split()
        p = part.get(f[0])
        if p is None:
            continue
        if f[8] == "bonafide":
            bona.setdefault((p, f[0]), []).append(f[1])
        else:
            spoof.setdefault((p, f[0], f[7]), []).append(f[1])
    rng = random.Random(SEED)
    plan = []
    for p in cf.PARTS:
        spk_b = sorted(s for (q, s), u in bona.items() if q == p and len(u) >= 8)
        for i, s in enumerate(rng.sample(spk_b, per_split)):
            plan.append({"id": f"{p}/bonafide/{i}", "split": p, "kind": "bonafide", "speaker": s,
                         "attack": None, "clips": rng.sample(bona[(p, s)], 8)})  # fmt: skip
        for a in ATTACKS:
            spk_s = sorted(
                s for (q, s, aa), u in spoof.items() if q == p and aa == a and len(u) >= 8
            )
            for j, s in enumerate(rng.sample(spk_s, per_split // len(ATTACKS))):
                plan.append({"id": f"{p}/spoof/{a}/{j}", "split": p, "kind": "spoof", "speaker": s,
                             "attack": a, "clips": rng.sample(spoof[(p, s, a)], 8)})  # fmt: skip
        both = sorted({s for (q, s, aa) in spoof if q == p} & set(spk_b))
        for k, s in enumerate(rng.sample(both, per_split // 2)):
            a = ATTACKS[k % len(ATTACKS)]
            if (p, s, a) not in spoof:
                a = rng.choice([aa for aa in ATTACKS if (p, s, aa) in spoof])
            before = rng.sample(bona[(p, s)], min(4, len(bona[(p, s)])))
            after = rng.sample(spoof[(p, s, a)], min(4, len(spoof[(p, s, a)])))
            plan.append({"id": f"{p}/switch/{k}", "split": p, "kind": "switch", "speaker": s,
                         "attack": a, "clips": before, "clips_after": after})  # fmt: skip
    return plan


def fill(audio_dir: Path, clips: list[str], n: int) -> tuple[np.ndarray, list[str]]:
    parts, used, total = [], [], 0
    for u in clips:
        x, sr = sf.read(audio_dir / f"{u}.flac", dtype="float64")
        if sr != SR or x.ndim != 1:
            raise SystemExit(f"{u}: expected 16 kHz mono")
        parts.append(x)
        used.append(u)
        total += x.size
        if total >= n:
            return np.concatenate(parts)[:n], used
    raise ValueError(f"clips too short for {n} samples: {clips}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--per-split", type=int, default=160)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--batch", type=int, default=9)
    args = ap.parse_args()
    data = Path(os.environ.get("TRUSTVOICE_DATA_ROOT", "")) / "ASVspoof5"
    if not (data / "flac_D").is_dir():
        raise SystemExit("set TRUSTVOICE_DATA_ROOT (needs ASVspoof5/flac_D)")

    import torch

    from research.inference.analyze import FileAnalyzer

    plan = build_plan(data / "protocols" / "ASVspoof5.dev.track_1.tsv", args.per_split)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if OUT.exists():
        done = {json.loads(ln)["id"] for ln in OUT.read_text().splitlines() if ln.strip()}
    todo = [s for s in plan if s["id"] not in done]
    print(f"{len(plan)} streams planned, {len(done)} done, {len(todo)} to score", flush=True)
    torch.set_num_threads(args.threads)
    fa = FileAnalyzer(("aasist5",), threads=args.threads)
    starts = [k * HOP for k in range(N_WIN)]
    t0 = time.time()
    with OUT.open("a") as fh:
        for i, s in enumerate(todo):
            if s["kind"] == "switch":
                a, used = fill(data / "flac_D", s["clips"], SWITCH)
                b, used_after = fill(data / "flac_D", s["clips_after"], LENGTH - SWITCH)
                x = np.concatenate([a, b])
                rec = {**s, "clips": used, "clips_after": used_after, "switch_s": SWITCH / SR}
            else:
                x, used = fill(data / "flac_D", s["clips"], LENGTH)
                rec = {**s, "clips": used}
            scores = fa.score_segments([x[st : st + WIN] for st in starts])["aasist5"]
            rec["window_end_s"] = [round((st + WIN) / SR, 4) for st in starts]
            rec["scores"] = scores
            fh.write(json.dumps(rec) + "\n")
            fh.flush()
            if i % 20 == 0 or i == len(todo) - 1:
                el = time.time() - t0
                eta = (len(todo) - i - 1) * el / (i + 1) / 60
                print(
                    f"{i + 1}/{len(todo)} streams, {el / 60:.1f} min, eta {eta:.0f} min", flush=True
                )
    meta = {
        "description": "constructed 20 s streams (concatenated ASVspoof 5 dev clips), 9 live "
        "windows each, scored with aasist5",
        "seed": SEED,
        "per_split": args.per_split,
        "speaker_split": str(cf.SPLIT.relative_to(ROOT)),
        "window": {"samples": WIN, "hop": HOP, "n": N_WIN},
        "switch_at_s": SWITCH / SR,
        "model": "aasist5 (organisers' ASVspoof 5 AASIST, research/inference/analyze.py)",
    }
    (OUT.parent / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")


if __name__ == "__main__":
    main()
