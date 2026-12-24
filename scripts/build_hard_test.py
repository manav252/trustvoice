#!/usr/bin/env python
"""Build ``hard1``: a labelled test meant to be about as hard as real use. Measurement only.

Our older tests forecast 94 % on Podonos and it measured 86 %, so they were too easy. This one has
newer voice clones, replayed audio, social-media clips, Indian languages, short clips and phone
codecs. Nothing in it is ever used for training or to choose a threshold. Sources:

- ``echofake``: EchoFake open_set_eval (MIT), English; real, fake, and both replayed through a
  loudspeaker and re-recorded. Its real side is Common Voice; GLOBE in our training mix comes from
  Common Voice too, so a few speakers may overlap.
- ``mlitw``: ML-ITW (clips from social media), Hindi first, then English and other languages. The
  copy used (nccm2p2/ML-ITW) states no licence: local measurement only, nothing is passed on.
- ``indictts``: IndicTTS deepfake challenge, train split (CC BY 4.0), 16 languages, balanced.
- ``vendors``: garystafford/deepfake-audio-detection (CC BY 4.0), English; YouTube speech against
  ElevenLabs, Hume, Polly, Speechify and Luvvoice. Its Kokoro clips are left out (in training).

Every clip, real or fake alike, gets one seeded length and one seeded channel, from its key only:
half are cut to a random 0.8-4 s piece, the rest kept up to 10 s; a third each go through a file
codec, a narrowband phone codec or AMR-WB (EVS is missing: no packaged encoder).

Clips go to ``$TRUSTVOICE_DATA_ROOT/hard1`` (never in git); the manifest, without audio, to
``experiments/hard_test/hard1.tsv``. Needs libopencore-amrnb0, libvo-amrwbenc0 and libbcg729-0.

    TRUSTVOICE_DATA_ROOT=/data python scripts/build_hard_test.py
"""

from __future__ import annotations

import hashlib
import io
import os
import random
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "research/training"))

import ssl_cm as S  # noqa: E402
from eval_ssl_cm import decode  # noqa: E402
from podonos_real_proxy import CHANNELS, degrade  # noqa: E402

FILE_CODECS = ["none", "mp3", "aac", "vorbis", "opus"]
NB = ["mulaw", "alaw", "gsm", "amrnb", "g729"]
ECHO = "EchoFake/EchoFake"
INDIC = "SherryT997/IndicTTS-Deepfake-Challenge-Data"
VENDORS = "garystafford/deepfake-audio-detection"
MLITW = "nccm2p2/ML-ITW"


def rng(*key) -> random.Random:
    return random.Random(hashlib.sha256("|".join(map(str, ("hard1", *key))).encode()).hexdigest())


def table(repo: str, f: str):
    import pyarrow.parquet as pq

    return pq.ParquetFile(
        io.BufferedReader(S.RangeFile(f"{S.HF}/datasets/{repo}/resolve/main/{f}"), 1 << 22)
    )


def groups(repo: str, f: str, n: int):
    """Rows of ``n`` seeded row groups of a parquet file (0: all)."""
    pf = table(repo, f)
    ids = list(range(pf.metadata.num_row_groups))
    if n:
        ids = sorted(rng(repo, f).sample(ids, min(n, len(ids))))
    for g in ids:
        for i, row in enumerate(pf.read_row_group(g).to_pylist()):
            yield f"{f.rsplit('/', 1)[-1][:-8]}:{g}:{i}", row


def finish(src: str, key: str, fake: bool, group: str, kind: str, data: bytes, out: Path):
    """Decode, cut and pass through the channel; None if the clip is unusable."""
    r = rng(src, key)
    name = hashlib.sha256(f"{src}|{key}".encode()).hexdigest()[:16] + ".npy"
    try:
        x = decode(data)
    except RuntimeError:
        return None
    if len(x) < S.SHORT_MIN or float(np.sqrt(np.mean(x**2))) < 1e-4:
        return None
    short = r.random() < 0.5
    if short:
        x = S.short_cut(x, r)
    elif len(x) > 10 * S.SR:
        o = r.randrange(len(x) - 10 * S.SR + 1)
        x = x[o : o + 10 * S.SR]
    n, track = len(x), r.choice(("file", "nb", "wb"))
    codec = r.choice({"file": FILE_CODECS, "nb": NB, "wb": ["amrwb"]}[track])
    if codec in ("amrnb", "g729", "amrwb"):
        x = S.phone_codec(x, codec, r)
    elif track == "nb":
        CH = {"mulaw": 0, "alaw": 1, "gsm": 2}[codec]
        x = degrade(x, "nb", Fixed(CH))
    elif codec != "none":
        x = file_codec(x, codec, r)
    x = x[:n] if len(x) >= n else np.pad(x, (0, n - len(x)))
    np.save(out / name, (np.clip(x, -1, 1) * 32767).astype(np.int16))
    group = hashlib.sha256(f"{src}|{group}".encode()).hexdigest()[:10]  # no names in git
    return [name, src, key, int(fake), group, kind, "short" if short else "long", track, codec,
            f"{n / S.SR:.2f}"]  # fmt: skip


class Fixed:
    """Stands in for ``random.Random`` where ``degrade`` picks a codec: always item ``i``."""

    def __init__(self, i: int):
        self.i = i

    def choice(self, seq):
        return seq[self.i]


def file_codec(x: np.ndarray, codec: str, r: random.Random) -> np.ndarray:
    _, _, args, fmt, rates = next(c for c in S.CHANNELS if c[0] == codec)
    args = [a.replace("{b}", str(r.choice(rates[-2:]))) for a in args]
    raw = ["-f", "f32le", "-ac", "1", "-ar", str(S.SR)]
    coded = S._ff(raw + ["-i", "pipe:0"] + args + ["-f", fmt, "pipe:1"],
                  np.clip(x, -1, 1).astype("<f4").tobytes())  # fmt: skip
    demux = ["-f", "aac" if fmt == "adts" else fmt]
    return np.frombuffer(S._ff(demux + ["-i", "pipe:0"] + raw + ["pipe:1"], coded), "<f4").copy()


def echofake():
    want = {k: 300 for k in ("bonafide", "replay_bonafide", "fake", "replay_fake")}
    for k in range(3):
        for key, r in groups(ECHO, f"data/open_set_eval-0000{k}-of-00003.parquet", 22):
            if want.get(r["label"], 0) and rng("pick", key).random() < 0.3:
                want[r["label"]] -= 1
                model = (r["synthesis_details"] or {}).get("model") or "real"
                yield (key, "fake" in r["label"], r["source_speaker_id"] or r["source"],
                       f"{r['label']}/{model}", r["path"]["bytes"])  # fmt: skip


def mlitw(shard: int):
    left = {(lang, y): 50 for lang in ("english", "other") for y in ("bona-fide", "spoof")}
    left |= {("hindi", y): 999 for y in ("bona-fide", "spoof")}
    for key, r in groups(MLITW, f"data/eval-0000{shard}-of-00004.parquet", 0):
        lang = r["language"] if r["language"] in ("hindi", "english") else "other"
        if left[(lang, r["label"])] and (lang == "hindi" or rng("pick", key).random() < 0.15):
            left[(lang, r["label"])] -= 1
            yield (key, r["label"] == "spoof", r["speaker"] or key,
                   f"{r['language']}/{r['platform']}", r["file"]["bytes"])  # fmt: skip


def indictts(shard: int):
    left = {0: 15, 1: 15}
    for key, r in groups(INDIC, f"data/train-{shard:05d}-of-00035.parquet", 2):
        y = int(r["is_tts"])
        if left.get(y, 0) and rng("pick", key).random() < 0.3:
            left[y] -= 1
            spk = "_".join(str(r["id"]).split("_")[:2])
            yield key, y == 1, spk, r["language"], r["audio"]["bytes"]


def vendors(shard: int):
    for key, r in groups(VENDORS, f"data/train-0000{shard}-of-00002.parquet", 0):
        name = Path(r["audio"]["path"] or "").name
        if int(r["label"]) == 1 and (not name or name.startswith("hg_")):
            continue
        if rng("pick", key).random() < 0.35:
            parts = name.split("_")
            yield key, int(r["label"]) == 1, "_".join(parts[:2]), parts[0], r["audio"]["bytes"]


def main() -> None:
    assert len(CHANNELS["nb"][2]) == 3
    if len(S.native_codecs()) < 3:
        sys.exit(f"phone codec libraries missing: only {S.native_codecs()}")
    out = Path(os.environ.get("TRUSTVOICE_DATA_ROOT", "/data")) / "hard1"
    man = ROOT / "experiments/hard_test/hard1.tsv"
    if man.exists():
        sys.exit(f"{man} exists: the test is fixed once built")
    out.mkdir(parents=True, exist_ok=True)
    jobs = [("echofake", echofake, ())]
    jobs += [("mlitw", mlitw, (k,)) for k in range(4)]
    jobs += [("indictts", indictts, (k,)) for k in range(35)]
    jobs += [("vendors", vendors, (k,)) for k in range(2)]

    def run(job):
        src, fn, args = job
        rows = [finish(src, *it, out) for it in fn(*args)]
        good = [r for r in rows if r]
        print(f"{src} {args}: {len(good)} clips, {len(rows) - len(good)} unusable", flush=True)
        return good

    with ThreadPoolExecutor(6) as ex:
        rows = [r for part in ex.map(run, jobs) for r in part]
    man.parent.mkdir(parents=True, exist_ok=True)
    head = "file source key fake group kind length track codec seconds".split()
    man.write_text("\n".join("\t".join(map(str, r)) for r in [head, *rows]) + "\n")
    print(f"{len(rows)} clips")


if __name__ == "__main__":
    main()
