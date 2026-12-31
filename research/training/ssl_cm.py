#!/usr/bin/env python
"""SSL deepfake detector: XLS-R 300M + layer mix + attentive statistics pooling (one file).

Self-contained (no repo imports) so it runs as a Kaggle script kernel as is. Stages:

``prep``  builds a training mix of 16 kHz clips (int16 .npy, at most 6 s each) and ``mix.tsv``:
  - real: FLEURS train (google/fleurs, CC BY 4.0; read speech in many languages, Indian ones
    included) and ASVspoof 5 train bona fide (MLS English; ODC-By / CC BY 4.0);
  - real, added in v2 for variety (spontaneous, far-field, phone-like, noisy), read from parquet
    shards on Hugging Face with HTTP range requests (only the row groups used are fetched):
    VoxPopuli (facebook/voxpopuli, CC0; European Parliament), AMI (edinburghcstr/ami,
    CC BY 4.0; meetings, headset and far-field), Earnings-22 (distil-whisper/earnings22;
    CC BY-SA 4.0 upstream at revdotcom/speech-datasets; earnings calls) and The People's
    Speech (MLCommons/peoples_speech "dirty"; CC BY / CC BY-SA; varied public recordings);
  - fake: MLAAD v12 (mueller91/MLAAD, CC BY NC 4.0, research only; gated, needs HF_TOKEN) and
    ASVspoof 5 train spoofs.
  Held out of training on purpose:
  - every MLAAD folder of an Indian language (hi bn ta mr gu kn ml pa or ur ne): a test of
    unseen Indian generators, paired with FLEURS test speech in the same languages;
  - VCTK, LJ Speech and LibriTTS, the real sources of the Podonos benchmark, and corpora built
    on them (ASVspoof 2019 LA is VCTK, WaveFake is LJ Speech), so the benchmark stays unseen;
  - In-the-Wild (the existing real-world test).
``prep4`` (v4; ``kaggle-train`` runs it before training, about 10 min) adds clean studio English,
  real only, because v3 called such speech fake: EARS (facebookresearch/ears_dataset, 107 speakers,
  anechoic; CC BY-NC 4.0), Expresso read speech (ylacombe/expresso; CC BY-NC 4.0) and Jenny
  (reach-vb/jenny_tts_dataset; free with attribution). None is a Podonos source or one of our tests.
``train`` (v4) also cuts half of the clips, real and fake alike, to 0.8-4 s and repeats them to
  4 s, exactly as short clips are scored, and gives some clips digitally silent pauses.
v5 (stage ``kaggle-train5``, two GPUs): the first 30 of the 48 layers of XLS-R 1B (Apache-2.0; about
  twice v1's size; all 48 do not fit a 16 GB GPU with their optimiser), and short clips are padded
  and masked, so the model hears them at their own length instead of repeated.
``train`` fine-tunes on ``mix.tsv`` with random 4 s crops and channel augmentation (lossy
  formats and phone codecs via ffmpeg, band limits, noise, gain); a seeded 3 % of clips
  plus 5 % of the MLAAD models is the validation set; best.pt has the lowest validation EER.

The licence of MLAAD makes a model trained here research-only (non-commercial). Logit > 0 means
fake. Output: ``<out>/best.pt`` (fp16 state dict + config), ``metrics.jsonl``.

    python research/training/ssl_cm.py prep --work /tmp/mix
    python research/training/ssl_cm.py train --work /tmp/mix --out runs/ssl --hours 7
    python research/training/ssl_cm.py            # Kaggle: prep, then train in the time left
"""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import io
import json
import math
import os
import random
import subprocess
import sys
import tarfile
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

# v2 extra real speech: (name, dataset, shard prefixes); v2 samples a few shards of each
EXTRA_REAL = [
    ("voxpopuli", "facebook/voxpopuli",
     ["en/train", "de/train", "fr/train", "es/train", "it/train", "pl/train", "nl/train",
      "ro/train", "hu/train", "cs/train"]),
    ("ami", "edinburghcstr/ami", ["ihm/train", "sdm/train"]),
    ("earnings22", "distil-whisper/earnings22", ["chunked/test"]),
    ("peoples", "MLCommons/peoples_speech", ["dirty/train"]),
]  # fmt: skip

SR = 16000
CROP = 4 * SR
KEEP = 6 * SR
BACKBONE = "facebook/wav2vec2-xls-r-300m"
BACKBONE5, LAYERS5 = "facebook/wav2vec2-xls-r-1b", 30  # v5
HELD_OUT_LANGS = {"hi", "bn", "ta", "mr", "gu", "kn", "ml", "pa", "or", "ur", "ne"}
# FLEURS training languages: English, the Indian test languages (their *real* speech is safe to
# train on: only their MLAAD fakes are held out) and widely spoken others that MLAAD also has.
FLEURS = ["en_us", "hi_in", "bn_in", "ta_in", "te_in", "mr_in", "gu_in", "kn_in", "ml_in", "pa_in",
          "or_in", "ur_pk", "ne_np", "as_in", "ar_eg", "zh", "es_419", "fr_fr", "de_de", "ru_ru",
          "pt_br", "id_id", "ja_jp", "ko_kr", "tr_tr", "vi_vn", "it_it", "pl_pl", "uk_ua", "fa_ir",
          "sw_ke", "th_th"]  # fmt: skip
FLEURS_ALIAS = {"zh": "cmn_hans_cn"}
HF = "https://huggingface.co"
ZENODO = "https://zenodo.org/records/14498691/files/"


# --- data ------------------------------------------------------------------------------------
def http(url: str, token: str | None = None, rng: tuple[int, int] | None = None, timeout=300):
    h = {"Authorization": f"Bearer {token}"} if token else {}
    if rng:
        h["Range"] = f"bytes={rng[0]}-"
    for wait in [5, 15, 60, 120, 300, None]:
        try:
            return urllib.request.urlopen(urllib.request.Request(url, headers=h), timeout=timeout)
        except Exception as e:  # noqa: BLE001
            if wait is None or getattr(e, "code", 500) in (401, 403, 404):
                raise
            print(f"  retry {url[:90]} in {wait} s ({e})", flush=True)
            time.sleep(wait)


class Resuming(io.RawIOBase):
    """Read-only stream of a large download that reopens at the same byte when it breaks."""

    def __init__(self, url: str):
        self.url, self.pos, self.r, self.total = url, 0, None, None

    def readable(self):
        return True

    def readinto(self, b):
        for _ in range(40):
            try:
                if self.r is None:
                    self.r = http(self.url, rng=(self.pos, 0) if self.pos else None)
                    cr = self.r.headers.get("Content-Range", "")
                    cl = self.r.headers.get("Content-Length")
                    if "/" in cr and cr.rsplit("/", 1)[1].isdigit():
                        self.total = int(cr.rsplit("/", 1)[1])
                    elif self.pos == 0 and cl:
                        self.total = int(cl)
                    elif self.pos:  # server ignored the range: skip what was already read
                        left = self.pos
                        while left:
                            d = self.r.read(min(left, 1 << 20))
                            if not d:
                                raise ConnectionError("restart ended early")
                            left -= len(d)
                n = self.r.readinto(b)
                if n == 0 and self.total is not None and self.pos < self.total:
                    # the server closed the connection early without an error: not the end
                    raise ConnectionError(f"short read ({self.pos} of {self.total} bytes)")
                self.pos += n
                return n
            except Exception as e:  # noqa: BLE001
                print(f"  stream broke at {self.pos / 1e9:.2f} GB ({e}); resuming", flush=True)
                self.r = None
                time.sleep(10)
        raise RuntimeError("download kept failing")


class RangeFile(io.RawIOBase):
    """Seekable remote file over HTTP range requests (so pyarrow reads only what it needs)."""

    def __init__(self, url: str, token: str | None = None):
        self.url, self.token, self.pos = url, token, 0
        h = {"Authorization": f"Bearer {token}"} if token else {}
        r = urllib.request.urlopen(
            urllib.request.Request(url, headers=h, method="HEAD"), timeout=120
        )
        self.size = int(r.headers["Content-Length"])

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, o, whence=0):
        self.pos = o if whence == 0 else self.pos + o if whence == 1 else self.size + o
        return self.pos

    def readinto(self, b):
        n = min(len(b), self.size - self.pos)
        if n <= 0:
            return 0
        h = {"Range": f"bytes={self.pos}-{self.pos + n - 1}"}
        if self.token:
            h["Authorization"] = f"Bearer {self.token}"
        for wait in [5, 30, 120, None]:
            try:
                d = urllib.request.urlopen(
                    urllib.request.Request(self.url, headers=h), timeout=300
                ).read()
                break
            except Exception as e:  # noqa: BLE001
                if wait is None:
                    raise
                print(f"  range retry ({e})", flush=True)
                time.sleep(wait)
        b[: len(d)] = d
        self.pos += len(d)
        return len(d)


def to16k(data: bytes) -> np.ndarray | None:
    args = ["-i", "pipe:0", "-ac", "1", "-ar", str(SR), "-f", "s16le", "pipe:1"]
    p = subprocess.run(
        ["ffmpeg", "-v", "error", "-nostdin"] + args, input=data, capture_output=True
    )
    if p.returncode or len(p.stdout) < SR:  # under 0.5 s
        return None
    x = np.frombuffer(p.stdout, dtype=np.int16)
    if len(x) > KEEP:
        o = random.randrange(len(x) - KEEP)
        x = x[o : o + KEEP]
    return x.copy()


def save(work: Path, rows: list, src: str, key: str, x: np.ndarray, label: int, group: str):
    f = work / "clips" / src / (key.replace("/", "_") + ".npy")
    f.parent.mkdir(parents=True, exist_ok=True)
    np.save(f, x)
    rows.append((str(f.relative_to(work)), label, src, group))


def prep_fleurs(work: Path, per_lang: int) -> list:
    rows = []
    for lang in FLEURS:
        code = FLEURS_ALIAS.get(lang, lang)
        url = f"{HF}/datasets/google/fleurs/resolve/main/data/{code}/audio/train.tar.gz"
        n = 0
        with tarfile.open(fileobj=io.BufferedReader(Resuming(url), 1 << 20), mode="r|gz") as tf:
            for m in tf:
                if n >= per_lang:
                    break
                if m.isfile() and m.name.endswith(".wav"):
                    x = to16k(tf.extractfile(m).read())
                    if x is not None:
                        save(work, rows, "fleurs", f"{code}/{Path(m.name).stem}", x, 0, code)
                        n += 1
        print(f"fleurs {code}: {n}", flush=True)
    return rows


def prep_mlaad(work: Path, per_model: int, token: str) -> list:
    api = f"{HF}/api/datasets/mueller91/MLAAD/tree/main/"

    def tree(p):
        out, url = [], api + urllib.parse.quote(p)
        while url:
            r = http(url, token)
            out += json.load(r)
            link, url = r.headers.get("Link", ""), None
            if 'rel="next"' in link:
                url = link.split("<")[1].split(">")[0]
        return out

    langs = [x["path"].split("/")[-1] for x in tree("fake") if x["type"] == "directory"]
    jobs = []
    rnd = random.Random(1234)
    for lang in sorted(set(langs) - HELD_OUT_LANGS):
        for m in [x["path"] for x in tree(f"fake/{lang}") if x["type"] == "directory"]:
            wavs = sorted(f["path"] for f in tree(m) if f["path"].endswith(".wav"))
            jobs += [
                (p, f"{lang}/{m.split('/')[-1]}")
                for p in rnd.sample(wavs, min(per_model, len(wavs)))
            ]
    print(f"mlaad: {len(jobs)} clips from {len({g for _, g in jobs})} models", flush=True)
    rows = []

    def one(job):
        p, g = job
        try:
            x = to16k(
                http(
                    f"{HF}/datasets/mueller91/MLAAD/resolve/main/{urllib.parse.quote(p)}", token
                ).read()
            )
        except Exception as e:  # noqa: BLE001
            print(f"  skip {p}: {e}", flush=True)
            return
        if x is not None:
            save(work, rows, "mlaad", p.removeprefix("fake/"), x, 1, g)

    with ThreadPoolExecutor(6) as ex:  # 16 drew HTTP 429 from Hugging Face
        list(ex.map(one, jobs))
    return rows


def hf_files(repo: str, prefix: str, token: str | None) -> list[str]:
    d = prefix.rsplit("/", 1)[0]
    out, url = [], f"{HF}/api/datasets/{repo}/tree/main/{d}"
    while url:  # the listing is paged (Link: rel="next")
        r = http(url, token)
        out += json.load(r)
        link, url = r.headers.get("Link", ""), None
        if 'rel="next"' in link:
            url = link.split("<")[1].split(">")[0]
    return sorted(
        x["path"] for x in out if x["path"].startswith(prefix) and x["path"].endswith(".parquet")
    )


def prep_parquet(work: Path, per_source: int, token: str | None) -> list:
    """Real speech from parquet shards: random row groups of a few random shards per prefix."""
    import pyarrow.parquet as pq

    rows = []
    rnd = random.Random(99)
    jobs = []
    for name, repo, prefixes in EXTRA_REAL:
        per_prefix = max(1, per_source // len(prefixes))
        for pre in prefixes:
            files = hf_files(repo, pre, token)
            k = min(len(files), 1 if len(prefixes) > 3 else 4)
            for f in rnd.sample(files, k):
                jobs.append((name, repo, f, per_prefix // k + 1, rnd.randrange(1 << 30)))

    def one(job):
        name, repo, f, want, seed = job
        got, out = 0, []
        try:
            pf = pq.ParquetFile(
                io.BufferedReader(
                    RangeFile(f"{HF}/datasets/{repo}/resolve/main/{f}", token), 1 << 22
                )
            )
            rg = list(range(pf.metadata.num_row_groups))
            r = random.Random(seed)
            r.shuffle(rg)
            for g in rg:
                if got >= want:
                    break
                col = pf.read_row_group(g, columns=["audio"]).column("audio").to_pylist()
                idx = list(range(len(col)))
                r.shuffle(idx)
                for i in idx[: max(1, (want - got) // 2 + 1)]:  # spread over row groups
                    a = col[i]
                    data = a.get("bytes") if isinstance(a, dict) else None
                    x = to16k(data) if data else None
                    if x is None or len(x) < int(1.5 * SR):
                        continue
                    out.append((f"{f.replace('/', '_')}_{g}_{i}", x))
                    got += 1
                    if got >= want:
                        break
        except Exception as e:  # noqa: BLE001
            print(f"  skip {repo}/{f}: {e}", flush=True)
        return name, f, out

    with ThreadPoolExecutor(4) as ex:
        for name, f, out in ex.map(one, jobs):
            for key, x in out:
                save(work, rows, name, key, x, 0, f"{name}/{f.split('/')[0]}")
            print(f"{name} {f}: {len(out)}", flush=True)
    return rows


def prep_asv5(work: Path, parts: list[str], max_each: int) -> list:
    proto = {}
    with tarfile.open(
        fileobj=io.BufferedReader(Resuming(ZENODO + "ASVspoof5_protocols.tar.gz")), mode="r|gz"
    ) as tf:
        for m in tf:
            if m.name.endswith("ASVspoof5.train.tsv"):
                for ln in tf.extractfile(m).read().decode().splitlines():
                    c = ln.split()
                    proto[c[1]] = (c[0], c[-2], c[-3])  # speaker, label, attack
    rows, cnt = [], {0: 0, 1: 0}
    for pi, part in enumerate(parts):
        try:
            with tarfile.open(
                fileobj=io.BufferedReader(Resuming(ZENODO + part), 1 << 20), mode="r|"
            ) as tf:
                for m in tf:
                    if not (m.isfile() and m.name.endswith(".flac")):
                        continue
                    spk, lab, att = proto.get(Path(m.name).stem, (None, None, None))
                    y = 0 if lab == "bonafide" else 1
                    if cnt[0] >= max_each * (pi + 1) and cnt[1] >= max_each * (pi + 1):
                        break
                    if (
                        lab is None
                        or cnt[y] >= max_each * (pi + 1)
                        or (y == 1 and random.random() > 0.15)
                    ):
                        continue
                    x = to16k(tf.extractfile(m).read())
                    if x is not None:
                        save(
                            work,
                            rows,
                            "asv5",
                            Path(m.name).stem,
                            x,
                            y,
                            f"{'bona' if y == 0 else att}",
                        )
                        cnt[y] += 1
        except (tarfile.ReadError, RuntimeError) as e:  # keep the clips read so far
            print(f"asv5 {part}: stopped early ({e})", flush=True)
        print(f"asv5 {part}: bona fide {cnt[0]}, spoof {cnt[1]}", flush=True)
    return rows


def prep(work: Path, a) -> None:
    work.mkdir(parents=True, exist_ok=True)
    random.seed(1234)
    rows = []
    tok = a.hf_token or os.environ.get("HF_TOKEN", "")
    if a.extra_real_per_source > 0:
        rows += prep_parquet(work, a.extra_real_per_source, tok or None)
    rows += prep_fleurs(work, a.fleurs_per_lang)
    rows += prep_asv5(work, a.asv5_parts.split(","), a.asv5_max)
    rows += prep_mlaad(work, a.mlaad_per_model, tok)
    with (work / "mix.tsv").open("w") as fh:
        fh.write("path\tlabel\tsource\tgroup\n")
        fh.writelines(f"{p}\t{y}\t{s}\t{g}\n" for p, y, s, g in rows)
    tot = {(s, y): 0 for _, y, s, _ in rows}
    for _, y, s, _ in rows:
        tot[(s, y)] += 1
    print(
        "mix:",
        {f"{s}/{'fake' if y else 'real'}": n for (s, y), n in sorted(tot.items())},
        flush=True,
    )


# --- prep3 (v3 additions): more real languages, plus fakes made here with open TTS models --------
# Real: MLS non-English (facebook/multilingual_librispeech, CC BY 4.0; read audiobooks) and
#   GLOBE v2 (MushanW/GLOBE_V2, CC0; English read by speakers of many accents, from Common Voice).
# Fake: Piper voices (rhasspy/piper-voices; the code is MIT, each voice's training data has its
#   own licence, saved in prep3_voices.json) and Kokoro-82M (hexgrad/Kokoro-82M, Apache 2.0),
#   reading FLEURS *train* transcripts (CC BY 4.0). Voices trained on LJ Speech, VCTK or
#   LibriTTS (the Podonos real sources) are skipped, so their speakers never sound "fake".
MLS_LANGS = ["dutch", "french", "german", "italian", "polish", "portuguese", "spanish"]
PIPER_FAMILIES = {"hi", "bn", "gu", "kn", "ml", "mr", "ne", "ta", "te", "ur", "en", "es", "fr",
                  "it", "pt"}  # fmt: skip
PIPER_SKIP = ("ljspeech", "vctk", "libritts")
PIPER_INDIC = {"hi", "bn", "gu", "kn", "ml", "mr", "ne", "ta", "te", "ur"}
# Piper language family / Kokoro lang code -> FLEURS folder whose train transcripts it reads
TEXT_LANG = {"hi": "hi_in", "bn": "bn_in", "gu": "gu_in", "kn": "kn_in", "ml": "ml_in",
             "mr": "mr_in", "ne": "ne_np", "ta": "ta_in", "te": "te_in", "ur": "ur_pk",
             "en": "en_us", "es": "es_419", "fr": "fr_fr", "it": "it_it", "pt": "pt_br",
             "a": "en_us", "b": "en_us", "h": "hi_in", "e": "es_419", "f": "fr_fr", "i": "it_it",
             "p": "pt_br"}  # fmt: skip
KOKORO_LANGS = "abhefip"  # Japanese and Chinese need extra packages


def fleurs_texts(code: str) -> list[str]:
    url = f"{HF}/datasets/google/fleurs/resolve/main/data/{code}/train.tsv"
    out = []
    for ln in http(url).read().decode("utf-8", "replace").splitlines():
        c = ln.split("\t")
        if len(c) > 2 and 20 <= len(c[2]) <= 220:
            out.append(c[2])
    return sorted(set(out))


def _norm(x: np.ndarray, sr: int) -> np.ndarray | None:
    """float or int16 mono at sr -> int16 at 16 kHz through ffmpeg (same path as real clips)."""
    if x.dtype != np.int16:
        x = (np.clip(x, -1, 1) * 32767).astype(np.int16)
    p = subprocess.run(["ffmpeg", "-v", "error", "-nostdin", "-f", "s16le", "-ar", str(sr), "-ac",
                        "1", "-i", "pipe:0", "-ar", str(SR), "-f", "s16le", "pipe:1"],
                       input=x.tobytes(), capture_output=True)  # fmt: skip
    y = np.frombuffer(p.stdout, dtype=np.int16)
    if p.returncode or len(y) < int(1.5 * SR):
        return None
    return y[:KEEP].copy()


def prep_mls(work: Path, per_lang: int, tars_per_lang: int) -> list:
    rows, rnd = [], random.Random(7)
    for lang in MLS_LANGS:
        try:
            files = [f for f in hf_files_any("facebook/multilingual_librispeech",
                                             f"data/mls_{lang}/train/audio/", None)
                     if f.endswith(".tar.gz")]  # fmt: skip
        except Exception as e:  # noqa: BLE001
            print(f"mls {lang}: no listing ({e})", flush=True)
            continue
        picks = rnd.sample(files, min(tars_per_lang, len(files)))
        each, n = max(1, per_lang // max(1, len(picks))), 0

        def one(f):
            got = []
            url = f"{HF}/datasets/facebook/multilingual_librispeech/resolve/main/{f}"
            try:  # the start of each tar is enough: stop after `each` clips
                with tarfile.open(
                    fileobj=io.BufferedReader(Resuming(url), 1 << 20), mode="r|gz"
                ) as tf:
                    for m in tf:
                        if len(got) >= each:
                            break
                        if m.isfile() and m.name.endswith(".flac"):
                            x = to16k(tf.extractfile(m).read())
                            if x is not None and len(x) >= int(1.5 * SR):
                                got.append((Path(m.name).stem, x))
            except Exception as e:  # noqa: BLE001
                print(f"  skip {f}: {e}", flush=True)
            return got

        with ThreadPoolExecutor(4) as ex:
            for got in ex.map(one, picks):
                for key, x in got:
                    save(work, rows, "mls", f"{lang}/{key}", x, 0, f"mls/{lang}")
                    n += 1
        print(f"mls {lang}: {n}", flush=True)
    return rows


def hf_files_any(repo: str, d: str, token: str | None) -> list[str]:
    out, url = [], f"{HF}/api/datasets/{repo}/tree/main/{d.rstrip('/')}"
    while url:
        r = http(url, token)
        out += json.load(r)
        link, url = r.headers.get("Link", ""), None
        if 'rel="next"' in link:
            url = link.split("<")[1].split(">")[0]
    return sorted(x["path"] for x in out if x["type"] == "file")


def prep_globe(work: Path, n_clips: int, shards: int) -> list:
    import pyarrow.parquet as pq

    rows, rnd = [], random.Random(11)
    files = [f for f in hf_files_any("MushanW/GLOBE_V2", "data", None) if "/train-" in f]
    picks = rnd.sample(files, min(shards, len(files)))
    want = n_clips // len(picks) + 1

    def one(f):
        got, r = [], random.Random(f)
        try:
            pf = pq.ParquetFile(
                io.BufferedReader(
                    RangeFile(f"{HF}/datasets/MushanW/GLOBE_V2/resolve/main/{f}"), 1 << 22
                )
            )
            rg = list(range(pf.metadata.num_row_groups))
            r.shuffle(rg)
            for g in rg[:4]:
                t = pf.read_row_group(g, columns=["audio", "speaker_id", "accent"]).to_pylist()
                r.shuffle(t)
                for i, row in enumerate(t[: want // 4 + 1]):
                    x = to16k(row["audio"]["bytes"])
                    if x is not None and len(x) >= int(1.5 * SR):
                        got.append((f"{Path(f).stem}_{g}_{i}", x, row["accent"] or "?"))
        except Exception as e:  # noqa: BLE001
            print(f"  skip {f}: {e}", flush=True)
        return got

    with ThreadPoolExecutor(4) as ex:
        for got in ex.map(one, picks):
            for key, x, acc in got:
                save(work, rows, "globe", key, x, 0, f"globe/{acc}")
    print(f"globe: {len(rows)} clips, {len({r[3] for r in rows})} accents", flush=True)
    return rows


def prep_piper(work: Path, per_voice: int, deadline: float) -> list:
    from piper import PiperVoice, SynthesisConfig

    vj = json.load(http(f"{HF}/rhasspy/piper-voices/resolve/main/voices.json"))
    voices = sorted(k for k, v in vj.items() if v["language"]["family"] in PIPER_FAMILIES
                    and not any(s in k for s in PIPER_SKIP))  # fmt: skip
    rnd, rows, texts, info = random.Random(21), [], {}, {}
    vdir = Path("/tmp/piper_voices")
    vdir.mkdir(exist_ok=True)
    for k in voices:
        if time.time() > deadline:
            print("piper: time budget used, stopping", flush=True)
            break
        v = vj[k]
        fam = v["language"]["family"]
        n = per_voice * (2 if fam in PIPER_INDIC else 1)
        onnx = next(f for f in v["files"] if f.endswith(".onnx"))
        base = f"{HF}/rhasspy/piper-voices/resolve/main/"
        try:
            for f in (onnx, onnx + ".json"):
                dst = vdir / Path(f).name
                if not dst.exists():
                    dst.write_bytes(http(base + urllib.parse.quote(f)).read())
            card = (
                http(base + urllib.parse.quote(str(Path(onnx).parent / "MODEL_CARD")))
                .read()
                .decode("utf-8", "replace")
            )
            info[k] = [
                ln.strip("* ").strip() for ln in card.splitlines() if "icense" in ln or "URL" in ln
            ]
            voice = PiperVoice.load(str(vdir / Path(onnx).name))
            code = TEXT_LANG[fam]
            texts.setdefault(code, fleurs_texts(code))
        except Exception as e:  # noqa: BLE001
            print(f"  skip voice {k}: {e}", flush=True)
            continue
        got = 0
        for _ in range(n * 2):
            if got >= n:
                break
            cfg = SynthesisConfig(speaker_id=rnd.randrange(v["num_speakers"]) if v["num_speakers"] > 1 else None,
                                  length_scale=rnd.uniform(0.85, 1.2), noise_scale=rnd.uniform(0.5, 0.8),
                                  noise_w_scale=rnd.uniform(0.6, 1.0))  # fmt: skip
            try:
                ch = list(voice.synthesize(rnd.choice(texts[code]), syn_config=cfg))
                x = _norm(np.concatenate([c.audio_int16_array for c in ch]), ch[0].sample_rate)
            except Exception as e:  # noqa: BLE001
                print(f"  {k}: {e}", flush=True)
                continue
            if x is not None:
                save(work, rows, "piper", f"{k}/{got}", x, 1, f"piper/{k}")
                got += 1
        print(f"piper {k}: {got}", flush=True)
        (vdir / Path(onnx).name).unlink(missing_ok=True)
    (work / "prep3_voices.json").write_text(json.dumps(info, indent=1, ensure_ascii=False))
    return rows


def prep_kokoro(work: Path, per_voice: int, deadline: float) -> list:
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    import torch

    try:
        from kokoro import KPipeline
    except Exception as e:  # noqa: BLE001  keep the rest of the mix if Kokoro won't load
        print(f"kokoro: not available ({e}); skipped", flush=True)
        return []

    torch.set_num_threads(os.cpu_count() or 4)
    names = [p.split("/")[-1][:-3] for p in
             (x["path"] for x in json.load(http(f"{HF}/api/models/hexgrad/Kokoro-82M/tree/main/voices")))]  # fmt: skip
    rnd, rows, model = random.Random(31), [], None
    for lc in KOKORO_LANGS:
        vs = sorted(n for n in names if n[0] == lc)
        if not vs or time.time() > deadline:
            continue
        try:
            pipe = KPipeline(lang_code=lc, repo_id="hexgrad/Kokoro-82M", model=model or True)
            model = pipe.model
            texts = fleurs_texts(TEXT_LANG[lc])
        except Exception as e:  # noqa: BLE001
            print(f"kokoro {lc}: skipped ({e})", flush=True)
            continue
        for vname in vs:
            got = 0
            for _ in range(per_voice * 2):
                if got >= per_voice or time.time() > deadline:
                    break
                try:
                    aud = [
                        a
                        for _, _, a in pipe(
                            rnd.choice(texts), voice=vname, speed=rnd.uniform(0.85, 1.15)
                        )
                    ]
                    x = _norm(np.concatenate([a.numpy() for a in aud if a is not None]), 24000)
                except Exception as e:  # noqa: BLE001
                    print(f"  {vname}: {e}", flush=True)
                    continue
                if x is not None:
                    save(work, rows, "kokoro", f"{vname}/{got}", x, 1, f"kokoro/{vname}")
                    got += 1
            print(f"kokoro {vname}: {got}", flush=True)
    return rows


def prep3(work: Path, a) -> None:
    """The v3 additions only; train on mix.tsv + mix3.tsv together (paths don't overlap)."""
    work.mkdir(parents=True, exist_ok=True)
    random.seed(4321)
    t0, rows = time.time(), []
    rows += prep_mls(work, a.mls_per_lang, a.mls_tars)
    rows += prep_globe(work, a.globe_clips, a.globe_shards)
    left = a.prep_hours * 3600 - (time.time() - t0)
    rows += prep_piper(work, a.piper_per_voice, time.time() + left * 0.45)
    rows += prep_kokoro(work, a.kokoro_per_voice, t0 + a.prep_hours * 3600)
    with (work / "mix3.tsv").open("w") as fh:
        fh.write("path\tlabel\tsource\tgroup\n")
        fh.writelines(f"{p}\t{y}\t{s}\t{g}\n" for p, y, s, g in rows)
    tot = {}
    for _, y, s, _ in rows:
        tot[f"{s}/{'fake' if y else 'real'}"] = tot.get(f"{s}/{'fake' if y else 'real'}", 0) + 1
    print(f"mix3: {tot} in {(time.time() - t0) / 3600:.2f} h", flush=True)


# EARS files that are not plain speech, and whispering, are left out
EARS_SKIP = ("nonverbal", "vegetative", "interjection", "melodic", "whisper")
EARS_URL = "https://github.com/facebookresearch/ears_dataset/releases/download/dataset/"


def studio16k(data: bytes, rng: random.Random) -> np.ndarray | None:
    """to16k, then a usual speech level (RMS -28 to -16 dBFS): EARS sits near -36 dBFS, far below
    every other source, and "quiet" must not come to mean "real". None if short or near silent."""
    x = to16k(data)
    if x is None or len(x) < int(1.5 * SR):
        return None
    y = x.astype(np.float32) / 32768
    rms = float(np.sqrt(np.mean(y**2)))
    if rms < 10 ** (-55 / 20):
        return None
    k = min(10 ** (rng.uniform(-28, -16) / 20) / rms, 0.97 / float(np.abs(y).max()))
    return (y * k * 32767).astype(np.int16)


def prep_ears(work: Path, per_speaker: int, speakers: int = 107) -> list:
    """A few files of each speaker's zip, read with range requests (each zip is ~600 MB)."""
    import zipfile

    def one(k):
        spk, got = f"p{k:03d}", []
        r = random.Random(spk)
        try:
            z = zipfile.ZipFile(io.BufferedReader(RangeFile(EARS_URL + spk + ".zip"), 1 << 20))
            names = sorted(n for n in z.namelist() if n.endswith(".wav")
                           and not any(w in n for w in EARS_SKIP))  # fmt: skip
            r.shuffle(names)
            for n in names:
                if len(got) >= per_speaker:
                    break
                x = studio16k(z.read(n), r)
                if x is not None:
                    got.append((f"{spk}/{Path(n).stem}", x))
        except Exception as e:  # noqa: BLE001
            print(f"  ears {spk}: stopped at {len(got)} ({e})", flush=True)
        return spk, got

    rows = []
    with ThreadPoolExecutor(8) as ex:
        for spk, got in ex.map(one, range(1, speakers + 1)):
            for key, x in got:
                save(work, rows, "ears", key, x, 0, f"ears/{spk}")
    print(f"ears: {len(rows)} clips, {len({r[3] for r in rows})} speakers", flush=True)
    return rows


def prep_studio(work: Path, name: str, repo: str, prefix: str, n_clips: int, shards: int) -> list:
    import pyarrow.parquet as pq

    files = hf_files(repo, prefix, None)
    picks = random.Random(17).sample(files, min(shards, len(files)))
    want = n_clips // len(picks) + 1

    def one(f):
        got, r = [], random.Random(f)
        try:
            pf = pq.ParquetFile(
                io.BufferedReader(RangeFile(f"{HF}/datasets/{repo}/resolve/main/{f}"), 1 << 22)
            )
            cols = ["audio"] + [c for c in ("speaker_id",) if c in pf.schema_arrow.names]
            rg = list(range(pf.metadata.num_row_groups))
            r.shuffle(rg)
            for g in rg[:2]:
                t = pf.read_row_group(g, columns=cols).to_pylist()
                idx = list(range(len(t)))
                r.shuffle(idx)
                for i in idx[: want // min(2, len(rg)) + 1]:
                    x = studio16k(t[i]["audio"]["bytes"], r)
                    if x is not None:
                        got.append((f"{Path(f).stem}_{g}_{i}", x, t[i].get("speaker_id") or "one"))
        except Exception as e:  # noqa: BLE001
            print(f"  skip {repo}/{f}: {e}", flush=True)
        return got

    rows = []
    with ThreadPoolExecutor(4) as ex:
        for got in ex.map(one, picks):
            for key, x, spk in got:
                save(work, rows, name, key, x, 0, f"{name}/{spk}")
    print(f"{name}: {len(rows)} clips, {len({r[3] for r in rows})} speakers", flush=True)
    return rows


def prep4(work: Path, a) -> None:
    """The v4 additions only: clean studio English, real. Stops if a source came out too small."""
    work.mkdir(parents=True, exist_ok=True)
    random.seed(99)
    t0 = time.time()
    rows = prep_ears(work, a.ears_per_speaker, a.ears_speakers)
    n_ears = len(rows)
    rows += prep_studio(work, "expresso", "ylacombe/expresso", "read/train", a.expresso_clips, 6)
    n_exp = len(rows) - n_ears
    rows += prep_studio(work, "jenny", "reach-vb/jenny_tts_dataset", "data/train", a.jenny_clips, 4)
    n_jen = len(rows) - n_ears - n_exp
    for name, n, want in (("ears", n_ears, a.ears_per_speaker * a.ears_speakers),
                          ("expresso", n_exp, a.expresso_clips), ("jenny", n_jen, a.jenny_clips)):  # fmt: skip
        if n < want // 2:  # fail now, not after 7 GPU hours without the data this run is about
            sys.exit(f"{name}: only {n} of {want} clips; run again later")
    with (work / "mix4.tsv").open("w") as fh:
        fh.write("path\tlabel\tsource\tgroup\n")
        fh.writelines(f"{p}\t{y}\t{s}\t{g}\n" for p, y, s, g in rows)
    print(f"mix4: {len(rows)} real clips in {(time.time() - t0) / 60:.1f} min", flush=True)


# --- augmentation ---------------------------------------------------------------------------
def _ff(args: list[str], data: bytes) -> bytes:
    p = subprocess.run(
        ["ffmpeg", "-v", "error", "-nostdin"] + args, input=data, capture_output=True
    )
    if p.returncode:
        raise RuntimeError(p.stderr.decode(errors="replace")[-200:])
    return p.stdout


def _encoders() -> set[str]:
    out = subprocess.run(
        ["ffmpeg", "-hide_banner", "-encoders"], capture_output=True, text=True
    ).stdout
    return {ln.split()[1] for ln in out.splitlines()[10:] if len(ln.split()) > 1}


CHANNELS = [  # (name, sample rate, ffmpeg encode args, container); kept if the encoder exists
    ("mp3", 16000, ["-c:a", "libmp3lame", "-b:a", "{b}k"], "mp3", [32, 64, 128]),
    ("aac", 16000, ["-c:a", "aac", "-b:a", "{b}k"], "adts", [24, 48, 96]),
    ("vorbis", 16000, ["-c:a", "libvorbis", "-q:a", "{b}"], "ogg", [1, 4]),
    ("opus", 16000, ["-c:a", "libopus", "-b:a", "{b}k"], "ogg", [12, 24, 48]),
    ("alaw", 8000, ["-c:a", "pcm_alaw"], "alaw", [0]),
    ("mulaw", 8000, ["-c:a", "pcm_mulaw"], "mulaw", [0]),
    ("gsm", 8000, ["-c:a", "libgsm"], "gsm", [0]),
    ("amrnb", 8000, ["-c:a", "libopencore_amrnb", "-b:a", "{b}"], "amr", [7950, 12200]),
    ("amrwb", 16000, ["-c:a", "libvo_amrwbenc", "-b:a", "{b}"], "amr", [12650, 23850]),
    ("g722", 16000, ["-c:a", "g722"], "g722", [0]),
]


# Phone codecs that distribution ffmpeg cannot encode, called through their Ubuntu libraries
# (libopencore-amrnb0, libvo-amrwbenc0: Apache 2.0; libbcg729-0: GPL 3): the codecs of real mobile
# and VoIP calls. EVS has no packaged encoder and is not simulated.
NATIVE = {
    "amrnb": "libopencore-amrnb.so.0",
    "amrwb": "libvo-amrwbenc.so.0",
    "g729": "libbcg729.so.0",
}
_LIBS: dict = {}


def native_codecs() -> list[str]:
    """Names of the NATIVE codecs whose library is installed (loaded once per process)."""
    if not _LIBS:
        for name, so in NATIVE.items():
            try:
                lib = ctypes.CDLL(so)
            except OSError:
                _LIBS[name] = None
                continue
            for f in ("Encoder_Interface_init", "E_IF_init", "initBcg729EncoderChannel",
                      "initBcg729DecoderChannel"):  # fmt: skip
                if hasattr(lib, f):
                    getattr(lib, f).restype = ctypes.c_void_p
            _LIBS[name] = lib
    return [n for n, lib in _LIBS.items() if lib is not None]


def phone_codec(x: np.ndarray, name: str, rng: random.Random) -> np.ndarray:
    """Band-limit, encode and decode 16 kHz float speech with AMR-NB, AMR-WB or G.729."""
    native_codecs()
    lib = _LIBS[name]
    csr, n = (16000, 320) if name == "amrwb" else (8000, 80 if name == "g729" else 160)
    band = "highpass=f=50,lowpass=f=7000" if csr == 16000 else "highpass=f=300,lowpass=f=3400"
    raw = ["-f", "f32le", "-ac", "1"]
    pcm = _ff(raw + ["-ar", str(SR), "-i", "pipe:0", "-af", band, "-ar", str(csr), "-f", "s16le",
                     "pipe:1"], np.clip(x, -1, 1).astype("<f4").tobytes())  # fmt: skip
    s = np.frombuffer(pcm, "<i2")
    s = np.pad(s, (0, -len(s) % n)).astype(np.int16)  # own, writable, whole frames
    ptr = ctypes.c_void_p
    buf = (ctypes.c_uint8 * 64)()
    if name == "g729":
        size = ctypes.c_uint8()
        e, d = ptr(lib.initBcg729EncoderChannel(0)), ptr(lib.initBcg729DecoderChannel())
        y = np.zeros_like(s)
        for i in range(0, len(s), n):
            lib.bcg729Encoder(e, ptr(s[i:].ctypes.data), buf, ctypes.byref(size))
            lib.bcg729Decoder(d, buf, size, 0, 0, 0, ptr(y[i:].ctypes.data))
        lib.closeBcg729EncoderChannel(e)
        lib.closeBcg729DecoderChannel(d)
        demux, coded = ["-f", "s16le", "-ar", "8000", "-ac", "1"], y.tobytes()
    else:
        nb = name == "amrnb"
        mode = rng.choice([4, 5, 7] if nb else [1, 2, 4, 8])  # 7.4/7.95/12.2; 8.85 to 23.85 kb/s
        e = ptr(lib.Encoder_Interface_init(0) if nb else lib.E_IF_init())
        out = [b"#!AMR\n" if nb else b"#!AMR-WB\n"]
        for i in range(0, len(s), n):
            fr = ptr(s[i:].ctypes.data)
            k = (lib.Encoder_Interface_Encode(e, mode, fr, buf, 0) if nb
                 else lib.E_IF_encode(e, mode, fr, buf, 0))  # fmt: skip
            out.append(bytes(buf[:k]))
        lib.Encoder_Interface_exit(e) if nb else lib.E_IF_exit(e)
        demux, coded = ["-f", "amr"], b"".join(out)
    y = np.frombuffer(
        _ff(demux + ["-i", "pipe:0"] + raw + ["-ar", str(SR), "pipe:1"], coded), "<f4"
    )
    return y[: len(x)] if len(y) >= len(x) else np.pad(y, (0, len(x) - len(y)))


# --- prep6: AI copies of our own real training clips --------------------------------------------
# Each engine turns a real clip into features and back into sound, so the copy keeps the words,
# speaker and room, and only the machine's traces differ. All weights allow commercial use: MIT
# (Vocos, BigVGAN, HiFi-GAN from SpeechT5, SNAC), BSD-3 (UnivNet), CC BY 4.0 (Mimi).
ENGINES = {  # name: (sample rate, share of the clips); BigVGAN is ~8x slower on a CPU
    "vocos": (24000, 1.0), "bigvgan": (24000, 0.4), "hifigan": (16000, 1.0),
    "univnet": (24000, 1.0), "snac": (24000, 1.0), "mimi": (24000, 1.0),
}  # fmt: skip


def engine(name: str):
    """A function from a mono float tensor at the engine's rate to its re-made waveform."""
    import torch
    import transformers as tf

    if name == "vocos":
        import types

        # vocos imports encodec only for a front end not used here, and it may not install
        sys.modules.setdefault("encodec", types.SimpleNamespace(EncodecModel=None))
        from vocos import Vocos

        m = Vocos.from_pretrained("charactr/vocos-mel-24khz").eval()
        return lambda w: m(w[None])
    if name == "snac":
        from snac import SNAC

        m = SNAC.from_pretrained("hubertsiuzdak/snac_24khz").eval()
        return lambda w: m(w[None, None])[0]
    if name == "mimi":
        m = tf.MimiModel.from_pretrained("kyutai/mimi").eval()
        return lambda w: m(w[None, None]).audio_values
    if name == "hifigan":
        m = tf.SpeechT5HifiGan.from_pretrained("microsoft/speecht5_hifigan").eval()
        f = tf.SpeechT5FeatureExtractor.from_pretrained("microsoft/speecht5_tts")
        return lambda w: m(torch.as_tensor(np.asarray(
            f(audio_target=w.numpy(), sampling_rate=16000, return_tensors="np")["input_values"])))  # fmt: skip
    if name == "univnet":
        m = tf.UnivNetModel.from_pretrained("dg845/univnet-dev").eval()
        f = tf.UnivNetFeatureExtractor.from_pretrained("dg845/univnet-dev")
        return lambda w: m(input_features=f(
            w.numpy(), sampling_rate=24000, return_tensors="pt")["input_features"]).waveforms  # fmt: skip
    from huggingface_hub import snapshot_download

    d = snapshot_download("nvidia/bigvgan_base_24khz_100band", ignore_patterns=["*optimizer*"])
    sys.path.insert(0, d)
    import bigvgan
    from meldataset import get_mel_spectrogram

    m = bigvgan.BigVGAN(bigvgan.load_hparams_from_json(d + "/config.json"), use_cuda_kernel=False)
    m.load_state_dict(torch.load(d + "/bigvgan_generator.pt", map_location="cpu",
                                 weights_only=True)["generator"])  # fmt: skip
    m.remove_weight_norm()
    m.eval()
    return lambda w: m(get_mel_spectrogram(w[None], m.h))


def copy_worker(job) -> list:
    """Copies one engine's share of the clips; returns mix rows."""
    import scipy.signal as ss
    import torch

    name, work, reals, stop, folder = job
    torch.set_num_threads(1)
    sr, rows, bad, make = ENGINES[name][0], [], 0, engine(name)
    up, down = (3, 2) if sr == 24000 else (1, 1)
    for k, r in enumerate(reals):
        if time.time() > stop:
            print(f"copies {name}: out of time at {k}/{len(reals)}", flush=True)
            break
        x = np.load(work / r[0]).astype(np.float32) / 32768
        try:
            w = ss.resample_poly(x, up, down).astype(np.float32) if sr != SR else x
            with torch.no_grad():
                y = make(torch.from_numpy(w)).float().numpy().reshape(-1)
            y = ss.resample_poly(y, down, up).astype(np.float32) if sr != SR else y
        except Exception as e:  # noqa: BLE001
            bad += 1
            if bad <= 3:
                print(f"copies {name}: {e!r}"[:300], flush=True)
            continue
        n = min(len(x), len(y))
        rms = float(np.sqrt(np.mean(y[:n] ** 2)) / (np.sqrt(np.mean(x[:n] ** 2)) + 1e-9))
        if n < 0.95 * len(x) or not 0.4 < rms < 2.5:  # not a faithful copy
            bad += 1
            continue
        f = f"clips/{folder}/{name}_{k:05d}.npy"
        np.save(work / f, (np.clip(y[:n], -1, 1) * 32767).astype(np.int16))
        rows.append([f, "1", "vcopy", f"vcopy/{name}"])
        if (k + 1) % 250 == 0:
            print(f"copies {name}: {k + 1}/{len(reals)}, {bad} rejected", flush=True)
    print(f"copies {name}: {len(rows)} done, {bad} rejected", flush=True)
    return rows


def prep6(
    work: Path, a, sources=("mix.tsv", "mix3.tsv"), out="mix6.tsv", folder="vcopy", twins=False
) -> None:
    """AI copies of the real clips listed in ``sources``; no clip is copied twice by one
    engine. ``twins``: the engines share out all clips, so each gets exactly one copy."""
    from concurrent.futures import ProcessPoolExecutor
    from multiprocessing import get_context

    real = [r for f in sources if (work / f).exists()
            for r in (ln.split("\t") for ln in (work / f).read_text().splitlines()[1:])
            if r[1] == "0"]  # fmt: skip
    rnd, by = random.Random(61), {}
    for r in real:
        by.setdefault(r[2], []).append(r)
    z = sum(math.sqrt(len(v)) for v in by.values())
    stop, jobs = time.time() + a.prep_hours * 3600, []
    (work / "clips" / folder).mkdir(parents=True, exist_ok=True)
    pool, total = rnd.sample(real, len(real)), sum(s for _, s in ENGINES.values())
    for name, (_, share) in ENGINES.items():
        if twins:
            k = math.ceil(len(real) * share / total)
            jobs.append((name, work, pool[:k], stop, folder))
            pool = pool[k:]
            continue
        pick = []
        for v in by.values():  # as in training: sources weigh by the square root of their size
            k = round(a.copies_per_engine * share * math.sqrt(len(v)) / z)
            pick += rnd.sample(v, min(k, len(v)))
        rnd.shuffle(pick)
        jobs.append((name, work, pick, stop, folder))
    with ProcessPoolExecutor(os.cpu_count() or 2, mp_context=get_context("spawn")) as ex:
        rows = [r for part in ex.map(copy_worker, jobs) for r in part]
    missing = set(ENGINES) - {r[3].split("/")[1] for r in rows}
    if missing or len(rows) < 0.5 * sum(len(j[2]) for j in jobs):
        sys.exit(f"only {len(rows)} copies; engines without any: {sorted(missing)}")
    head = ["path", "label", "source", "group"]
    (work / out).write_text("\n".join("\t".join(r) for r in [head, *rows]) + "\n")
    print(f"prep6: {len(rows)} AI copies", flush=True)


# --- prep7: Indian speech, real and fake --------------------------------------------------------
# hard1 showed v1 calling half of the real Indian-language clips fake. Real: IndicVoices (CC BY
# 4.0, gated: needs an account that accepted the terms), 22 languages, many speakers, phone-app
# recordings, conversations included. Fake: indic-synthetic-tele-speech (CC BY 4.0), 11 languages.
# prep6 then adds AI copies of the real ones, so that "Indian" never means "real".
INDICVOICES = ("assamese bengali bodo dogri gujarati hindi kannada kashmiri konkani maithili "
               "malayalam manipuri marathi nepali odia punjabi sanskrit santali sindhi tamil "
               "telugu urdu").split()  # fmt: skip
TELE = "sulabhkatiyar/indic-synthetic-tele-speech"


def prep7(work: Path, a) -> None:
    import pyarrow.parquet as pq

    tok = a.hf_token

    def tree(repo: str, d: str) -> list[str]:
        r = http(f"{HF}/api/datasets/{repo}/tree/main/{d}?limit=1000", tok)
        return sorted(x["path"] for x in json.load(r) if x["type"] == "file")

    def real(lang: str) -> list:
        rnd, rows, per_spk = random.Random(f"iv-{lang}"), [], {}
        shards = [f for f in tree("ai4bharat/IndicVoices", lang) if "/train-" in f]
        for f in rnd.sample(shards, min(4, len(shards))):
            pf = pq.ParquetFile(io.BufferedReader(
                RangeFile(f"{HF}/datasets/ai4bharat/IndicVoices/resolve/main/{f}", tok), 1 << 22))  # fmt: skip
            t = pf.read_row_group(rnd.randrange(pf.metadata.num_row_groups),
                                  columns=["speaker_id", "scenario", "audio_filepath"])  # fmt: skip
            got = 0
            for i in rnd.sample(range(t.num_rows), t.num_rows):
                if got >= a.indic_per_lang // 4 + 1:
                    break
                spk = str(t.column("speaker_id")[i].as_py())
                if per_spk.get(spk, 0) >= 3:
                    continue
                x = to16k(t.column("audio_filepath")[i].as_py()["bytes"])
                if x is None or float(np.sqrt(np.mean((x / 32768.0) ** 2))) < 1e-3:
                    continue
                per_spk[spk] = per_spk.get(spk, 0) + 1
                got += 1
                save(work, rows, "indicvoices", f"{lang}/{Path(f).stem}_{i}", x, 0, f"iv/{lang}")
        print(f"indicvoices {lang}: {len(rows)} clips, {len(per_spk)} speakers", flush=True)
        return rows

    def fake(f: str) -> list:
        rows, meta, audio = [], {}, {}
        with tarfile.open(
            fileobj=io.BytesIO(http(f"{HF}/datasets/{TELE}/resolve/main/{f}").read())
        ) as tf:
            for m in tf:
                if m.name.endswith(".json"):
                    meta[Path(m.name).stem] = json.load(tf.extractfile(m))
                elif m.name.endswith(".flac"):
                    audio[Path(m.name).stem] = tf.extractfile(m).read()
        rnd, keys = random.Random(f), sorted(meta.keys() & audio.keys())
        for k in rnd.sample(keys, min(a.tele_clips // 12 + 1, len(keys))):
            x, m = to16k(audio[k]), meta[k]
            if x is not None:
                save(work, rows, "indictele", f"{m['lang']}/{k}", x, 1,
                     f"tele/{m['engine']}/{m['voice']}".replace("\t", " "))  # fmt: skip
        return rows

    with ThreadPoolExecutor(4) as ex:
        rows = [r for part in ex.map(real, INDICVOICES) for r in part]
        chunks = random.Random(7).sample(tree(TELE, "audio"), 12)
        rows += [r for part in ex.map(fake, chunks) for r in part]
    n = [sum(int(r[1]) == y for r in rows) for y in (0, 1)]
    if n[0] < 0.7 * len(INDICVOICES) * a.indic_per_lang or n[1] < 0.7 * a.tele_clips:
        sys.exit(f"prep7: only {n[0]} real and {n[1]} fake clips; run again later")
    lines = ["path\tlabel\tsource\tgroup"] + ["\t".join(map(str, r)) for r in rows]
    (work / "mix7.tsv").write_text("\n".join(lines) + "\n")
    print(f"prep7: {n[0]} real, {n[1]} fake", flush=True)


def channel(x: np.ndarray, enc: set[str], rng: random.Random) -> np.ndarray:
    ok = [c for c in CHANNELS if c[2][1] in enc]
    phone = native_codecs() if PHONE_CODECS else []
    # each phone codec counts double: they are what real calls (and telephone tests) go through
    if phone and rng.random() < 2 * len(phone) / (2 * len(phone) + len(ok)):
        return phone_codec(x, rng.choice(phone), rng)
    name, csr, args, fmt, rates = rng.choice(ok)
    b = rng.choice(rates)
    args = [a.replace("{b}", str(b)) for a in args]
    raw = ["-f", "f32le", "-ac", "1"]
    band = "highpass=f=300,lowpass=f=3400" if csr == 8000 else "highpass=f=50,lowpass=f=7000"
    pre = ["-af", band] if rng.random() < 0.7 else []
    enc_args = ["-ar", str(SR), "-i", "pipe:0"] + pre + ["-ar", str(csr)] + args
    coded = _ff(raw + enc_args + ["-f", fmt, "pipe:1"],
                np.clip(x, -1, 1).astype("<f4").tobytes())  # fmt: skip
    demux = {"adts": ["-f", "aac"], "alaw": ["-f", "alaw", "-ar", "8000", "-ac", "1"],
             "mulaw": ["-f", "mulaw", "-ar", "8000", "-ac", "1"]}.get(fmt, ["-f", fmt])  # fmt: skip
    y = np.frombuffer(
        _ff(demux + ["-i", "pipe:0"] + raw + ["-ar", str(SR), "pipe:1"], coded), "<f4"
    )
    return y[: len(x)] if len(y) >= len(x) else np.pad(y, (0, len(x) - len(y)))


def reverb(x: np.ndarray, rng: random.Random) -> np.ndarray:
    """Synthetic room: exponentially decaying noise impulse response (RT60 0.15 to 0.9 s)."""
    rt60 = rng.uniform(0.15, 0.9)
    n = int(rt60 * SR)
    g = np.random.default_rng(rng.randrange(1 << 30))
    h = g.normal(0, 1, n) * np.exp(-6.9 * np.arange(n) / n)
    h[0] = rng.uniform(1, 4)  # direct path
    h = (h / np.sqrt(np.sum(h**2))).astype(np.float32)
    # FFT convolution: np.convolve is direct (O(n*m)) and crawled inside DataLoader workers
    # (v2 ran at ~55 s per step); this is the same result in a few milliseconds
    n_fft = 1 << (len(x) + n - 1).bit_length()
    y = np.fft.irfft(np.fft.rfft(x, n_fft) * np.fft.rfft(h, n_fft), n_fft)[: len(x)]
    return y * (np.sqrt(np.mean(x**2)) / (np.sqrt(np.mean(y**2)) + 1e-9))


REPLAY_P = 0.0  # set from --replay (v1 to v5: 0)
REVERB_P = 0.0  # set from --reverb (v1: 0)
PHONE_CODECS = True  # set from --phone-codecs (v1, v2: off)


def replay(x: np.ndarray, rng: random.Random) -> np.ndarray:
    """Played by a small loudspeaker in a room and recorded again (a simulation, not a recording)."""
    f = np.fft.rfftfreq(len(x), 1 / SR)
    lo, hi = rng.uniform(120, 450), rng.uniform(4500, 7800)
    curve = 1 / np.sqrt(1 + (lo / np.maximum(f, 1)) ** 4) / np.sqrt(1 + (f / hi) ** 8)
    for _ in range(3):  # peaks and dips of the speaker and the microphone
        c, w, g = rng.uniform(300, 6000), rng.uniform(0.15, 0.5), rng.uniform(-8, 8)
        curve *= 10 ** (g / 20 * np.exp(-0.5 * (np.log(np.maximum(f, 1) / c) / w) ** 2))
    y = np.fft.irfft(np.fft.rfft(x) * curve, len(x))
    peak, drive = float(np.max(np.abs(y))) + 1e-9, rng.uniform(0.3, 2.5)
    y = reverb(np.tanh(drive * y / peak).astype(np.float32), rng)
    p = float(np.mean(y**2)) + 1e-12
    noise = np.random.default_rng(rng.randrange(1 << 30)).normal(0, 1, len(y))
    y = y + noise * math.sqrt(p / 10 ** (rng.uniform(15, 35) / 10))
    return (y * (np.sqrt(np.mean(x**2)) / (np.sqrt(np.mean(y**2)) + 1e-9))).astype(np.float32)


def augment(x: np.ndarray, enc: set[str], rng: random.Random) -> np.ndarray:
    if rng.random() < REPLAY_P:
        x = replay(x, rng)
    if rng.random() < REVERB_P:
        x = reverb(x, rng)
    x = x * 10 ** (rng.uniform(-12, 6) / 20)
    if rng.random() < 0.6:
        try:
            x = channel(x, enc, rng)
        except Exception:  # noqa: BLE001
            pass
    if rng.random() < 0.3:
        p = float(np.mean(x**2)) + 1e-9
        x = x + np.random.default_rng(rng.randrange(1 << 30)).normal(0, 1, len(x)) * math.sqrt(
            p / 10 ** (rng.uniform(10, 40) / 10)
        )
    return np.clip(x, -1, 1).astype(np.float32)


def crop(x: np.ndarray, rng: random.Random | None) -> np.ndarray:
    if len(x) < CROP:
        x = np.tile(x, CROP // len(x) + 1)
    o = rng.randrange(len(x) - CROP + 1) if rng else (len(x) - CROP) // 2
    return x[o : o + CROP]


SHORT_MIN, SHORT_MIN5 = int(0.8 * SR), int(0.5 * SR)  # v4, v5


def short_cut(x: np.ndarray, rng: random.Random, least: int = SHORT_MIN) -> np.ndarray:
    """A random piece, ``least`` samples to 4 s; not repeated yet: codecs see a short file."""
    n = min(len(x), rng.randrange(least, CROP))
    level = float(np.sqrt(np.mean(x**2)))
    for _ in range(5):  # avoid landing on a pause
        o = rng.randrange(len(x) - n + 1)
        y = x[o : o + n]
        if float(np.sqrt(np.mean(y**2))) > 0.3 * level:
            break
    return y


def gate(x: np.ndarray, rng: random.Random) -> np.ndarray:
    """Digital silence in the pauses, as noise-gated recordings and many TTS files have."""
    n = len(x) // 160
    e = np.sqrt((x[: n * 160].reshape(n, 160) ** 2).mean(1))
    quiet = e < np.percentile(e, 95) * 10 ** (-rng.uniform(30, 45) / 20)
    y = x.copy()
    y[: n * 160][np.repeat(quiet, 160)] = 0
    return y


# --- model ----------------------------------------------------------------------------------
def build_model(pretrained: bool = True, backbone: str = BACKBONE, layers: int = 0):
    """``layers``: keep only the first ones (0 = all)."""
    import torch
    from torch import nn
    from transformers import Wav2Vec2Config, Wav2Vec2Model

    class Detector(nn.Module):
        def __init__(self):
            super().__init__()
            # layerdrop off: every layer must report its hidden state for the layer mix
            cfg = Wav2Vec2Config.from_pretrained(backbone, layerdrop=0.0)
            cfg.num_hidden_layers = layers or cfg.num_hidden_layers
            self.ssl = (Wav2Vec2Model.from_pretrained(backbone, config=cfg) if pretrained
                        else Wav2Vec2Model(cfg))  # fmt: skip
            c = self.ssl.config
            self.layer_w = nn.Parameter(torch.zeros(c.num_hidden_layers + 1))
            self.proj = nn.Sequential(nn.Linear(c.hidden_size, 256), nn.GELU(), nn.Dropout(0.1))
            self.att = nn.Sequential(nn.Linear(256, 128), nn.Tanh(), nn.Linear(128, 1))
            self.head = nn.Linear(512, 1)

        def forward(self, wav, n=None):
            """``n``: the true length of each clip in samples; what follows is padding."""
            mask = None
            if n is None:
                wav = (wav - wav.mean(1, keepdim=True)) / (wav.std(1, keepdim=True) + 1e-7)
            else:
                mask = torch.arange(wav.shape[1], device=wav.device)[None] < n[:, None]
                k = n[:, None].float()
                mean = (wav * mask).sum(1, keepdim=True) / k
                var = (((wav - mean) * mask) ** 2).sum(1, keepdim=True) / (k - 1)
                wav = (wav - mean) * mask / (var.sqrt() + 1e-7)
            hs = self.ssl(wav, attention_mask=None if mask is None else mask.long(),
                          output_hidden_states=True).hidden_states  # fmt: skip
            w = torch.softmax(self.layer_w, 0)
            z = self.proj(torch.stack(hs).mul(w[:, None, None, None]).sum(0).float())
            e = self.att(z).squeeze(-1).float()
            if n is not None:
                frames = self.ssl._get_feat_extract_output_lengths(n)
                t = torch.arange(e.shape[1], device=e.device)[None]
                e = e.masked_fill(t >= frames[:, None], -1e9)
            a = torch.softmax(e, 1)[..., None]
            mu = (a * z).sum(1)
            sd = torch.sqrt(((a * z * z).sum(1) - mu**2).clamp(min=1e-6))
            return self.head(torch.cat([mu, sd], 1)).squeeze(-1)

    m = Detector()
    # transformers 5 reports the last hidden state before the encoder's final layer norm,
    # transformers 4 after it. Every run trained on 5 (the norm's weights never moved), so take
    # it out: then both versions give the model the input it was trained on.
    m.ssl.encoder.layer_norm = nn.Identity()
    m.ssl.freeze_feature_encoder()
    return m


def load_ckpt(path: Path):
    """(model, native): ``native`` checkpoints (v5) hear short clips at their own length."""
    import torch

    c = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    m = build_model(False, c["backbone"], c.get("layers", 0))
    unused = ("ssl.encoder.layer_norm.weight", "ssl.encoder.layer_norm.bias")  # see build_model
    m.load_state_dict({k: v.float() for k, v in c["model"].items() if k not in unused})
    return m, c.get("native", False)


def eer(scores: np.ndarray, y: np.ndarray) -> float:
    o = np.argsort(-scores)
    f, r = y[o] == 1, y[o] == 0
    fnr = 1 - np.cumsum(f) / max(f.sum(), 1)
    fpr = np.cumsum(r) / max(r.sum(), 1)
    i = int(np.argmin(np.abs(fnr - fpr)))
    return float(100 * (fnr[i] + fpr[i]) / 2)


# --- training -------------------------------------------------------------------------------
def train(work: Path, out: Path, a) -> None:
    import torch
    from torch.utils.data import DataLoader, Dataset

    # one process per GPU when started by torchrun (v5); a.batch is the total over all of them
    rank, world = int(os.environ.get("RANK", 0)), int(os.environ.get("WORLD_SIZE", 1))
    main = rank == 0
    if world > 1:
        import torch.distributed as dist

        dist.init_process_group("nccl" if torch.cuda.is_available() else "gloo")
        torch.manual_seed(1000 + rank)
        if torch.cuda.is_available():
            torch.cuda.set_device(rank)
    batch = a.batch // world
    native = bool(a.native_short)
    least = SHORT_MIN5 if native else SHORT_MIN

    out.mkdir(parents=True, exist_ok=True)
    # mix.tsv (v1, v2), then mix3.tsv if present (v3 additions); the v2 split stays the same
    names = ("mix.tsv", "mix3.tsv", "mix4.tsv", "mix6.tsv", "mix7.tsv", "mix7c.tsv")
    if a.mixes:
        names = tuple(a.mixes.split(","))
        if missing := [f for f in names if not (work / f).exists()]:
            sys.exit(f"--mixes: not in {work}: {missing}")
    if a.seed and world == 1:
        torch.manual_seed(a.seed)
    rows = [ln.split("\t") for f in names if (work / f).exists()
            for ln in (work / f).read_text().splitlines()[1:]]  # fmt: skip
    # validation: 5 % of the MLAAD models, of the Piper/Kokoro voices and of the EARS speakers (all
    # unseen in training) and a seeded 3 % of other clips
    by_group = ("mlaad", "piper", "kokoro", "ears", "vcopy")
    models = sorted({r[3] for r in rows if r[2] == "mlaad"})
    vg = set(random.Random(1234).sample(models, max(1, len(models) // 20)))
    for src in by_group[1:]:
        voices = sorted({r[3] for r in rows if r[2] == src})
        if voices:
            vg |= set(random.Random(1234).sample(voices, max(1, len(voices) // 20)))
    vr = random.Random(4321)
    isval = [(r[3] in vg) if r[2] in by_group else vr.random() < 0.03 for r in rows]
    # v9: readers and voices never trained on, scored apart at each validation. The usual validation set
    # stays as it was for v8: no clip of the watched sources joins it, and copies made by the engine it
    # holds out are not trained on either.
    watched = [ln.split("\t") for f in a.watch.split(",") if f
               for ln in (work / f).read_text().splitlines()[1:]]  # fmt: skip
    new = {r[2] for r in watched}
    if heard := {r[3] for r in watched if r[2] != "vcopy9"} & {r[3] for r in rows}:
        sys.exit(f"--watch: also in the training data: {sorted(heard)[:5]}")
    val = [r for r, v in zip(rows, isval, strict=True) if v and r[2] not in new]
    tr = [r for r, v in zip(rows, isval, strict=True) if not v or r[2] in new]
    tr = [r for r in tr if r[2] != "vcopy9" or r[3] not in vg]
    enc = _encoders()
    global REVERB_P, PHONE_CODECS, REPLAY_P
    REVERB_P, PHONE_CODECS, REPLAY_P = a.reverb, bool(a.phone_codecs), a.replay
    counts = {}
    for r in tr:
        k = f"{r[2]}/{'fake' if r[1] == '1' else 'real'}"
        counts[k] = counts.get(k, 0) + 1
    print(f"train {counts}; validation {len(val)}; GPU {rank + 1} of {world}", flush=True)
    print(f"phone codecs: {native_codecs() if PHONE_CODECS else 'off'}", flush=True)

    class DS(Dataset):
        def __init__(self, rs, aug):
            self.rs, self.aug = rs, aug

        def __len__(self):
            return len(self.rs)

        def __getitem__(self, i):
            r = self.rs[i]
            x = np.load(work / r[0]).astype(np.float32) / 32768
            rng = random.Random() if self.aug else None
            if self.aug:
                if rng.random() < a.gate:
                    x = gate(x, rng)
                short = rng.random() < a.short
                cut = short or (native and len(x) <= CROP)
                x = augment(
                    short_cut(x, rng, least) if short else x if cut else crop(x, rng), enc, rng
                )
            elif (fixed := random.Random(i)).random() < a.short:  # validation: same pieces always
                x = short_cut(x, fixed, least)
            if native and least <= len(x) < CROP:
                n = len(x)
                x = np.pad(x, (0, CROP - n))
            else:
                n = CROP
                if len(x) != CROP:
                    x = crop(x, None)  # repeat to 4 s, as in scoring
            return torch.from_numpy(np.ascontiguousarray(x)), float(r[1]), n

    # balance real and fake per batch through sample weights
    y = np.array([int(r[1]) for r in tr])
    if a.balance == "sqrt":
        # within each class, a source gets a share proportional to sqrt(its size), so big
        # sources (FLEURS, MLAAD) no longer drown the small, varied ones
        n = {}
        for r in tr:
            n[(r[1], r[2])] = n.get((r[1], r[2]), 0) + 1
        # --weights changes the share of some sources; real and fake stay at half each
        times = {k: float(v) for k, v in (x.split("=") for x in a.weights.split(",") if x)}
        if unknown := set(times) - {s for _, s in n}:
            sys.exit(f"--weights: no such source: {sorted(unknown)}")
        share = {k: math.sqrt(v) * times.get(k[1], 1) for k, v in n.items()}
        z = {c: sum(v for (c2, _), v in share.items() if c2 == c) for c in ("0", "1")}
        share = {k: v / z[k[0]] for k, v in share.items()}
        print("shares", {f"{s}/{c}": round(v, 3) for (c, s), v in share.items()}, flush=True)
        w = np.array([0.5 * share[(r[1], r[2])] / n[(r[1], r[2])] for r in tr])
    else:
        w = np.where(y == 1, 0.5 / max(y.sum(), 1), 0.5 / max((1 - y).sum(), 1))
    sampler = torch.utils.data.WeightedRandomSampler(
        torch.tensor(w), num_samples=len(tr) // world, replacement=True
    )
    nw = max(1, (os.cpu_count() or 2) // world)
    dl = DataLoader(
        DS(tr, True),
        batch,
        sampler=sampler,
        num_workers=nw,
        drop_last=True,
        persistent_workers=True,
    )
    vds = torch.utils.data.Subset(DS(val, False), range(rank, len(val), world))
    vdl = DataLoader(vds, batch * 2, num_workers=nw)
    wdl = DataLoader(torch.utils.data.Subset(DS(watched, False), range(rank, len(watched), world)),
                     batch * 2, num_workers=nw)  # fmt: skip

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"training on {dev}", flush=True)
    if a.init:  # go on from a trained checkpoint, with a new optimizer
        model, heard = load_ckpt(a.init)
        if len(model.layer_w) - 1 != (a.layers or len(model.layer_w) - 1) or heard != native:
            sys.exit("--init: the checkpoint has other --layers or --native-short")
        print(f"starting from {a.init}", flush=True)
    else:
        model = build_model(not a.random_init, a.backbone, a.layers)
    if native:  # the default of at least 2 masks would hide most of a 0.5 s clip
        model.ssl.config.mask_time_min_masks = 0
    model.ssl.masked_spec_embed.requires_grad_(world == 1)  # unused in steps without SpecAugment
    model = model.to(dev)
    model.ssl.gradient_checkpointing_enable({"use_reentrant": False})
    net = model
    if world > 1:
        net = torch.nn.parallel.DistributedDataParallel(
            model, device_ids=[rank] if dev == "cuda" else None, gradient_as_bucket_view=True
        )
    head = [p for n, p in model.named_parameters() if not n.startswith("ssl.")]
    body = [p for p in model.ssl.parameters() if p.requires_grad]
    opt = torch.optim.AdamW([{"params": body, "lr": a.lr},
                             {"params": head, "lr": a.lr * 20}], weight_decay=1e-4)  # fmt: skip
    total = a.max_steps
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lambda s: (
            min(1, (s + 1) / 500)
            * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * min(s, total) / total)))
        ),
    )
    scaler = torch.amp.GradScaler(enabled=dev == "cuda")
    lossf = torch.nn.BCEWithLogitsLoss()
    t0, step, best = time.time(), 0, 1e9
    log = (out / "metrics.jsonl").open("a") if main else open(os.devnull, "w")  # noqa: SIM115
    args = {k: str(v) for k, v in vars(a).items() if k != "hf_token"}  # never log the token
    info = {"backbone": a.backbone, "layers": a.layers, "gpus": world,
            "n_train": len(tr), "n_val": len(val), "val_groups": sorted(vg),
            "args": args, "crop_s": CROP / SR}  # fmt: skip
    if main:
        (out / "run_info.json").write_text(json.dumps(info, indent=1))

    def agree(v: float) -> float:
        """The first process's value, so that all stop at the same step."""
        if world == 1:
            return v
        t = torch.tensor([v], dtype=torch.float64, device=dev)
        dist.broadcast(t, 0)
        return float(t.item())

    def score(loader):
        model.eval()
        s, t = [], []
        with torch.no_grad(), torch.autocast(dev, dtype=torch.float16, enabled=dev == "cuda"):
            for xb, yb, nb in loader:
                s.append(model(xb.to(dev), nb.to(dev) if native else None).float().cpu().numpy())
                t.append(yb.numpy())
        model.train()
        s, t = np.concatenate(s), np.concatenate(t)
        if world > 1:
            parts = [None] * world
            dist.all_gather_object(parts, (s, t))
            s, t = (np.concatenate(v) for v in zip(*parts, strict=True))
        return s, t

    def validate(step: int) -> tuple[dict, float]:
        """(numbers to log, the error by which the best checkpoint is chosen)"""
        s, t = score(vdl)
        e = eer(s, t)
        rec = {"val_eer": round(e, 3), "val_acc": round(float(((s > 0) == (t == 1)).mean() * 100), 2)}
        if not watched:
            return rec, e
        s, t = score(wdl)
        rows_of = [i for k in range(world) for i in range(k, len(watched), world)]
        if not np.array_equal(t, [int(watched[i][1]) for i in rows_of]):
            sys.exit("--watch: scores and clips are out of order")
        w = eer(s, t)
        rec |= {"watch_eer": round(w, 3), "watch_real_flagged": round(float((s[t == 0] > 0).mean() * 100), 2),
                "watch_fake_caught": round(float((s[t == 1] > 0).mean() * 100), 2),
                "mean_eer": round((e + w) / 2, 3)}  # fmt: skip
        if main:
            lines = [f"{watched[i][0]}\t{watched[i][1]}\t{v:.4f}" for i, v in zip(rows_of, s, strict=True)]
            (out / f"watch_{step}.tsv").write_text("\n".join(lines) + "\n")
        return rec, (e + w) / 2

    if a.init:  # the starting model on this validation set; never saved as the best
        nums, first = validate(0)
        rec = {"step": 0, **nums}
        if main:
            print(rec, flush=True)
        log.write(json.dumps(rec) + "\n")
        if first > a.init_max_eer:  # wrongly loaded weights or data: stop before the GPU hours go
            sys.exit(f"--init: the starting model has {first:.1f} % error, over {a.init_max_eer} %")
    model.train()
    done, warm = False, 0.0
    while not done:
        for xb, yb, nb in dl:
            with torch.autocast(dev, dtype=torch.float16, enabled=dev == "cuda"):
                z = net(xb.to(dev), nb.to(dev) if native else None)
                loss = lossf(z.float(), yb.float().to(dev))
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            step += 1
            hours = elapsed = (time.time() - t0) / 3600
            if world > 1 and step % 20 == 0:
                hours = agree(hours)
            elif world > 1:
                hours = 0.0  # only a shared clock may end the run
            if step == a.time_after:
                warm = time.time()
            if a.time_after and step == 4 * a.time_after:
                # Fewer steps if this machine is too slow, with the learning rate still going to
                # its end; 12 % is kept for validation.
                per = (time.time() - warm) / (3 * a.time_after)
                total = min(total, int(agree(step + 0.88 * (a.hours - hours) * 3600 / per)))
                peak = torch.cuda.max_memory_allocated() / 1e9 if dev == "cuda" else 0
                if main:
                    print(f"{per:.2f} s per step, {peak:.1f} GB; {total} steps", flush=True)
            if step % 50 == 0 and main:
                print(f"step {step} loss {loss.item():.4f} {elapsed:.2f} h", flush=True)
            if step % a.val_every == 0 or hours > a.hours or step >= total:
                nums, e = validate(step)
                rec = {"step": step, "hours": round(elapsed, 3), **nums}
                if main:
                    print(rec, flush=True)
                log.write(json.dumps(rec) + "\n")
                log.flush()
                if e < best:
                    best = e
                    if main:
                        sd = {k: v.half().cpu() for k, v in model.state_dict().items()}
                        torch.save(
                            {"model": sd, "backbone": a.backbone, "layers": a.layers,
                             "native": native, "step": step, "val_eer": nums["val_eer"], **nums},
                            out / "best.pt",
                        )  # fmt: skip
                if hours > a.hours or step >= total:
                    done = True
                    break
    end = {"done": step, ("best_mean_eer" if watched else "best_val_eer"): best}
    if a.init:
        end["better_than_start"] = best < first
        if main:
            print(end, flush=True)
    log.write(json.dumps(end) + "\n")
    log.close()
    if world > 1:
        dist.destroy_process_group()


def probe(a) -> None:
    """Real training steps on made-up sound: fails now, before the data is prepared, if the model
    does not fit in memory with the share of the batch one GPU gets."""
    import torch

    m = build_model(not a.random_init, a.backbone, a.layers).cuda().train()
    m.ssl.gradient_checkpointing_enable({"use_reentrant": False})
    opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=1e-9)
    scaler = torch.amp.GradScaler(init_scale=256.0)
    k = a.batch // max(1, torch.cuda.device_count())
    for i in range(12):
        if i == 4:
            t = time.time()
        with torch.autocast("cuda", dtype=torch.float16):
            z = m(torch.randn(k, CROP).cuda(), torch.full((k,), CROP).cuda()).float()
            loss = torch.nn.functional.binary_cross_entropy_with_logits(z, torch.ones_like(z))
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        loss.item()
    n = sum(p.numel() for p in m.parameters()) / 1e6
    print(f"probe: {n:.0f}M parameters, {k} clips per GPU, {(time.time() - t) / 8:.2f} s per step, "
          f"peak {torch.cuda.max_memory_allocated() / 1e9:.1f} GB", flush=True)  # fmt: skip


# Stage a Kaggle script kernel runs (it gets no arguments): "kaggle" does everything on one GPU
# machine; "kaggle-prep" (CPU machine, no GPU hours) leaves /kaggle/working/mix.tar, and
# "kaggle-train" (GPU) reads that tar from an attached kernel output and only trains.
ECHO = "EchoFake/EchoFake"  # MIT; clones and real speech, both also replayed and re-recorded
INDICTTS = "SherryT997/IndicTTS-Deepfake-Challenge-Data"  # CC BY 4.0
# languages of INDICTTS never trained on, so hard1 can still test them: a seeded 8 of its 16,
# random.Random("v7-heldout").sample(sorted(languages), 8), fixed before any v7 result
V7_HELD_OUT = {"Assamese", "Bengali", "Dogri", "English", "Malayalam", "Marathi", "Sanskrit",
               "Tamil"}  # fmt: skip


# hashes of the EchoFake speakers heard in hard1: experiments/hard_test/echofake_speakers.txt, pasted
# in here for a Kaggle run, which has no copy of the repository
V7_SKIP = ""


def prep8(work: Path, a) -> None:
    """v7: mix8.tsv (EchoFake, train split) and mix8i.tsv (IndicTTS, 8 of 16 languages)."""
    import pyarrow.parquet as pq

    def table(repo: str, f: str, buf: int = 1 << 22):
        url = f"{HF}/datasets/{repo}/resolve/main/{f}"
        if repo == ECHO:  # about 0.4 GB each: quicker whole than in many small reads
            return pq.ParquetFile(io.BytesIO(http(url).read()))
        return pq.ParquetFile(io.BufferedReader(RangeFile(url), buf))

    def echo(k: int) -> list:
        f, rows, got, left_out = f"data/train-{k:05d}-of-00004.parquet", [], {}, 0
        pf, rnd = table(ECHO, f), random.Random(f"echo-{k}")
        for g in rnd.sample(range(pf.metadata.num_row_groups), pf.metadata.num_row_groups):
            t = pf.read_row_group(g).to_pylist()
            for r in rnd.sample(t, len(t)):
                kind, syn = r["label"], r["synthesis_details"] or {}
                if got.get(kind, 0) >= a.echo_per_kind:  # a shard holds one kind, nearly
                    continue
                if in_test(r["source_speaker_id"], syn.get("reference_speaker_id")):
                    left_out += 1
                    continue
                x = to16k(r["path"]["bytes"])
                if x is None or float(np.sqrt(np.mean((x / 32768.0) ** 2))) < 1e-3:
                    continue
                got[kind] = got.get(kind, 0) + 1
                src = "echoreplay" if kind.startswith("replay") else "echofake"
                save(work, rows, src, r["utt_id"], x, int("fake" in kind),
                     f"echo/{kind}/{syn.get('model') or 'real'}")  # fmt: skip
        print(f"echofake {k}: {got}, {left_out} left out (speaker is in the test)", flush=True)
        return rows

    def indic(k: int) -> list:
        f, rows, got = f"data/train-{k:05d}-of-00035.parquet", [], {}
        pf, small = table(INDICTTS, f), table(INDICTTS, f, 1 << 16)  # small: language column only
        rnd = random.Random(f"indictts-{k}")
        used = 0
        for g in rnd.sample(range(pf.metadata.num_row_groups), pf.metadata.num_row_groups):
            langs = set(small.read_row_group(g, columns=["language"]).column(0).to_pylist())
            if used >= a.indictts_groups or not langs - V7_HELD_OUT:
                continue
            used += 1
            for r in pf.read_row_group(g).to_pylist():
                if r["language"] in V7_HELD_OUT:
                    continue
                x = to16k(r["audio"]["bytes"])
                if x is None or float(np.sqrt(np.mean((x / 32768.0) ** 2))) < 1e-3:
                    continue
                y = int(r["is_tts"])
                key = (r["language"], y)
                got[key] = got.get(key, 0) + 1
                save(work, rows, "indictts", f"{r['id']}_{y}", x, y, f"itts/{r['language']}")
        print(f"indictts {k}: {got}", flush=True)
        return rows

    def write(name: str, rows: list, least: int) -> None:
        n = [sum(int(r[1]) == y for r in rows) for y in (0, 1)]
        if len({r[0] for r in rows}) != len(rows):
            sys.exit(f"{name}: two clips share a file name")
        if min(n) < least:
            sys.exit(f"{name}: only {n[0]} real and {n[1]} fake clips")
        lines = ["path\tlabel\tsource\tgroup"] + ["\t".join(map(str, r)) for r in rows]
        (work / name).write_text("\n".join(lines) + "\n")
        print(f"{name}: {n[0]} real, {n[1]} fake", flush=True)

    skip = set((V7_SKIP or a.skip_speakers.read_text()).split())
    if len(skip) != 1163:
        sys.exit(f"{len(skip)} test speakers to leave out instead of 1163")

    def in_test(*speakers) -> bool:
        return any(hashlib.sha256(s.encode()).hexdigest()[:10] in skip for s in speakers if s)

    work.mkdir(parents=True, exist_ok=True)
    ke, ki = (int(v) for v in a.v7_shards.split(","))
    with ThreadPoolExecutor(4) as ex:
        e = [r for part in ex.map(echo, range(ke)) for r in part]
        i = [r for part in ex.map(indic, range(ki)) for r in part]
    write("mix8.tsv", e, int(1.9 * a.echo_per_kind) if ke == 4 else 0)
    write("mix8i.tsv", i, 1500 if ki == 35 else 1)


# --- prep9: clean studio speech from many readers, its AI copies, and Gemini voices --------------
# v8 called clean single-reader recordings fake (LJ Speech 95.0 to 78.75 % called real; six in ten real
# IndicTTS clips, by v6 and v8 alike). All sources state a licence on their card and none holds LJ
# Speech, VCTK, LibriTTS, Hi-Fi TTS or IndicTTS. Left out: CSS10 copies whose English part is LJ
# Speech, and eduardem/romanian-tts-single-speaker, whose card does not say that a person read it.
STUDIO9 = [  # source, dataset, prefixes of its shards, clips per prefix, column of the speaker
    ("googletts", "ylacombe/google-tamil", ["female/train", "male/train"], 180, "speaker_id"),
    ("googletts", "ylacombe/google-chilean-spanish", ["female/train", "male/train"], 180,
     "speaker_id"),
    ("dialects", "ylacombe/english_dialects",
     [f"{d}/train" for d in ("irish_male", "midlands_female", "midlands_male", "northern_female",
                             "northern_male", "scottish_female", "scottish_male", "southern_female",
                             "southern_male", "welsh_female", "welsh_male")], 90, "speaker_id"),
    ("arctic", "MikhailT/cmu-arctic", ["data/"], 540, "speaker"),
    ("waxal", "google/WaxalNLP",
     [f"data/TTS/{d}/{d}-train" for d in ("ach", "bam", "bau", "ewe", "fat", "fuf", "ful", "hau",
                                          "ibo", "kik", "lug", "luo", "nyn", "swa", "twi",
                                          "wol", "yor")], 40, "speaker_id"),
    ("cmltts", "ylacombe/cml-tts",
     [f"{d}/train" for d in ("dutch", "french", "german", "italian", "polish", "portuguese",
                             "spanish")], 120, "speaker_id"),
    ("reader9", "KTH/hungarian-single-speaker-tts", ["data/train"], 150, ""),
    ("reader9", "Firoj112/maithili_syspin_female_tts_22050", ["data/train"], 150, ""),
    ("reader9", "Thorsten-Voice/TV-44kHz-Full", ["TV-2021.02-Neutral/train"], 150, ""),
]  # fmt: skip
# licences: googletts, dialects CC BY-SA 4.0; waxal CC BY-SA 4.0 or CC BY 4.0 by provider;
# arctic MIT (as its card says); cmltts, Maithili (SYSPIN) CC BY 4.0; Hungarian, Thorsten CC0
GEMINI25 = "laion/gemini-2.5-pro-tts-voice-profiles"  # CC BY 4.0; one tar per voice, 21 voices
GEMINI20 = "shb777/gemini-flash-2.0-speech"  # Apache-2.0; two voices


def prep9(work: Path, a) -> None:
    """mix9.tsv (training) and mix9v.tsv (readers never trained on, to watch during training)."""
    import pyarrow.parquet as pq

    scale = a.v9_scale

    def table(repo: str, f: str):
        url = f"{HF}/datasets/{repo}/resolve/main/{f}"
        return pq.ParquetFile(io.BufferedReader(RangeFile(url), 1 << 22))

    def real(job) -> list:
        src, repo, prefix, want, col = job
        rnd, rows, per = random.Random(f"{repo}/{prefix}"), [], {}
        want = max(2, round(want * scale))
        name = repo.split("/")[1]
        try:
            files = hf_files(repo, prefix, None)
            files = files if src == "arctic" else rnd.sample(files, min(3, len(files)))
            left = len(files)
            for f in files:
                pf = table(repo, f)
                n_rg = pf.metadata.num_row_groups
                pick = rnd.sample(range(n_rg), min(2, n_rg))
                goal = len(rows) + math.ceil((want - len(rows)) / left)
                left -= 1
                for j, g in enumerate(pick):
                    cols = ["audio"] + ([col] if col else [])
                    t = pf.read_row_group(g, columns=cols)
                    stop = goal if j == len(pick) - 1 else (len(rows) + goal + 1) // 2
                    for i in rnd.sample(range(t.num_rows), t.num_rows):
                        if len(rows) >= stop:
                            break
                        spk = str(t.column(col)[i].as_py()) if col else "one"
                        if col and per.get(spk, 0) >= max(3, want // 4):  # no reader takes it all
                            continue
                        x = studio16k(t.column("audio")[i].as_py()["bytes"], rnd)
                        if x is None:
                            continue
                        per[spk] = per.get(spk, 0) + 1
                        who = f"{name}/{prefix.split('/')[-2] if src == 'waxal' else ''}/{spk}"
                        save(work, rows, src, f"{name}_{Path(f).stem}_{g}_{i}", x, 0, who)
        except Exception as e:  # noqa: BLE001
            print(f"  {repo}/{prefix}: stopped at {len(rows)} ({e!r})"[:300], flush=True)
        print(f"{src} {repo}/{prefix}: {len(rows)} of {want}, {len(per)} readers", flush=True)
        return rows

    def gemini25(f: str) -> list:
        rnd, rows, voice = random.Random(f), [], Path(f).stem
        want, seen = max(2, round(90 * scale)), 0
        try:
            r = http(f"{HF}/datasets/{GEMINI25}/resolve/main/{f}")
            with tarfile.open(fileobj=io.BufferedReader(r, 1 << 20), mode="r|*") as tf:
                for m in tf:
                    if len(rows) >= want:
                        break
                    if not m.name.endswith(".wav"):
                        continue
                    seen += 1
                    if seen % 3 and scale >= 1:  # every third clip: a wider spread of styles
                        continue
                    x = studio16k(tf.extractfile(m).read(), rnd)
                    if x is not None:
                        save(work, rows, "gemini", f"{voice}/{m.name}", x, 1, f"gemini25/{voice}")
        except Exception as e:  # noqa: BLE001
            print(f"  {f}: stopped at {len(rows)} ({e!r})"[:300], flush=True)
        print(f"gemini 2.5 {voice}: {len(rows)} of {want}", flush=True)
        return rows

    def gemini20(f: str) -> list:
        rnd, rows, pf = random.Random(f), [], table(GEMINI20, f)
        g = rnd.randrange(pf.metadata.num_row_groups)
        t = pf.read_row_group(g, columns=["kore", "puck"])
        for i in rnd.sample(range(t.num_rows), min(max(1, round(30 * scale)), t.num_rows)):
            for v in ("kore", "puck"):
                d = t.column(v)[i].as_py()
                x = studio16k(d["bytes"], rnd) if d and d.get("bytes") else None
                if x is not None:
                    save(work, rows, "gemini", f"{Path(f).stem}_{g}_{i}_{v}", x, 1, f"gemini20/{v}")
        return rows

    work.mkdir(parents=True, exist_ok=True)
    random.seed(99)
    jobs = [(src, repo, p, n, col) for src, repo, ps, n, col in STUDIO9 for p in ps]
    voices = [f for f in hf_files_any(GEMINI25, "", None) if f.endswith(".tar")]
    flash = random.Random(9).sample(hf_files(GEMINI20, "data/en", None), 8)
    if scale < 1:  # smoke test
        voices, flash = voices[:2], flash[:1]
    with ThreadPoolExecutor(4) as ex:
        r = [x for part in ex.map(real, jobs) for x in part]
        f = [x for part in ex.map(gemini25, voices) for x in part]
        f += [x for part in ex.map(gemini20, flash) for x in part]
    want = sum(max(2, round(j[3] * scale)) for j in jobs)
    short = {s for s, *_ in STUDIO9} - {x[2] for x in r}
    if short or len(r) < 0.7 * want or len(f) < 60 * scale * len(voices):
        sys.exit(f"prep9: only {len(r)} of {want} real and {len(f)} fake clips; missing {short}")
    # one reader in eight, and one of the three single readers, are only for watching
    readers = sorted({x[3] for x in r if x[2] != "reader9"})
    kept_out = set(random.Random(909).sample(readers, max(1, len(readers) // 8)))
    kept_out |= {x[3] for x in r if "hungarian" in x[3]}
    voice_groups = sorted({x[3] for x in f})
    kept_out |= set(random.Random(909).sample(voice_groups, max(1, len(voice_groups) // 8)))
    if len({x[0] for x in r + f}) != len(r + f):
        sys.exit("prep9: two clips share a file name")
    for name, rows in (("mix9", [x for x in r + f if x[3] not in kept_out]),
                       ("mix9v", [x for x in r + f if x[3] in kept_out])):  # fmt: skip
        lines = ["path\tlabel\tsource\tgroup"] + ["\t".join(map(str, x)) for x in rows]
        (work / f"{name}.tsv").write_text("\n".join(lines) + "\n")
        n = [sum(int(x[1]) == y for x in rows) for y in (0, 1)]
        print(f"{name}: {n[0]} real, {n[1]} fake, {len({x[3] for x in rows})} voices", flush=True)


KAGGLE_STAGE = "kaggle"


def hf_token_from_kaggle() -> str:
    try:
        from kaggle_secrets import UserSecretsClient

        return UserSecretsClient().get_secret("HF_TOKEN")
    except Exception as e:  # noqa: BLE001
        sys.exit(f"Add the HF_TOKEN secret to this notebook (Add-ons > Secrets): {e}")


def copy_packages() -> None:
    pip = [sys.executable, "-m", "pip", "install", "-q", "--no-deps"]
    subprocess.run(pip + ["vocos==0.1.0", "snac==1.2.1", "einops"], check=True)


def unpack(work: Path, names) -> None:
    """Extract <name>.tar of the attached kernel outputs or datasets into ``work``."""
    work.mkdir(parents=True, exist_ok=True)
    for name in names:
        if (work / f"{name}.tsv").exists():
            continue
        tar = next(iter(sorted(Path("/kaggle/input").rglob(f"{name}.tar"))), None)
        if tar is None:  # Kaggle unpacks tars of datasets by itself
            tsv = next(iter(sorted(Path("/kaggle/input").rglob(f"{name}.tsv"))), None)
            if tsv is None:
                sys.exit(f"attach the kernel output or dataset that holds {name}.tar")
            print(f"copying {tsv.parent}", flush=True)
            subprocess.run(["cp", "-r", f"{tsv.parent}/.", str(work)], check=True)
            continue
        print(f"extracting {tar}", flush=True)
        with tarfile.open(tar) as tf:
            tf.extractall(work, filter="data")


# Short runs, one per GPU, each differing from "base" in one thing. Same steps and seed; the model of
# the last step is kept, so no run picks a lucky checkpoint. Data files a run does not use are left out through --mixes.
OLD_MIX = "mix.tsv,mix3.tsv,mix4.tsv"
ABLATE = {
    "base": ["--mixes", OLD_MIX],
    "indian": ["--mixes", OLD_MIX + ",mix7.tsv,mix7c.tsv"],
    "copies": ["--mixes", OLD_MIX + ",mix6.tsv"],
    "replay": ["--mixes", OLD_MIX, "--replay", "0.25"],
    # v7: each is v6's data ("indian") plus one new set; "indian" itself is the base
    "echo": ["--mixes", OLD_MIX + ",mix7.tsv,mix7c.tsv,mix8.tsv"],
    "indictts": ["--mixes", OLD_MIX + ",mix7.tsv,mix7c.tsv,mix8i.tsv"],
    # v8: "echo" with less of EchoFake, or with more clean studio speech among the real clips
    "echolow": ["--mixes", OLD_MIX + ",mix7.tsv,mix7c.tsv,mix8.tsv",
                "--weights", "echofake=0.33,echoreplay=0.33"],
    "echoclean": ["--mixes", OLD_MIX + ",mix7.tsv,mix7c.tsv,mix8.tsv",
                  "--weights", "ears=2,expresso=2,jenny=2"],
}
V7_KEPT = ("mix8.tsv",)  # the short runs kept EchoFake and dropped IndicTTS (mix8i.tsv)
ABLATE_RUNS = ("echolow", "echoclean")  # set per kernel
# kaggle-tune: v6 itself, trained a little further on the data of "echolow", at a lower rate so that
# it stays close to v6. The checkpoint is found by the name of its dataset and checked by its step.
TUNE_FROM, TUNE_STEP = "trustvoice-v6-model", 17000
TUNE = [*ABLATE["echolow"], "--max-steps", "4000", "--lr", "2e-6"]
TUNE_HOURS = 2.5  # at most; about 1.6 expected
# kaggle-tune9 (v9): the same with the studio readers of prep9; the checkpoint is chosen by the mean of
# the usual validation error and the error on the watched readers, and must be below that of v6
TUNE9 = ["--mixes", ABLATE["echolow"][1] + ",mix9.tsv,mix9c.tsv", "--weights",
         "echofake=0.33,echoreplay=0.33,arctic=2,dialects=2", "--watch", "mix9v.tsv,mix9vc.tsv",
         *TUNE[len(ABLATE["echolow"]):]]  # fmt: skip


def clean9(work: Path) -> None:
    """Drops the "real" clips of the Romanian set, whose card does not say that a person read them, and
    gives the AI copies their own source name, "vcopy9" (see the split in ``train``)."""
    for name, want in (("mix9", 5583), ("mix9c", 3548), ("mix9v", 793), ("mix9vc", 613)):
        head, *lines = (work / f"{name}.tsv").read_text().splitlines()
        rows = [r for r in (ln.split("\t") for ln in lines) if not (r[1] == "0" and "romanian" in r[3])]
        for r in rows:
            r[2] = "vcopy9" if r[2] == "vcopy" else r[2]
        if len(rows) != want:
            sys.exit(f"{name}: {len(rows)} clips instead of {want}")
        (work / f"{name}.tsv").write_text("\n".join([head, *("\t".join(r) for r in rows)]) + "\n")
        print(f"{name}: {len(rows)} clips", flush=True)


def find_init(root: Path) -> Path:
    import torch

    found = [p for p in sorted(root.rglob("best.pt")) if TUNE_FROM in str(p)]
    if len(found) != 1:
        sys.exit(f"attach the dataset {TUNE_FROM}: found {found}")
    c = torch.load(found[0], map_location="cpu", weights_only=True, mmap=True)
    if (c["step"], c["backbone"], c["layers"]) != (TUNE_STEP, BACKBONE5, LAYERS5):
        sys.exit(f"not the v6 checkpoint: {c['step']}, {c['backbone']}, {c['layers']}")
    return found[0]


def ablate(a) -> None:
    import torch

    n = torch.cuda.device_count()
    if n < len(ABLATE_RUNS):
        sys.exit(f"{len(ABLATE_RUNS)} runs need as many GPUs, found {n}")
    procs = []
    for g, name in enumerate(ABLATE_RUNS):
        env = os.environ | {"CUDA_VISIBLE_DEVICES": str(g)}
        cmd = [sys.executable, __file__, "train", "--work", str(a.work), "--native-short", "1",
               "--seed", "11", "--out", f"/kaggle/working/{name}", "--max-steps", "5000",
               "--val-every", "5000", "--hours", "3", *ABLATE[name]]  # fmt: skip
        procs.append(subprocess.Popen(cmd, env=env))
    if any([p.wait() for p in procs]):
        sys.exit("a run failed")


def need_gpu() -> None:
    import torch

    print(f"device: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU only'}",
          flush=True)  # fmt: skip
    if not torch.cuda.is_available():  # e.g. weekly GPU quota used up: don't burn 11 h on CPU
        sys.exit("No GPU attached: turn on a GPU accelerator (or wait for the GPU quota reset).")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument(
        "stage",
        nargs="?",
        default=KAGGLE_STAGE,
        choices=(
            "prep",
            "train",
            "kaggle",
            "kaggle-prep",
            "kaggle-train",
            "prep3",
            "kaggle-prep3",
            "prep4",
            "prep6",
            "prep7",
            "kaggle-prep7c",
            "kaggle-ablate",
            "kaggle-prep6",
            "probe",
            "kaggle-train5",
            "kaggle-train6",
            "kaggle-train7",
            "kaggle-tune",
            "kaggle-tune9",
            "prep8",
            "prep9",
            "kaggle-prep9",
            "kaggle-prep8",
        ),
    )
    ap.add_argument("--work", type=Path, default=Path("/tmp/mix"))
    ap.add_argument("--out", type=Path, default=Path("/kaggle/working/ssl_cm"))
    ap.add_argument("--fleurs-per-lang", type=int, default=400)
    ap.add_argument(
        "--extra-real-per-source",
        type=int,
        default=2500,
        help="v2 parquet real speech per source (0 = v1 recipe)",
    )
    ap.add_argument("--mlaad-per-model", type=int, default=60)
    ap.add_argument("--asv5-parts", default="flac_T_aa.tar,flac_T_ad.tar")
    ap.add_argument("--asv5-max", type=int, default=4000, help="per class, per part")
    ap.add_argument("--reverb", type=float, default=0.25, help="reverb probability (v1: 0)")
    ap.add_argument(
        "--phone-codecs",
        type=int,
        choices=(0, 1),
        default=1,
        help="AMR-NB, AMR-WB and G.729 augmentation (v1, v2: 0)",
    )
    ap.add_argument(
        "--balance", choices=("class", "sqrt"), default="sqrt", help="sampling weights (v1: class)"
    )
    ap.add_argument(
        "--weights", default="", help='sqrt balance: source=factor,... e.g. "echofake=0.33"'
    )
    ap.add_argument("--hf-token", default=None)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=5e-6)
    ap.add_argument("--max-steps", type=int, default=20000)
    ap.add_argument("--val-every", type=int, default=1000)
    ap.add_argument("--hours", type=float, default=7.0, help="training time budget")
    ap.add_argument("--random-init", action="store_true", help="smoke tests only")
    # prep3 (v3 additions)
    ap.add_argument("--mls-per-lang", type=int, default=400)
    ap.add_argument("--mls-tars", type=int, default=40, help="tars sampled per MLS language")
    ap.add_argument("--globe-clips", type=int, default=3000)
    ap.add_argument("--globe-shards", type=int, default=16)
    ap.add_argument("--piper-per-voice", type=int, default=80, help="doubled for Indian voices")
    ap.add_argument("--kokoro-per-voice", type=int, default=80)
    ap.add_argument("--prep-hours", type=float, default=10.5, help="prep3 time budget")
    # v4
    ap.add_argument(
        "--short",
        type=float,
        default=0.5,
        help="share of clips cut to 0.8-4 s and repeated (v1 to v3: 0)",
    )
    ap.add_argument(
        "--gate",
        type=float,
        default=0.1,
        help="share of clips given digitally silent pauses (v1 to v3: 0)",
    )
    ap.add_argument(
        "--clean-en",
        type=int,
        choices=(0, 1),
        default=1,
        help="kaggle-train: add clean studio English with prep4 (v1 to v3: 0)",
    )
    ap.add_argument("--ears-per-speaker", type=int, default=24)
    ap.add_argument("--ears-speakers", type=int, default=107)
    ap.add_argument("--expresso-clips", type=int, default=1200)
    ap.add_argument("--jenny-clips", type=int, default=600)
    ap.add_argument("--indic-per-lang", type=int, default=260, help="prep7, real clips")
    ap.add_argument("--tele-clips", type=int, default=2400, help="prep7, fake clips")
    ap.add_argument("--v9-scale", type=float, default=1.0, help="prep9; below 1: smoke test")
    ap.add_argument("--echo-per-kind", type=int, default=3000, help="prep8")
    ap.add_argument("--indictts-groups", type=int, default=3, help="prep8, row groups per shard")
    ap.add_argument("--skip-speakers", type=Path,
                    default=Path("experiments/hard_test/echofake_speakers.txt"), help="prep8")  # fmt: skip
    ap.add_argument("--v7-shards", default="4,35", help="prep8: shards of the two sets")
    ap.add_argument("--mixes", default="", help="train: only these mix files (default: all)")
    ap.add_argument(
        "--seed", type=int, default=0, help="train: seeds weights and sampling (0: none)"
    )
    ap.add_argument(
        "--replay",
        type=float,
        default=0.0,
        help="share of clips, real and fake, played through a simulated loudspeaker",
    )
    ap.add_argument("--copies-per-engine", type=int, default=2500, help="prep6")
    # v5
    ap.add_argument("--backbone", default=BACKBONE)
    ap.add_argument("--init", type=Path, default=None, help="train: start from this checkpoint")
    ap.add_argument("--init-max-eer", type=float, default=10.0,
                    help="stop if the starting model has a higher validation error")  # fmt: skip
    ap.add_argument("--watch", default="", help="train: mix files never trained on, scored apart")
    ap.add_argument("--layers", type=int, default=0, help="keep the first layers only (0 = all)")
    ap.add_argument(
        "--native-short",
        type=int,
        choices=(0, 1),
        default=0,
        help="hear short clips at their own length (v1 to v4: 0, repeated to 4 s)",
    )
    ap.add_argument(
        "--time-after",
        type=int,
        default=0,
        help="measure the speed after this many steps and fit the steps to --hours",
    )
    # In a notebook cell (Jupyter, Kaggle, Colab) sys.argv holds the kernel launcher's own
    # arguments ("-f kernel.json", "--HistoryManager...="), none of them ours: ignore them all.
    in_notebook = "kernel_launcher" in Path(sys.argv[0]).name or "ipykernel" in sys.modules
    a = ap.parse_args([] if in_notebook else sys.argv[1:])
    if a.stage == "kaggle-prep":
        a.hf_token = a.hf_token or hf_token_from_kaggle()
        prep(a.work, a)
        tar = Path("/kaggle/working/mix.tar")
        with tarfile.open(tar, "w") as tf:  # one uncompressed file: int16 audio barely compresses
            tf.add(a.work / "mix.tsv", "mix.tsv")
            tf.add(a.work / "clips", "clips")
        print(f"wrote {tar} ({tar.stat().st_size / 1e9:.1f} GB)", flush=True)
    elif a.stage == "kaggle-prep3":  # CPU kernel; needs no token (all sources are public)
        # kokoro/misaki 0.9.4 declare Python < 3.13 but run on 3.13; misaki[en] would also pull
        # spacy-curated-transformers, which breaks on new torch and isn't needed: list deps instead
        pip = [sys.executable, "-m", "pip", "install", "-q", "--ignore-requires-python",
               "--only-binary", "spacy,thinc,blis"]  # fmt: skip
        subprocess.run(pip + ["piper-tts==1.9.2", "pyarrow", "loguru", "addict", "regex",
                              "num2words", "spacy>=3.8", "phonemizer-fork", "espeakng-loader",
                              "en_core_web_sm @ https://github.com/explosion/spacy-models/releases/"
                              "download/en_core_web_sm-3.8.0/en_core_web_sm-3.8.0-py3-none-any.whl"],
                       check=True)  # fmt: skip
        subprocess.run(pip + ["--no-deps", "kokoro==0.9.4", "misaki==0.9.4"], check=True)
        prep3(a.work, a)
        tar = Path("/kaggle/working/mix3.tar")
        with tarfile.open(tar, "w") as tf:
            for f in ("mix3.tsv", "prep3_voices.json"):
                if (a.work / f).exists():
                    tf.add(a.work / f, f)
            for src in ("mls", "globe", "piper", "kokoro"):
                if (a.work / "clips" / src).exists():
                    tf.add(a.work / "clips" / src, f"clips/{src}")
        print(f"wrote {tar} ({tar.stat().st_size / 1e9:.1f} GB)", flush=True)
    elif a.stage == "prep3":
        prep3(a.work, a)
    elif a.stage == "prep7":
        prep7(a.work, a)
    elif a.stage == "prep8":
        prep8(a.work, a)
    elif a.stage == "kaggle-prep8":  # CPU kernel; needs no token
        prep8(a.work, a)
        with tarfile.open("/kaggle/working/mix8.tar", "w") as tf:
            for f in ("mix8.tsv", "mix8i.tsv", "clips"):
                tf.add(a.work / f, f)
    elif a.stage == "prep9":
        prep9(a.work, a)
    elif a.stage == "kaggle-prep9":  # CPU kernel; needs no token
        copy_packages()
        prep9(a.work, a)
        for part in ("mix9", "mix9v"):  # one AI copy of every real clip, watched readers apart
            prep6(a.work, a, (f"{part}.tsv",), f"{part}c.tsv", f"vcopy_{part}", twins=True)
        with tarfile.open("/kaggle/working/mix9.tar", "w") as tf:
            for f in ("mix9.tsv", "mix9c.tsv", "mix9v.tsv", "mix9vc.tsv", "clips"):
                tf.add(a.work / f, f)
    elif a.stage == "prep6":
        prep6(a.work, a)
    elif a.stage == "kaggle-prep7c":  # CPU kernel: AI copies of the Indian clips of prep7
        copy_packages()
        unpack(a.work, ("mix7",))
        prep6(a.work, a, ("mix7.tsv",), "mix7c.tsv", "vcopy7", twins=True)
        with tarfile.open("/kaggle/working/mix7.tar", "w") as tf:
            for f in ("mix7.tsv", "mix7c.tsv", "clips"):
                tf.add(a.work / f, f)
    elif a.stage == "kaggle-prep6":  # CPU kernel; needs no token
        copy_packages()
        unpack(a.work, ("mix", "mix3"))
        prep6(a.work, a)
        with tarfile.open("/kaggle/working/mix6.tar", "w") as tf:
            tf.add(a.work / "mix6.tsv", "mix6.tsv")
            tf.add(a.work / "clips/vcopy", "clips/vcopy")
    elif a.stage == "prep4":
        prep4(a.work, a)
    elif a.stage == "kaggle-ablate":
        need_gpu()
        if a.phone_codecs:
            debs = ["libopencore-amrnb0", "libvo-amrwbenc0", "libbcg729-0"]
            subprocess.run(["apt-get", "update", "-qq"], check=False)
            subprocess.run(["apt-get", "install", "-y", "-qq"] + debs, check=False)
            if len(native_codecs()) < len(NATIVE):
                sys.exit(f"phone codecs missing: only {native_codecs()} loaded")
        used = {f[:-4] for n in ABLATE_RUNS for f in ABLATE[n][1].split(",")} - {"mix4", "mix7c", "mix8i"}
        if any("mix8" in ABLATE[n][1] for n in ABLATE_RUNS):
            used.add("mix8")  # one tar holds mix8.tsv and mix8i.tsv
        unpack(a.work, sorted(used))
        prep4(a.work, a)
        ablate(a)
    elif a.stage == "probe":
        probe(a)
    elif a.stage in ("kaggle-train", "kaggle-train5", "kaggle-train6", "kaggle-train7",
                     "kaggle-tune", "kaggle-tune9"):  # fmt: skip
        need_gpu()
        t0 = time.time()
        v9 = a.stage == "kaggle-tune9"
        tune = v9 or a.stage == "kaggle-tune"
        init = find_init(Path("/kaggle/input")) if tune else None  # stop now if it is missing
        v7 = tune or a.stage == "kaggle-train7"  # the v6 recipe plus the data the v7 short runs kept
        v6 = v7 or a.stage == "kaggle-train6"  # v5 plus the changes its short runs kept
        v5 = v6 or a.stage == "kaggle-train5"
        if v5:
            import torch

            gpus = torch.cuda.device_count()
            v5_args = ["--backbone", BACKBONE5, "--layers", str(LAYERS5), "--native-short", "1",
                       "--time-after", "100"]  # fmt: skip
            subprocess.run([sys.executable, __file__, "probe", *v5_args], check=True)
        if a.phone_codecs:
            debs = ["libopencore-amrnb0", "libvo-amrwbenc0", "libbcg729-0"]
            subprocess.run(["apt-get", "update", "-qq"], check=False)
            subprocess.run(["apt-get", "install", "-y", "-qq"] + debs, check=False)
            if len(native_codecs()) < len(NATIVE):  # fail now, not after 7 GPU hours without them
                sys.exit(f"phone codecs missing: only {native_codecs()} loaded")
        for name in ("mix", "mix3"):
            if (a.work / f"{name}.tsv").exists():
                continue
            tars = sorted(Path("/kaggle/input").rglob(f"{name}.tar"))
            if not tars:
                sys.exit(f"Attach the output of the prep kernel that holds {name}.tar as an input.")
            print(f"extracting {tars[0]}", flush=True)
            a.work.mkdir(parents=True, exist_ok=True)
            with tarfile.open(tars[0]) as tf:
                tf.extractall(a.work, filter="data")
        if v6:
            unpack(a.work, ("mix7", "mix8") if v7 else ("mix7",))
            kept = V7_KEPT if v7 else ()
            if v9:
                unpack(a.work, ("mix9",))
                clean9(a.work)
            v5_args += ["--mixes", ",".join([OLD_MIX, "mix7.tsv", "mix7c.tsv", *kept])]
            missing = [
                m for m in v5_args[-1].split(",") if m != "mix4.tsv" and not (a.work / m).exists()
            ]
            if missing:  # now, not after preparing the rest
                sys.exit(f"not in the attached data: {missing}")
        if a.clean_en and not (a.work / "mix4.tsv").exists():
            prep4(a.work, a)
        a.hours = 11.0 - (time.time() - t0) / 3600  # --max-steps normally ends it first (~7 h)
        if tune:
            v5_args += ["--init", str(init), *(TUNE9 if v9 else TUNE)]  # argparse keeps the last --mixes
            a.hours = min(a.hours, TUNE_HOURS + 0.3)
        if v5:
            a.hours -= 0.3  # loading the model and the last validation
            print(f"training on {gpus} GPUs for up to {a.hours:.2f} h", flush=True)
            subprocess.run([sys.executable, "-m", "torch.distributed.run", "--standalone",
                            f"--nproc_per_node={gpus}", __file__, "train", *v5_args,
                            "--work", str(a.work), "--out", str(a.out),
                            "--hours", f"{a.hours:.3f}"], check=True)  # fmt: skip
            return
        print(f"training for up to {a.hours:.2f} h", flush=True)
        train(a.work, a.out, a)
    elif a.stage == "kaggle":
        t0 = time.time()
        need_gpu()
        a.hf_token = a.hf_token or hf_token_from_kaggle()
        if not (a.work / "mix.tsv").exists():
            prep(a.work, a)
        a.hours = min(a.hours, 11.2 - (time.time() - t0) / 3600)
        print(f"training for up to {a.hours:.2f} h", flush=True)
        train(a.work, a.out, a)
    elif a.stage == "prep":
        prep(a.work, a)
    else:
        train(a.work, a.out, a)


if __name__ == "__main__":
    main()
