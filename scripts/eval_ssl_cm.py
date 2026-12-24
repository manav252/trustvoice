#!/usr/bin/env python
"""Score a checkpoint of ``research/training/ssl_cm.py`` on held-out sets (CPU or GPU).

Sets (``--set``):
- ``itw``: In-the-Wild seeded 10 % subset (3,178 labelled clips; never used in training): EER,
  accuracy at logit 0, false-alarm and miss rates, 95 % bootstrap over speakers.
- ``indian``: real FLEURS *test* speech (50 clips per language, streamed) against the MLAAD
  clips of the 11 Indian languages from ``experiments/hindi/mlaad_indian_pilot/clips.tsv``.
  Both sides are held out: training used FLEURS *train* only and no MLAAD folder of these
  languages. Same metrics, bootstrap over languages.
- ``clean_en``: real only, clean studio-like English (Hi-Fi TTS dev and test, CC BY 4.0), used by
  the January threshold rule in docs/podonos_submission_plan.md. Up to 40 seeded clips of each
  of 9 readers; reader 92 is left out (a Piper voice made from them is a training fake). None of
  the readers is in the LibriTTS parts Podonos or our proxy use.
- ``svarah``: real only, about 300 clips of Indian-accented English (AI4Bharat Svarah, CC BY 4.0,
  gated), read and conversational; measurement only, never for training or a threshold.
- ``hard1``: the harder labelled test of ``scripts/build_hard_test.py`` (measurement only).
- ``podonos:<track>``: predictions in the Podonos submission format (labels are hidden), for
  ``dataset``, ``dataset_8k_nb`` or ``dataset_16k_wb``; each clip is downloaded, scored and
  deleted. latency_ms is model time on this machine.

A clip of 4 s or less is scored once (tiled to 4 s; v5: at its own length if 0.5 s or
more); longer clips in 4 s windows every 2 s, logits averaged. Logit > 0 = fake.
Output: ``experiments/ssl_cm/<run>/<set>/``.

    TRUSTVOICE_DATA_ROOT=/data python scripts/eval_ssl_cm.py --ckpt best.pt --run v1 --set itw
"""

from __future__ import annotations

import argparse
import io
import json
import os
import random
import subprocess
import sys
import tarfile
import time
import urllib.request
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "research/training"))

import ssl_cm as S  # noqa: E402

from research.evaluation.bootstrap import cluster_bootstrap  # noqa: E402

INDIAN_FLEURS = {"hi": "hi_in", "bn": "bn_in", "ta": "ta_in", "mr": "mr_in", "gu": "gu_in",
                 "kn": "kn_in", "ml": "ml_in", "pa": "pa_in", "or": "or_in", "ur": "ur_pk",
                 "ne": "ne_np"}  # fmt: skip
PODONOS_RAW = "https://raw.githubusercontent.com/podonos/audio-dfd-benchmark/main/"


def decode(path_or_bytes) -> np.ndarray:
    """Decode to 16 kHz mono float32. Bytes go through a temporary file, not a pipe: an MP4/M4A
    whose index ("moov") sits at the end cannot be read from a pipe and came out empty."""
    import tempfile

    if isinstance(path_or_bytes, bytes):
        with tempfile.NamedTemporaryFile(suffix=".bin") as tf:
            tf.write(path_or_bytes)
            tf.flush()
            return decode(Path(tf.name))
    args = ["-ac", "1", "-ar", str(S.SR), "-f", "f32le", "pipe:1"]
    p = subprocess.run(
        ["ffmpeg", "-v", "error", "-nostdin", "-i", str(path_or_bytes)] + args, capture_output=True
    )
    if p.returncode:
        raise RuntimeError(p.stderr.decode(errors="replace")[-200:])
    x = np.frombuffer(p.stdout, dtype="<f4").copy()
    if len(x) == 0:  # never score silence in place of a clip
        raise RuntimeError(f"decoded no audio from {path_or_bytes}")
    return x


def windows(x: np.ndarray, native: bool = False) -> np.ndarray:
    if len(x) == 0:
        x = np.zeros(S.CROP, np.float32)
    if native and S.SHORT_MIN5 <= len(x) < S.CROP:  # v5: at its own length
        return x[None]
    if len(x) <= S.CROP:
        return S.crop(x, None)[None]
    starts = sorted(
        {min(k * S.SR * 2, len(x) - S.CROP) for k in range((len(x) - S.CROP) // (2 * S.SR) + 2)}
    )
    return np.stack([x[s : s + S.CROP] for s in starts])


class Scorer:
    def __init__(self, ckpt: Path, threads: int):
        import torch

        torch.set_num_threads(threads)
        self.torch = torch
        self.dev = "cuda" if torch.cuda.is_available() else "cpu"
        self.model, self.native = S.load_ckpt(ckpt)
        self.model.to(self.dev).eval()

    def __call__(self, x: np.ndarray) -> tuple[float, float]:
        w = self.torch.from_numpy(windows(x, self.native)).to(self.dev)
        t = time.perf_counter()
        with self.torch.no_grad():
            z = self.model(w).float().mean().item()
        return z, (time.perf_counter() - t) * 1000


def metrics(z: np.ndarray, fake: np.ndarray, groups: np.ndarray) -> dict:
    called = z > 0

    def stat(i):
        return {
            "eer_pct": S.eer(z[i], fake[i].astype(int)),
            "accuracy_pct": 100 * float((called[i] == fake[i]).mean()),
            "false_alarm_pct": 100 * float(called[i][~fake[i]].mean()),
            "miss_pct": 100 * float((~called[i])[fake[i]].mean()),
        }

    return {"n_fake": int(fake.sum()), "n_real": int((~fake).sum()),
            "metrics": cluster_bootstrap(groups, stat, n_boot=1000)}  # fmt: skip


def fleurs_test(lang: str, n: int, cache: Path) -> list[Path]:
    d = cache / lang
    have = sorted(d.glob("*.npy"))
    if len(have) >= n:
        return have[:n]
    d.mkdir(parents=True, exist_ok=True)
    url = f"{S.HF}/datasets/google/fleurs/resolve/main/data/{lang}/audio/test.tar.gz"
    k = 0
    with tarfile.open(fileobj=io.BufferedReader(S.Resuming(url), 1 << 20), mode="r|gz") as tf:
        for m in tf:
            if k >= n:
                break
            if m.isfile() and m.name.endswith(".wav"):
                x = decode(tf.extractfile(m).read())
                np.save(
                    d / (Path(m.name).stem + ".npy"), (np.clip(x, -1, 1) * 32767).astype(np.int16)
                )
                k += 1
    return sorted(d.glob("*.npy"))[:n]


def clean_en(per_speaker: int, cache: Path) -> list[tuple[Path, str]]:
    """(clip, reader) pairs of the clean_en set, downloaded once."""
    import pyarrow.parquet as pq

    if not (cache / "done").exists():
        repo, by = "MikhailT/hifi-tts", {}
        for f in S.hf_files_any(repo, "data", None):
            if "/dev." not in f and "/test." not in f:
                continue
            t = pq.read_table(io.BytesIO(S.http(f"{S.HF}/datasets/{repo}/resolve/main/{f}").read()),
                              columns=["speaker", "file", "audio"])  # fmt: skip
            for row in t.to_pylist():
                if str(row["speaker"]) != "92":
                    by.setdefault(str(row["speaker"]), []).append(row)
        for spk, rows in by.items():
            rows.sort(key=lambda r: r["file"])
            pick = random.Random(f"clean_en-{spk}").sample(rows, min(per_speaker, len(rows)))
            (cache / spk).mkdir(parents=True, exist_ok=True)
            for r in pick:
                x = decode(r["audio"]["bytes"])
                np.save(cache / spk / (Path(r["file"]).stem + ".npy"),
                        (np.clip(x, -1, 1) * 32767).astype(np.int16))  # fmt: skip
        (cache / "done").touch()
    return [(p, p.parent.name) for p in sorted(cache.glob("*/*.npy"))]


def svarah(n: int, cache: Path) -> list[tuple[Path, str]]:
    """(clip, native language) pairs: ``n`` seeded real clips of Svarah, downloaded once."""
    import pyarrow.parquet as pq

    if not (cache / "done").exists():
        rnd = random.Random("svarah-1234")
        for k in range(3):
            url = (
                f"{S.HF}/datasets/ai4bharat/Svarah/resolve/main/data/test-0000{k}-of-00003.parquet"
            )
            pf = pq.ParquetFile(io.BufferedReader(S.RangeFile(url), 1 << 22))
            groups = list(range(pf.metadata.num_row_groups))
            groups = rnd.sample(groups, min(8, len(groups)))
            for g in groups:
                t = pf.read_row_group(g, columns=["primary_language", "audio_filepath"])
                for i in rnd.sample(range(t.num_rows), min(n // 24 + 1, t.num_rows)):
                    lang = str(t.column("primary_language")[i].as_py())
                    x = decode(t.column("audio_filepath")[i].as_py()["bytes"])
                    (cache / lang).mkdir(parents=True, exist_ok=True)
                    np.save(cache / lang / f"{k}_{g}_{i}.npy",
                            (np.clip(x, -1, 1) * 32767).astype(np.int16))  # fmt: skip
        (cache / "done").touch()
    return [(p, p.parent.name) for p in sorted(cache.glob("*/*.npy"))]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--run", required=True, help="name for experiments/ssl_cm/<run>/")
    ap.add_argument("--set", required=True)
    ap.add_argument("--listing", type=Path, help="Podonos repo file list (git ls-tree)")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--threads", type=int, default=4)
    a = ap.parse_args()
    data = Path(os.environ.get("TRUSTVOICE_DATA_ROOT", "/data"))
    out = ROOT / "experiments/ssl_cm" / a.run / a.set.replace(":", "_")
    out.mkdir(parents=True, exist_ok=True)
    sc = Scorer(a.ckpt, a.threads)
    t0 = time.time()

    if a.set.startswith("podonos:"):
        track = a.set.split(":", 1)[1]
        names = [
            n.split("/", 1)[1] for n in a.listing.read_text().split() if n.startswith(track + "/")
        ]
        names.sort(key=lambda n: int(n.split(".")[0]))
        names = names[: a.limit] if a.limit else names
        path = out / "predictions.csv"
        done = (
            {ln.split(",")[0] for ln in path.read_text().splitlines()[1:]}
            if path.exists()
            else set()
        )
        if not path.exists():
            path.write_text("filename,label,latency_ms,audio_duration_sec\n")
        zf = (out / "logits.tsv").open("a")
        with path.open("a") as fh:
            for k, n in enumerate(x for x in names if x not in done):
                b = urllib.request.urlopen(PODONOS_RAW + f"{track}/{n}", timeout=120).read()
                x = decode(b)
                z, ms = sc(x)
                fh.write(f"{n},{'fake' if z > 0 else 'real'},{ms:.1f},{len(x) / S.SR:.3f}\n")
                zf.write(f"{n}\t{z:.4f}\n")
                fh.flush()
                zf.flush()
                if (k + 1) % 200 == 0:
                    print(f"{k + 1} clips ({time.time() - t0:.0f} s)", flush=True)
        rows = path.read_text().splitlines()[1:]
        print(
            f"{len(rows)} clips; called fake "
            f"{sum(',fake,' in r for r in rows) / len(rows) * 100:.1f} %"
        )
        return

    items = []  # (load function arg, fake, group)
    if a.set == "itw":
        d = data / "InTheWild"
        meta = {
            ln.split(",")[0]: ln.rsplit(",", 2)
            for ln in (d / "meta.csv").read_text().splitlines()[1:]
        }
        for n in (d / "subset_seed1234.txt").read_text().split():
            items.append((d / "wavs" / n, meta[n][2] == "spoof", meta[n][1]))
    elif a.set == "indian":
        tsv = ROOT / "experiments/hindi/mlaad_indian_pilot/clips.tsv"
        rows = [ln.split("\t") for ln in tsv.read_text().splitlines()]
        h = {k: i for i, k in enumerate(rows[0])}
        for r in rows[1:]:
            items.append((data / "MLAAD/fake" / r[h["id"]], True, r[h["lang"]]))
        for code, fl in INDIAN_FLEURS.items():
            for p in fleurs_test(fl, 50, data / "FLEURS_test"):
                items.append((p, False, code))
    elif a.set == "clean_en":
        items = [(p, False, spk) for p, spk in clean_en(40, data / "HiFiTTS_clean_en")]
    elif a.set == "svarah":
        items = [(p, False, lang) for p, lang in svarah(300, data / "Svarah_test")]
    elif a.set == "hard1":
        tsv = ROOT / "experiments/hard_test/hard1.tsv"
        for r in (ln.split("\t") for ln in tsv.read_text().splitlines()[1:]):
            items.append((data / "hard1" / r[0], r[3] == "1", f"{r[1]}:{r[4]}"))
    else:
        raise SystemExit(f"unknown set {a.set}")
    if a.limit:
        items = random.Random(1234).sample(items, min(a.limit, len(items)))

    # A stopped run goes on where it was: clips are scored in a fixed order, so the complete lines
    # already in the file must be the first clips of this set.
    path, head = out / "scores.tsv", "id\tfake\tgroup\tlogit\n"
    old = path.read_text() if path.exists() else ""
    lines = old[: old.rfind("\n") + 1].splitlines()[1:]  # a cut-off last line is scored again
    zs = []
    for ln, (p, fake, g) in zip(lines, items, strict=False):
        if ln.split("\t")[:3] != [Path(p).name, str(int(fake)), g]:
            raise SystemExit(f"{path} is from another list of clips; move it away first")
        zs.append(float(ln.split("\t")[3]))
    if len(lines) > len(items):
        raise SystemExit(f"{path} has more clips than this set; move it away first")
    if zs:
        print(f"resuming after {len(zs)} of {len(items)} clips", flush=True)
    path.write_text(head + "".join(ln + "\n" for ln in lines))
    with path.open("a") as fh:
        for k, (p, fake, g) in enumerate(items):
            if k < len(lines):
                continue
            x = np.load(p) if str(p).endswith(".npy") else decode(p)
            if x.dtype == np.int16:
                x = x.astype(np.float32) / 32768
            z, _ = sc(x)
            zs.append(z)
            fh.write(f"{Path(p).name}\t{int(fake)}\t{g}\t{z:.4f}\n")
            if (k + 1) % 200 == 0:
                fh.flush()
                print(f"{k + 1}/{len(items)} ({time.time() - t0:.0f} s)", flush=True)
    z = np.array(zs)
    fake = np.array([f for _, f, _ in items])
    grp = np.array([g for _, _, g in items])
    if not fake.any():  # real only: no EER; the threshold rule reads scores.tsv
        res = {"ckpt": a.ckpt.name, "set": a.set, "n_real": len(z),
               "median_logit": round(float(np.median(z)), 2)}  # fmt: skip
        (out / "results.json").write_text(json.dumps(res, indent=2) + "\n")
        print(json.dumps(res))
        return
    res = {"ckpt": str(a.ckpt.name), "set": a.set, **metrics(z, fake, grp)}
    if a.set == "indian":
        res["by_language"] = {}
        for g in sorted(set(grp)):
            m = metrics(z[grp == g], fake[grp == g], np.arange((grp == g).sum()))
            res["by_language"][g] = m["metrics"]["accuracy_pct"]["value"]
    (out / "results.json").write_text(json.dumps(res, indent=2) + "\n")
    print(json.dumps(res["metrics"], indent=1))


if __name__ == "__main__":
    main()
