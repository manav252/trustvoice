#!/usr/bin/env python
"""Does noise reduction help? Speech quality and speaker verification, per noise type.

``mix``: ASVspoof 5 dev speakers (labelled, bona fide only, 16 kHz). Three clean enrolment clips
per speaker; test clips are mixed with noise at a known SNR, then left as is or enhanced.
  quality       SI-SDR, PESQ, STOI and ESTOI against the clean clip
  verification  every test clip against every speaker model with the existing ECAPA encoder: EER,
                and errors at the threshold the application uses. ``enhanced_enrolment``: the
                enrolment clips went through the same method.
``vbdemand``: up to 60 noisy/clean pairs of the VoiceBank + DEMAND test set (quality only; two
speakers). Its speech is VCTK: measurement only, never used to choose any setting.

Noise: white (stationary, synthetic); ESC-10 recordings, CC BY (``--fetch-noise``, 14 MB):
events (dog, crying baby, clock) and environment (rain, sea, helicopter, chainsaw, fire); babble
(four other dev speakers). Settings are the defaults of enhancement.yaml plus a 12 dB limit;
they were fixed before this was run.

    python scripts/enhancement_eval.py mix --out experiments/enhancement/asvspoof5_dev_mix
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import random
import sys
import time
import urllib.request
from multiprocessing import get_context
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from research.enhancement import metrics  # noqa: E402
from research.enhancement.config import load_config  # noqa: E402
from research.enhancement.denoise import make_denoiser  # noqa: E402
from research.evaluation.bootstrap import cluster_bootstrap  # noqa: E402
from research.evaluation.metrics import compute_eer  # noqa: E402
from research.models.speaker import ecapa  # noqa: E402
from research.paths import data_root  # noqa: E402
from research.preprocessing.audio_io import load_audio  # noqa: E402

SR = 16000
ESC = "https://raw.githubusercontent.com/karolpiczak/ESC-50/master/"
NOISES = {
    "events": ("dog", "crying_baby", "clock_tick"),
    "environment": ("rain", "sea_waves", "helicopter", "chainsaw", "crackling_fire"),
}
CONDITIONS = {
    "clean": None,
    "white_5dB": ("white", 5),
    "events_5dB": ("events", 5),
    "environment_5dB": ("environment", 5),
    "environment_0dB": ("environment", 0),
    "babble_5dB": ("babble", 5),
}
METHODS = {
    "none": None,
    "spectral_gate": ("spectral_gate", {}),
    "deepfilternet": ("deepfilternet", {}),
    "deepfilternet_12dB": ("deepfilternet", {"deepfilternet": {"atten_lim_db": 12}}),
}
LIVE = {
    "none": None,
    "bandpass": ("bandpass", {}),
    "gtcrn": ("gtcrn", {}),
    "gtcrn_12dB": ("gtcrn", {"gtcrn": {"atten_lim_db": 12}}),
}
QUALITY = ("si_sdr_db", "pesq", "stoi", "estoi")
_W: dict = {}


def use(methods: dict) -> None:
    """Set the methods to compare, in this process."""
    METHODS.clear()
    METHODS.update(methods)


def noise_dir() -> Path:
    return data_root() / "ESC10_subset"


def fetch_noise(per_class: int = 4) -> None:
    out = noise_dir()
    out.mkdir(parents=True, exist_ok=True)
    rows = list(
        csv.DictReader(
            io.StringIO(urllib.request.urlopen(ESC + "meta/esc50.csv", timeout=60).read().decode())
        )
    )
    for c in (c for cs in NOISES.values() for c in cs):
        for r in [r for r in rows if r["category"] == c and r["esc10"] == "True"][:per_class]:
            f = out / f"{c}__{r['filename']}"
            if not f.exists():
                url = ESC + "audio/" + r["filename"]
                f.write_bytes(urllib.request.urlopen(url, timeout=60).read())


def select(n_spk: int, n_test: int, seed: int) -> tuple[dict, dict]:
    p = data_root() / "ASVspoof5/protocols"
    enrol = {
        ln.split()[0]: ln.split()[1].split(",")
        for ln in (p / "ASVspoof5.dev.track_2.enroll.tsv").read_text().splitlines()
    }
    tests: dict[str, list[str]] = {}
    for ln in (p / "ASVspoof5.dev.track_2.trial.tsv").read_text().splitlines():
        spk, utt, _, _, key = ln.split()
        if key == "target":
            tests.setdefault(spk, []).append(utt)
    rng = random.Random(seed)
    spks = sorted(rng.sample(sorted(s for s in enrol if len(tests.get(s, [])) >= n_test), n_spk))
    return {s: enrol[s] for s in spks}, {s: rng.sample(sorted(tests[s]), n_test) for s in spks}


def speech(utt: str) -> np.ndarray:
    return load_audio(
        data_root() / f"ASVspoof5/flac_D/{utt}.flac", target_sr=SR, mono=True
    ).waveform[0]


def mix(x: np.ndarray, spec, utt: str, others: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """(noisy, clean) with one shared gain, so the clean clip stays an exact reference."""
    if spec is None:
        noisy = x
    else:
        kind, db = spec
        rng = random.Random(f"{utt}-{kind}")  # the same noise at every SNR
        if kind == "white":
            n = np.random.default_rng(rng.randrange(2**32)).standard_normal(len(x))
        elif kind == "babble":
            n = np.zeros(len(x))
            for u in rng.sample(others, 4):
                v = speech(u)
                n += np.resize(v / max(float(np.sqrt(np.mean(v**2))), 1e-6), len(x))
        else:
            files = sorted(f for c in NOISES[kind] for f in noise_dir().glob(f"{c}__*"))
            v = load_audio(rng.choice(files), target_sr=SR, mono=True).waveform[0]
            n = np.resize(np.roll(v, -rng.randrange(len(v))), len(x))
        power = float(np.mean(n**2))
        if power == 0:
            raise ValueError(f"silent noise for {utt}")
        g = np.sqrt(float(np.mean(x.astype(np.float64) ** 2)) / power / 10 ** (db / 10))
        noisy = x + g * n
    peak = max(float(np.abs(noisy).max()), float(np.abs(x).max()))
    s = min(1.0, 0.99 / peak)
    return (noisy * s).astype(np.float32), (x * s).astype(np.float32)


def _init(methods: dict) -> None:
    import torch

    use(methods)

    torch.set_num_threads(1)
    _W["enc"] = ecapa.ECAPASpeakerEncoder()
    _W["den"] = {
        m: None if s is None else make_denoiser(s[0], load_config(None, {**s[1], "device": "cpu"}))
        for m, s in METHODS.items()
    }


def _enhance(method: str, x: np.ndarray, sr: int = SR) -> tuple[np.ndarray, float]:
    d = _W["den"][method]
    if d is None:
        return x, 0.0
    r = d(x, sr)
    return r.waveform, r.elapsed_s


def _enrol(utt: str):
    x = speech(utt)
    return utt, np.stack([_W["enc"].embed(_enhance(m, x)[0], SR) for m in METHODS])


def _test(job):
    utt, others = job
    x, rows, emb = speech(utt), [], []
    for cond, spec in CONDITIONS.items():
        noisy, clean = mix(x, spec, utt, others)
        for m in METHODS:
            y, dt = _enhance(m, noisy)
            q = metrics.against_reference(clean, y, SR)
            rows.append(
                {
                    "utt": utt,
                    "condition": cond,
                    "method": m,
                    **{k: q[k] for k in QUALITY},
                    "rtf": dt / (len(x) / SR),
                }
            )
            emb.append(_W["enc"].embed(y, SR))
    return utt, rows, np.stack(emb).reshape(len(CONDITIONS), len(METHODS), -1)


def summary(rows: list[dict], conds) -> dict:
    out: dict = {}
    for c in conds:
        for m in METHODS:
            r = [x for x in rows if x["condition"] == c and x["method"] == m]
            out.setdefault(c, {})[m] = {
                k: round(float(np.mean([x[k] for x in r if x[k] is not None])), 3) for k in QUALITY
            } | {
                "n": len(r),
                "n_pesq": sum(x["pesq"] is not None for x in r),
                "rtf_mean": round(float(np.mean([x["rtf"] for x in r])), 4),
            }
    return out


def verification(enr: dict, tests: dict, e_enr: dict, e_test: dict) -> dict:
    thr = json.loads(
        (
            ROOT
            / "experiments/baseline/ecapa_pretrained/asvspoof5_dev_sasv_subset"
            / "results.json"
        ).read_text()
    )["sv_eer_threshold"]
    spks = list(enr)
    utts = [(s, u) for s in spks for u in tests[s]]
    who = np.array([s for s, _ in utts])
    is_t = who[:, None] == np.array(spks)[None]
    out: dict = {
        "application_threshold": thr,
        "n_target": int(is_t.sum()),
        "n_nontarget": int((~is_t).sum()),
        "conditions": {},
    }
    for ci, c in enumerate(CONDITIONS):
        score = {}
        for mi, m in enumerate(METHODS):
            t = np.stack([e_test[u][ci, mi] for _, u in utts])
            for tag, k in ((m, 0), (m + "+enhanced_enrolment", mi)):
                if tag != "none+enhanced_enrolment":
                    models = np.stack(
                        [ecapa.speaker_model(np.stack([e_enr[u][k] for u in enr[s]])) for s in spks]
                    )
                    score[tag] = ecapa.cosine(t[:, None], models[None])

        def stat(i, score=score):
            r = {}
            for tag, z in score.items():
                r[tag] = 100 * compute_eer(z[i][is_t[i]], z[i][~is_t[i]])[0]
            return r | {f"{t} minus none": r[t] - r["none"] for t in r if t != "none"}

        boot = cluster_bootstrap(who, stat, n_boot=300)
        out["conditions"][c] = {
            tag: {
                "eer_pct": boot[tag]["value"],
                "eer_ci95": boot[tag]["ci95"],
                "eer_minus_none": boot.get(f"{tag} minus none"),
                "target_rejected_pct": round(100 * float((z[is_t] < thr).mean()), 2),
                "nontarget_accepted_pct": round(100 * float((z[~is_t] >= thr).mean()), 2),
                "mean_target_cosine": round(float(z[is_t].mean()), 4),
            }
            for tag, z in score.items()
        }
        none = list(METHODS).index("none")
        for mi, m in enumerate(METHODS):
            a = np.stack([e_test[u][ci, mi] for _, u in utts])
            clean, noisy = (np.stack([e_test[u][k, none] for _, u in utts]) for k in (0, ci))
            out["conditions"][c][m]["mean_cosine_to_clean_clip"] = round(
                float(ecapa.cosine(a, clean).mean()), 4
            )
            out["conditions"][c][m]["mean_cosine_to_unprocessed"] = round(
                float(ecapa.cosine(a, noisy).mean()), 4
            )
    return out


def _pair(job):
    name, clean, noisy, sr = job
    rows = []
    for m in METHODS:
        y, dt = _enhance(m, noisy, sr)
        q = metrics.against_reference(clean, y, sr)
        rows.append(
            {
                "utt": name,
                "condition": "vbdemand",
                "method": m,
                **{k: q[k] for k in QUALITY},
                "rtf": dt / (len(noisy) / sr),
            }
        )
    return rows


def vbdemand_pairs(n: int) -> list:
    """Half from the first and half from the last row group (one speaker each), range-read."""
    import pyarrow.parquet as pq
    import soundfile as sf

    sys.path.insert(0, str(ROOT / "research/training"))
    import ssl_cm as S

    repo = f"{S.HF}/datasets/JacobLinCool/VoiceBank-DEMAND-16k/resolve/main"
    url = f"{repo}/data/test-00000-of-00001.parquet"
    f = pq.ParquetFile(io.BufferedReader(S.RangeFile(url), 1 << 22))
    out = []
    for g in (0, f.metadata.num_row_groups - 1):
        rows = f.read_row_group(g).to_pylist()
        for r in random.Random(1234).sample(rows, min(n // 2, len(rows))):
            (c, sr), (y, sr2) = (
                sf.read(io.BytesIO(r[k]["bytes"]), dtype="float32") for k in ("clean", "noisy")
            )
            assert sr == sr2
            out.append((r["id"], c, y, sr))
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("part", choices=("mix", "vbdemand"))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--speakers", type=int, default=40)
    ap.add_argument("--tests", type=int, default=3)
    ap.add_argument("--pairs", type=int, default=60)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--fetch-noise", action="store_true")
    ap.add_argument("--live", action="store_true", help="compare the real-time methods instead")
    a = ap.parse_args()
    use(LIVE if a.live else dict(METHODS))
    if a.fetch_noise:
        fetch_noise()
    a.out.mkdir(parents=True, exist_ok=True)
    t0, ctx = time.time(), get_context("spawn")
    res: dict = {
        "part": a.part,
        "methods": {m: s for m, s in METHODS.items()},
        "default_settings": load_config(),
        "seed": a.seed,
    }
    if a.part == "vbdemand":
        with ctx.Pool(a.workers, _init, (dict(METHODS),)) as pool:
            rows = [r for rs in pool.imap(_pair, vbdemand_pairs(a.pairs)) for r in rs]
        res["quality"] = summary(rows, ["vbdemand"])
    else:
        enr, tests = select(a.speakers, a.tests, a.seed)
        jobs = [(u, [e for s2 in enr if s2 != s for e in enr[s2]]) for s in enr for u in tests[s]]
        cache = a.out / "embeddings"  # voice embeddings: ignored by Git, lets a stopped run resume
        cache.mkdir(exist_ok=True)
        rows, e_test = [], {}
        for f in cache.glob("test_*.npz"):
            z = np.load(f)
            e_test[f.stem[5:]] = z["emb"]
            rows += json.loads(str(z["rows"]))
        with ctx.Pool(a.workers, _init, (dict(METHODS),)) as pool:
            e_enr = dict(pool.imap_unordered(_enrol, [u for us in enr.values() for u in us]))
            print(f"enrolment done ({time.time() - t0:.0f} s)", flush=True)
            todo = [j for j in jobs if j[0] not in e_test]
            for k, (u, r, e) in enumerate(pool.imap_unordered(_test, todo), 1):
                np.savez(cache / f"test_{u}.npz", emb=e, rows=json.dumps(r))
                e_test[u] = e
                rows += r
                if k % 10 == 0:
                    print(f"{k}/{len(todo)} test clips ({time.time() - t0:.0f} s)", flush=True)
        res |= {
            "n_speakers": len(enr),
            "n_test_clips": len(jobs),
            "quality": summary(rows, CONDITIONS),
            "verification": verification(enr, tests, e_enr, e_test),
        }
    rows.sort(key=lambda r: (r["utt"], r["condition"], r["method"]))
    with (a.out / "quality.tsv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, list(rows[0]), delimiter="\t", lineterminator="\n")
        w.writeheader()
        w.writerows(
            {k: round(v, 4) if isinstance(v, float) else v for k, v in r.items()} for r in rows
        )
    (a.out / "results.json").write_text(json.dumps(res, indent=1) + "\n")
    print(f"done in {time.time() - t0:.0f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
