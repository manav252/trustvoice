#!/usr/bin/env python
"""Experiment A: zero-shot XLS-R + AASIST versus the deployed AASIST (ASVspoof 5).

Question: does the pretrained XLS-R + AASIST (Tak et al. 2022, trained on ASVspoof 2019 LA)
generalise better than aasist5 (the organisers' AASIST, trained on ASVspoof 5 train) to data
neither was trained on? Protocol: ``docs/VOICE_CLONING_RESEARCH.md`` §5.

Both systems are scored on identical trials, one 64,600-sample crop per clip (each system's
own evaluation padding):

- ASVspoof 5 dev, seeded 10 % subset. Calibration (logistic, prior 0.5) and the three-way
  verdict band are fitted on ``dev_calibration`` speakers; everything is reported on
  ``dev_report`` speakers. Unseen by both: aasist5 was trained on train (A01-A08), dev
  attacks are A09-A16; XLS-R + AASIST never saw ASVspoof 5.
- In-the-Wild, seeded 10 % subset: real-world, unseen by both. Calibration and thresholds
  frozen from ASVspoof 5 ``dev_calibration``; nothing is refitted.
- IndicSynth Hindi pilot clips (spoof only): detection rate at the frozen band.

Uncertainty: speaker-level bootstrap (In-the-Wild: public figure; IndicSynth: target speaker),
1,000 resamples, paired differences XLS-R + AASIST minus aasist5. A difference whose interval
includes 0 is "not significant".

Decision rule (fixed before running): XLS-R + AASIST is adopted as the basis for fine-tuning
only if its minDCF on In-the-Wild is significantly lower AND its minDCF on ASVspoof 5
``dev_report`` is not significantly higher.

Also: a load check of our ONNX scores against the mirror's published per-utterance PyTorch
scores on In-the-Wild, and CPU latency per 4.04 s window at batch 1.

Output: ``experiments/baseline/experiment_a/results.json`` (no audio).

    TRUSTVOICE_DATA_ROOT=/data python scripts/experiment_a.py [--skip-latency]
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import os
import platform
import resource
import sys
import time
from pathlib import Path

import numpy as np
from scipy.stats import rankdata, spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import calibrate_fuse as cf  # noqa: E402

from research.evaluation import asvspoof5_metrics as a5  # noqa: E402
from research.evaluation.bootstrap import cluster_bootstrap  # noqa: E402
from research.evaluation.calibration import LogisticCalibrator, cllr, min_cllr  # noqa: E402
from research.evaluation.metrics import compute_eer, latency_summary  # noqa: E402

BASE = ROOT / "experiments" / "baseline"
SYSTEMS = {
    "aasist5": BASE / "aasist_asvspoof5_pretrained",
    "w2v2_aasist": BASE / "w2v2_aasist_pretrained",
}
OUT = BASE / "experiment_a" / "results.json"
HINDI_CLIPS = ROOT / "experiments" / "hindi" / "indicsynth_pilot" / "clips.tsv"
ARENA_ITW = "arena_InTheWild.scores.txt"  # mirror's published PyTorch scores, in the model dir
N_BOOT = 1000


def auc(bona: np.ndarray, spoof: np.ndarray) -> float:
    """P(score of a random bona fide > a random spoof), ties counted half (Mann-Whitney)."""
    r = rankdata(np.concatenate([bona, spoof]))
    return float(
        (r[: bona.size].sum() - bona.size * (bona.size + 1) / 2) / (bona.size * spoof.size)
    )


def metrics(bona: np.ndarray, spoof: np.ndarray) -> dict[str, float]:
    t1 = a5.track1(bona, spoof)
    return {
        "min_dcf": round(t1["min_dcf"], 4),
        "eer_percent": round(100 * t1["eer"], 3),
        "roc_auc": round(auc(bona, spoof), 4),
        "min_cllr_bits": round(min_cllr(bona, spoof), 4),
    }


def band_rates(llr, is_b, lo, hi) -> dict[str, float]:
    """Three-way verdict at frozen LLR thresholds, as rates of each class (percent)."""
    syn, gen = llr < lo, llr >= hi
    b, s = is_b, ~is_b
    out = {}
    if s.any():
        out |= {
            "spoof_detected_pct": 100 * float(syn[s].mean()),
            "spoof_called_genuine_pct": 100 * float(gen[s].mean()),  # false acceptance
            "spoof_inconclusive_pct": 100 * float((~syn & ~gen)[s].mean()),
        }
    if b.any():
        out |= {
            "bonafide_called_synthetic_pct": 100 * float(syn[b].mean()),  # false alarm
            "bonafide_called_genuine_pct": 100 * float(gen[b].mean()),
            "bonafide_inconclusive_pct": 100 * float((~syn & ~gen)[b].mean()),
        }
    return out


def load_dev(system: str, spk: dict[str, str], part: dict[str, str]):
    sc = cf.read_cm(SYSTEMS[system] / "asvspoof5_dev_subset10" / "scores.txt")
    return {u: (k, s, spk[u], part[spk[u]]) for u, (k, s) in sc.items()}


def itw_meta(data_root: Path) -> dict[str, str]:
    with (data_root / "InTheWild" / "meta.csv").open() as fh:
        return {r["file"]: r["speaker"] for r in csv.DictReader(fh)}


def paired(clusters, is_b, scores: dict[str, np.ndarray], llrs=None, band=None) -> dict:
    """Cluster bootstrap of each system's minDCF/EER and of the paired differences."""
    names = list(scores)

    def stat(idx):
        out = {}
        b = idx[is_b[idx]]
        s = idx[~is_b[idx]]
        for n in names:
            t1 = a5.track1(scores[n][b], scores[n][s])
            out[f"{n}.min_dcf"] = t1["min_dcf"]
            out[f"{n}.eer_percent"] = 100 * t1["eer"]
            if band is not None:
                r = band_rates(llrs[n][idx], is_b[idx], *band[n])
                out[f"{n}.bonafide_called_synthetic_pct"] = r["bonafide_called_synthetic_pct"]
                out[f"{n}.spoof_detected_pct"] = r["spoof_detected_pct"]
        a, w = names
        for m in ("min_dcf", "eer_percent"):
            out[f"diff.{m}"] = out[f"{w}.{m}"] - out[f"{a}.{m}"]
        return out

    return cluster_bootstrap(clusters, stat, n_boot=N_BOOT)


def significant(ci) -> str:
    lo, hi = ci
    return "lower" if hi < 0 else "higher" if lo > 0 else "not significant"


# ---------------------------------------------------------------- Hindi (IndicSynth pilot)


def score_hindi(system: str, data_root: Path) -> Path:
    """One crop per pilot clip (resampled to 16 kHz), cached per system. Spoof only."""
    out = SYSTEMS[system] / "indicsynth_pilot" / "scores.tsv"
    if out.exists():
        return out
    import pyarrow.parquet as pq
    import soundfile as sf

    from research.preprocessing.transforms import resample, to_mono

    if system == "aasist5":
        import torch

        from research.models.antispoofing.aasist import OfficialAASIST

        cm = OfficialAASIST("AASIST-ASVspoof5")
    else:
        from research.models.antispoofing.w2v2_aasist import W2V2AASIST

        cm = W2V2AASIST()
    rows = list(csv.DictReader(HINDI_CLIPS.open(), delimiter="\t"))
    cache: dict[str, list] = {}
    lines = ["id\tgenerator\ttarget_speaker\tscore\n"]
    for r in rows:
        stem, i = r["id"].rsplit("/", 1)
        if stem not in cache:
            path = data_root / "IndicSynth" / "Hindi" / "sample" / f"{stem}.parquet"
            cache[stem] = pq.read_table(path, columns=["audio"]).to_pylist()
        x, sr = sf.read(io.BytesIO(cache[stem][int(i)]["audio"]["bytes"]), always_2d=True)
        x = resample(to_mono(x.T.astype(np.float32)), sr, 16000)[0].astype(np.float64)
        xb = cm.pad(x)[None].astype(np.float32)
        if system == "aasist5":
            s = float(cm.score_batch(torch.from_numpy(xb))[0])
        else:
            s = float(cm.score_batch(xb)[0])
        lines.append(f"{r['id']}\t{r['generator']}\t{r['target_speaker']}\t{s:.8f}\n")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(lines))
    return out


# ---------------------------------------------------------------- latency


def latency(system: str, threads: int, runs: int = 100, warmup: int = 10) -> dict:
    rng = np.random.default_rng(0)
    x = (0.05 * rng.standard_normal((1, 64600))).astype(np.float32)
    if system == "aasist5":
        import torch

        from research.models.antispoofing.aasist import OfficialAASIST

        torch.set_num_threads(threads)
        cm = OfficialAASIST("AASIST-ASVspoof5")

        def run():
            cm.score_batch(torch.from_numpy(x))
    else:
        from research.models.antispoofing.w2v2_aasist import W2V2AASIST

        cm = W2V2AASIST(threads=threads)

        def run():
            cm.score_batch(x)

    for _ in range(warmup):
        run()
    times = []
    for _ in range(runs):
        t0 = time.perf_counter()
        run()
        times.append(time.perf_counter() - t0)
    s = latency_summary(times)
    s.update(threads=threads, window_s=64600 / 16000,
             real_time_factor_p50=round(s["p50_ms"] / 1000 / (64600 / 16000), 4))  # fmt: skip
    return s


def latency_subprocess(system: str, threads: int) -> dict:
    """Each measurement in a fresh process, so peak memory belongs to that model alone."""
    import subprocess

    code = (
        "import json,resource,sys;sys.path.insert(0,'scripts');import experiment_a as e;"
        f"r=e.latency({system!r},{threads});"
        "r['peak_rss_mb']=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,1);"
        "print(json.dumps(r))"
    )
    p = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True,
                       check=True)  # fmt: skip
    return json.loads(p.stdout.strip().splitlines()[-1])


# ---------------------------------------------------------------- main


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--skip-latency", action="store_true")
    args = ap.parse_args()
    if not os.environ.get("TRUSTVOICE_DATA_ROOT"):
        raise SystemExit("set TRUSTVOICE_DATA_ROOT")
    data_root = Path(os.environ["TRUSTVOICE_DATA_ROOT"])
    names = list(SYSTEMS)

    # ASVspoof 5 dev: calibrate on dev_calibration, report on dev_report
    spk = cf.track1_speakers(data_root / "ASVspoof5" / "protocols")
    part = cf.speaker_part(cf.SPLIT)
    dev = {n: load_dev(n, spk, part) for n in names}
    utts = sorted(set.intersection(*(set(d) for d in dev.values())))
    if any(len(d) != len(utts) for d in dev.values()):
        raise SystemExit("systems scored different ASVspoof 5 trials")
    first = dev[names[0]]
    key = np.array([first[u][0] for u in utts])
    is_b = key == "bonafide"
    dspk = np.array([first[u][2] for u in utts])
    dpart = np.array([first[u][3] for u in utts])
    attack = {}
    for line in (
        (data_root / "ASVspoof5/protocols/ASVspoof5.dev.track_1.tsv").read_text().split("\n")
    ):
        f = line.split()
        if f:
            attack[f[1]] = f[7]
    att = np.array([attack[u] for u in utts])
    cal, rep = dpart == "dev_calibration", dpart == "dev_report"

    raw = {n: np.array([dev[n][u][1] for u in utts]) for n in names}
    calib, llr, band, dev_out = {}, {}, {}, {}
    for n in names:
        c = LogisticCalibrator().fit(raw[n][cal & is_b], raw[n][cal & ~is_b])
        calib[n] = c
        llr[n] = c.transform(raw[n])
        vb = cf.verdict_band(llr[n][cal & is_b], llr[n][cal & ~is_b],
                             llr[n][rep & is_b], llr[n][rep & ~is_b])  # fmt: skip
        band[n] = (vb["synthetic_below_llr"], vb["genuine_above_llr"])
        rb, rs = llr[n][rep & is_b], llr[n][rep & ~is_b]
        dev_out[n] = {
            "calibration": c.to_dict(),
            "report": metrics(rb, rs)
            | {
                "cllr_bits": round(cllr(rb, rs), 4),
                "act_dcf": round(a5.track1(rb, rs)["act_dcf"], 4),
            },
            "verdict_band": vb,
            "per_attack_eer_percent": {
                a: round(100 * compute_eer(rb, llr[n][rep & (att == a)])[0], 2)
                for a in sorted(set(att[~is_b]))
            },
        }
    dev_boot = paired(dspk[rep], is_b[rep], {n: llr[n][rep] for n in names},
                      {n: llr[n][rep] for n in names}, band)  # fmt: skip

    # In-the-Wild: frozen calibration and band
    meta = itw_meta(data_root)
    itw = {n: cf.read_cm(SYSTEMS[n] / "in_the_wild_subset10" / "scores.txt") for n in names}
    iu = sorted(set.intersection(*(set(d) for d in itw.values())))
    if any(len(d) != len(iu) for d in itw.values()):
        raise SystemExit("systems scored different In-the-Wild trials")
    ib = np.array([itw[names[0]][u][0] == "bonafide" for u in iu])
    ispk = np.array([meta[u] for u in iu])
    illr = {n: calib[n].transform(np.array([itw[n][u][1] for u in iu])) for n in names}
    itw_out = {}
    for n in names:
        b, s = illr[n][ib], illr[n][~ib]
        itw_out[n] = metrics(b, s) | {
            "cllr_bits": round(cllr(b, s), 4),
            "verdict_at_frozen_band": {
                k: round(v, 2) for k, v in band_rates(illr[n], ib, *band[n]).items()
            },
        }
    itw_boot = paired(ispk, ib, illr, illr, band)

    # Load check: our ONNX scores vs the mirror's published PyTorch scores (ITW_<n> = <n>.wav)
    from research.models.antispoofing import w2v2_aasist

    arena_path = w2v2_aasist.default_model_dir() / ARENA_ITW
    load_check = None
    if arena_path.exists():
        arena = {}
        for line in arena_path.read_text().splitlines():
            u, s = line.split()
            arena[u.removeprefix("ITW_") + ".wav"] = float(s)
        ours = np.array([itw["w2v2_aasist"][u][1] for u in iu])
        ref = np.array([arena[u] for u in iu])
        d = np.abs(ours - ref)
        load_check = {
            "reference": f"{w2v2_aasist.HF_REPO}@{w2v2_aasist.REVISION} "
            ".eval_results/.../InTheWild/scores.txt (PyTorch, published)",
            "n": int(d.size),
            "max_abs_diff": round(float(d.max()), 5),
            "median_abs_diff": round(float(np.median(d)), 6),
            "spearman": round(float(spearmanr(ours, ref).statistic), 6),
        }

    # Hindi: spoof-only detection at the frozen band
    hindi = {}
    hindi_boot_in = {}
    for n in names:
        rows = list(csv.DictReader(score_hindi(n, data_root).open(), delimiter="\t"))
        hl = calib[n].transform(np.array([float(r["score"]) for r in rows]))
        gen = np.array([r["generator"] for r in rows])
        hindi_boot_in[n] = (hl, np.array([r["target_speaker"] for r in rows]))
        hindi[n] = {
            "n": len(rows),
            "all": {k: round(v, 2) for k, v in
                    band_rates(hl, np.zeros(hl.size, bool), *band[n]).items()},
            **{g: {k: round(v, 2) for k, v in
                   band_rates(hl[gen == g], np.zeros(int((gen == g).sum()), bool),
                              *band[n]).items()}
               for g in sorted(set(gen))},
        }  # fmt: skip
    hspk = hindi_boot_in[names[0]][1]

    def hstat(idx):
        out = {
            f"{n}.spoof_detected_pct": 100 * float((hindi_boot_in[n][0][idx] < band[n][0]).mean())
            for n in names
        }
        out["diff.spoof_detected_pct"] = (out["w2v2_aasist.spoof_detected_pct"]
                                          - out["aasist5.spoof_detected_pct"])  # fmt: skip
        return out

    hindi_boot = cluster_bootstrap(hspk, hstat, n_boot=N_BOOT)

    lat = None
    if not args.skip_latency:
        lat = {n: [latency_subprocess(n, t) for t in (os.cpu_count() or 1, 1)] for n in names}

    decision_itw = significant(itw_boot["diff.min_dcf"]["ci95"])
    decision_dev = significant(dev_boot["diff.min_dcf"]["ci95"])
    adopt = decision_itw == "lower" and decision_dev != "higher"
    out = {
        "experiment": "A: zero-shot XLS-R + AASIST vs aasist5 on unseen data",
        "protocol": "docs/VOICE_CLONING_RESEARCH.md section 5",
        "systems": {
            "aasist5": "AASIST, ASVspoof 5 organisers' baseline, trained on ASVspoof 5 train",
            "w2v2_aasist": "wav2vec 2.0 XLS-R 300M + AASIST, Tak et al. 2022, trained on "
            "ASVspoof 2019 LA (ONNX FP32 export of LA_model.pth)",
        },
        "scores": {n: str(SYSTEMS[n].relative_to(ROOT)) for n in names},
        "input": "one crop: first 64,600 samples at 16 kHz, tiled if shorter",
        "bootstrap": f"speaker-level, {N_BOOT} resamples, seed 1234; diff = w2v2_aasist - aasist5",
        "asvspoof5_dev": {
            "n_calibration": {
                "bonafide": int((cal & is_b).sum()),
                "spoof": int((cal & ~is_b).sum()),
            },
            "n_report": {
                "bonafide": int((rep & is_b).sum()),
                "spoof": int((rep & ~is_b).sum()),
                "speakers": int(np.unique(dspk[rep]).size),
            },
            "systems": dev_out,
            "bootstrap_report": dev_boot,
        },
        "in_the_wild": {
            "n": {
                "bonafide": int(ib.sum()),
                "spoof": int((~ib).sum()),
                "speakers": int(np.unique(ispk).size),
            },
            "note": "calibration and band frozen from ASVspoof 5 dev_calibration",
            "systems": itw_out,
            "bootstrap": itw_boot,
            "load_check_w2v2_vs_published": load_check,
        },  # fmt: skip
        "indicsynth_hindi_spoof_only": {
            "note": "pilot clips, resampled 24 -> 16 kHz, one crop; frozen band; no real Hindi",
            "systems": hindi,
            "bootstrap": hindi_boot,
        },
        "latency_cpu_batch1": lat,
        "host": {"cpu_count": os.cpu_count(), "python": platform.python_version()},
        "decision": {
            "rule": "adopt XLS-R + AASIST for fine-tuning iff minDCF on In-the-Wild is "
            "significantly lower and minDCF on ASVspoof 5 dev_report is not significantly higher",
            "in_the_wild_min_dcf_diff": decision_itw,
            "asvspoof5_dev_report_min_dcf_diff": decision_dev,
            "adopt": adopt,
        },
        "peak_rss_mb_analysis": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1),
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out["decision"], indent=2))


if __name__ == "__main__":
    main()
