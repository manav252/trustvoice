#!/usr/bin/env python
"""Robustness of the web phone's AI-voice check, scored exactly as the web phone scores it.

Model and path: ``aasist5.onnx`` (the file the browser runs) through ONNX Runtime, every 4.04 s
window with a 2 s hop, median window score, the wideband calibration in ``meta.json`` (the web
phone always uses it; WebRTC audio is wideband) and the app's three verdicts: "AI voice"
(synthetic), "Not sure" (inconclusive), "Sounds human" (genuine).

Trials:

- ``asv_real`` / ``asv_fake``: the seeded ASVspoof 5 ``dev_report`` sample of
  ``scripts/scenario_eval.py`` (200 bona fide, 200 spoof; English);
- ``pilot_real`` / ``pilot_fake``: the consented T7 set ``pilot1`` (10 real, 10 Qwen3-TTS clones of
  the same speaker; English), if present;
- ``hindi_fake``: a seeded sample of IndicSynth Hindi (100 freevc24 voice conversion, 100 xtts_v2
  TTS clones) from the shards on disk. IndicSynth has no bona fide Hindi speech, so for Hindi only
  the share of fakes caught or missed is measured; false alarms on real Hindi speech are not.

Scenarios: a subset of ``research/preprocessing/scenarios.py`` chosen for calls (codecs, car,
street, loudspeaker replay). All are SIMULATIONS (see that module); real recordings remain the
evidence.

Outputs: ``experiments/robustness/webphone/<scenario>.tsv`` (per-clip median score; clip ids only,
no audio) and ``results.json``.

    TRUSTVOICE_DATA_ROOT=/data python scripts/scenario_eval_webphone.py [--scenarios clean msbc]
"""

from __future__ import annotations

import argparse
import io
import json
import os
import sys
import time
import zlib
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import scenario_eval as se  # noqa: E402

from research.evaluation import asvspoof5_metrics as a5  # noqa: E402
from research.preprocessing.scenarios import SR, apply  # noqa: E402
from research.preprocessing.transforms import resample, to_mono  # noqa: E402

OUT = ROOT / "experiments/robustness/webphone"
SEED = 1234
SCENARIOS = [
    "clean", "opus_wb24", "gsm_fr", "msbc", "pink_snr10", "babble_snr10", "car_bluetooth",
    "car_web_call", "reverb_rt03", "speaker_replay", "speaker_replay_web_call",
    "speaker_replay_sim_call",
]  # fmt: skip
SETS = ["asv_real", "asv_fake", "pilot_real", "pilot_fake", "hindi_fake"]


def hindi_trials(data_root: Path, n_per_gen: int):
    """-> [(utt, set, generator, (parquet path, row))] seeded per generator."""
    import pyarrow.parquet as pq

    d = data_root / "IndicSynth" / "Hindi"
    files = sorted(d.glob("*.parquet")) + sorted((d / "sample").glob("*.parquet"))
    pool: dict[str, list] = {}
    for f in files:
        gens = pq.read_table(f, columns=["Generative Model"]).column(0).to_pylist()
        for i, g in enumerate(gens):
            pool.setdefault(g, []).append((f, i))
    rng = np.random.default_rng(SEED)
    out = []
    for g in sorted(pool):
        items = pool[g]
        pick = sorted(rng.choice(len(items), min(n_per_gen, len(items)), replace=False))
        for k in pick:
            f, i = items[k]
            out.append((f"indic_{f.stem}_{i}", "hindi_fake", g, (f, i)))
    return out


_PQ_CACHE: dict = {}


def load_hindi(ref) -> np.ndarray:
    import pyarrow.parquet as pq

    f, i = ref
    if f not in _PQ_CACHE:
        _PQ_CACHE.clear()
        _PQ_CACHE[f] = pq.read_table(f, columns=["audio"]).column(0).to_pylist()
    x, sr = sf.read(io.BytesIO(_PQ_CACHE[f][i]["bytes"]), always_2d=True)
    x = to_mono(x.T.astype(np.float32))
    return (resample(x, sr, SR)[0] if sr != SR else x[0]).astype(np.float64)


class WebPhoneScorer:
    """The browser's model and windowing (backend/app/static/phone/detector*.js, logic.js)."""

    def __init__(self, model_dir: Path, threads: int):
        import onnxruntime as ort

        self.meta = json.loads((model_dir / "meta.json").read_text())
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads
        self.sess = ort.InferenceSession(str(model_dir / "aasist5.onnx"), opts)
        self.win, self.hop = self.meta["window"], self.meta["hop"]
        self.cal = self.meta["calibration"]["wideband"]

    def windows(self, x: np.ndarray) -> np.ndarray:
        n = x.size
        if n <= self.win:
            bounds = [(0, n)]
        else:
            bounds = [(s, s + self.win) for s in range(0, n - self.win + 1, self.hop)]
            if bounds[-1][1] < n:
                bounds.append((n - self.win, n))
        out = []
        for a, b in bounds:
            seg = x[a:b]
            if seg.size < self.win:
                seg = np.resize(seg, self.win)  # tiles, as padWindow
            out.append(seg)
        return np.stack(out).astype(np.float32)

    def score(self, x: np.ndarray) -> float:
        w = self.windows(x)
        s = self.sess.run(None, {"audio": w})[0].reshape(-1)
        return float(np.median(s))

    def vote(self, score: float) -> str:
        llr = self.cal["a"] * score + self.cal["b"]
        if llr >= self.cal["genuine_above_llr"]:
            return "genuine"
        return "synthetic" if llr < self.cal["synthetic_below_llr"] else "inconclusive"


def all_trials(data_root: Path, n_per_class: int, n_hindi: int):
    asv, babble_paths = se.sample_trials(data_root, n_per_class)
    trials = [(u, "asv_real" if k == "bonafide" else "asv_fake", spk, p) for u, k, spk, p in asv]
    trials += [(u, "pilot_real" if k == "bonafide" else "pilot_fake", spk, p)
               for u, k, spk, p in se.pilot_trials(data_root)]  # fmt: skip
    trials += hindi_trials(data_root, n_hindi)
    return trials, babble_paths


def load_any(ref) -> np.ndarray:
    return load_hindi(ref) if isinstance(ref, tuple) else se.load16(Path(ref))


def run(name: str, trials, ctx, scorer: WebPhoneScorer) -> None:
    path = OUT / f"{name}.tsv"
    done = set()
    if path.exists():
        lines = [ln for ln in path.read_text().splitlines() if len(ln.split("\t")) == 4]
        path.write_text("".join(ln + "\n" for ln in lines))
        done = {ln.split("\t")[0] for ln in lines[1:]}
    else:
        path.write_text("utt\tset\tgroup\tscore\n")
    t0, n = time.time(), 0
    with path.open("a") as fh:
        for utt, st, grp, ref in trials:
            if utt in done:
                continue
            seed = zlib.crc32(f"{utt}|{name}|{SEED}".encode())
            y = np.clip(apply(name, load_any(ref), seed, ctx), -1.0, 1.0)
            fh.write(f"{utt}\t{st}\t{grp}\t{scorer.score(y):.6f}\n")
            fh.flush()
            n += 1
    print(f"{name}: {n} scored in {time.time() - t0:.0f} s", flush=True)


def summarise(scorer: WebPhoneScorer, names) -> dict:
    res = {}
    for name in names:
        rows = [ln.split("\t") for ln in (OUT / f"{name}.tsv").read_text().splitlines()[1:]]
        d: dict = {}
        by: dict[str, list[float]] = {}
        for _, st, grp, s in rows:
            by.setdefault(st, []).append(float(s))
            if st == "hindi_fake":
                by.setdefault(f"hindi_fake:{grp}", []).append(float(s))
        for st, scores in sorted(by.items()):
            v = [scorer.vote(s) for s in scores]
            d[st] = {
                "n": len(v),
                "ai_voice_pct": round(100 * v.count("synthetic") / len(v), 1),
                "not_sure_pct": round(100 * v.count("inconclusive") / len(v), 1),
                "sounds_human_pct": round(100 * v.count("genuine") / len(v), 1),
            }
        real = np.array(by.get("asv_real", []))
        for fk in ("asv_fake", "hindi_fake"):
            if real.size and fk in by:
                d[f"eer_pct_asv_real_vs_{fk}"] = round(
                    100 * a5.track1(real, np.array(by[fk]))["eer"], 1
                )
        res[name] = d
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenarios", nargs="*", default=SCENARIOS)
    ap.add_argument("--n-per-class", type=int, default=200)
    ap.add_argument("--n-hindi-per-generator", type=int, default=100)
    ap.add_argument("--threads", type=int, default=os.cpu_count() or 4)
    a = ap.parse_args()
    data_root = Path(os.environ.get("TRUSTVOICE_DATA_ROOT", Path.home() / "trustvoice-data"))
    OUT.mkdir(parents=True, exist_ok=True)
    scorer = WebPhoneScorer(data_root / "models" / "aasist5_onnx", a.threads)
    trials, babble_paths = all_trials(data_root, a.n_per_class, a.n_hindi_per_generator)
    ctx = {"babble": [se.load16(Path(p)) for p in babble_paths]}
    print(
        f"{len(trials)} trials: " + ", ".join(f"{s}={sum(t[1] == s for t in trials)}" for s in SETS)
    )
    for name in a.scenarios:
        run(name, trials, ctx, scorer)
    done = [n for n in SCENARIOS if (OUT / f"{n}.tsv").exists()]
    out = {
        "experiment": "web phone AI-voice check under simulated conditions",
        "note": "SIMULATIONS (research/preprocessing/scenarios.py). Scored as the web phone: "
        "aasist5.onnx, all 4.04 s windows (hop 2 s), median, wideband calibration. IndicSynth has "
        "no bona fide Hindi speech, so Hindi false alarms are not measured; EERs pair English "
        "ASVspoof 5 bona fide with each fake set.",
        "verdict_thresholds_llr": {
            k: scorer.cal[k] for k in ("genuine_above_llr", "synthetic_below_llr")
        },
        "trials": {s: sum(t[1] == s for t in trials) for s in SETS},
        "scenarios": summarise(scorer, done),
    }
    (OUT / "results.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out["scenarios"].get("clean", {}), indent=1)[:1500])


if __name__ == "__main__":
    main()
