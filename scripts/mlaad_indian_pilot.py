#!/usr/bin/env python
"""Indian-language pilot: the app's verdicts on MLAAD synthetic speech in Indian languages.

MLAAD (Hugging Face ``mueller91/MLAAD``, CC BY-NC 4.0, "strictly for non-commercial academic
research use", gated with automatic approval) holds only synthetic speech, one folder per
language and text-to-speech model. The tree listing (read 2026-12-10, v12) has Indian-language
folders for Hindi (11 models), Tamil (6), Bengali (4), Marathi, Gujarati, Kannada, Malayalam
(3 each), Urdu (2), Punjabi, Odia and Nepali (1 each).

This script is for evaluation only; it never trains on MLAAD. It:

1. lists every model folder of the chosen languages (no audio);
2. draws a seeded sample of clips per model and downloads only those, plus each folder's
   ``meta.csv`` (cached under ``$TRUSTVOICE_DATA_ROOT/MLAAD/``, never in git);
3. runs every clip through ``FileAnalyzer.analyze`` exactly as the app does.

Output (no audio): ``experiments/hindi/mlaad_indian_pilot/`` with per-clip scores and a summary
per language and per model. Intervals are 95 % bootstrap intervals over models, because the
model is the main source of variation; with few models per language they are wide. Only spoofs
are measured, so there is no false-alarm rate on real Indian voices.

Access: sign in to Hugging Face with the account whose read token this environment uses and
accept the terms on the dataset page once. Until then downloads fail with 403.

    TRUSTVOICE_DATA_ROOT=/data python scripts/mlaad_indian_pilot.py [--clips-per-model 20]
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import os
import random
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from research.evaluation.bootstrap import cluster_bootstrap  # noqa: E402

REPO = "mueller91/MLAAD"
TREE = f"https://huggingface.co/api/datasets/{REPO}/tree/main/"
FILE = f"https://huggingface.co/datasets/{REPO}/resolve/main/"
LANGS = {"hi": "Hindi", "bn": "Bengali", "ta": "Tamil", "mr": "Marathi", "gu": "Gujarati",
         "kn": "Kannada", "ml": "Malayalam", "pa": "Punjabi", "or": "Odia", "ur": "Urdu",
         "ne": "Nepali"}  # fmt: skip
OUT = ROOT / "experiments/hindi/mlaad_indian_pilot"
SEED = 1234
VERDICTS = ("likely genuine", "inconclusive", "likely synthetic")


def get(url: str, timeout: int = 120) -> urllib.request.addinfourl:
    try:
        return urllib.request.urlopen(url, timeout=timeout)
    except urllib.error.HTTPError as e:
        if e.code in (401, 403):
            raise SystemExit(
                f"{e.code} for {url}\nAccept the MLAAD terms at "
                f"https://huggingface.co/datasets/{REPO} "
                "with the Hugging Face account whose token this environment uses, then run again."
            ) from e
        raise


def tree(path: str) -> list[dict]:
    out, url = [], TREE + urllib.parse.quote(path)
    while url:
        r = get(url)
        out += json.load(r)
        link, url = r.headers.get("Link", ""), None
        if 'rel="next"' in link:
            url = link.split("<")[1].split(">")[0]
    return out


def listing(cache: Path) -> dict:
    """{lang: {model: [wav paths]}}, cached."""
    if cache.exists():
        return json.loads(cache.read_text())
    lst = {}
    for lang in LANGS:
        models = [x["path"] for x in tree(f"fake/{lang}") if x["type"] == "directory"]
        lst[lang] = {
            m.split("/")[-1]: sorted(f["path"] for f in tree(m) if f["path"].endswith(".wav"))
            for m in models
        }
        print(lang, {m: len(v) for m, v in lst[lang].items()}, flush=True)
    cache.write_text(json.dumps(lst))
    return lst


def fetch(path: str, cache_root: Path) -> Path:
    dst = cache_root / path
    if not dst.exists():
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_suffix(dst.suffix + ".part")
        tmp.write_bytes(get(FILE + urllib.parse.quote(path)).read())
        tmp.rename(dst)
    return dst


def meta(lang: str, model: str, cache_root: Path) -> dict[str, dict]:
    p = fetch(f"fake/{lang}/{model}/meta.csv", cache_root)
    text = p.read_text(encoding="utf-8", errors="replace")
    rows = csv.DictReader(io.StringIO(text), delimiter="|")
    return {Path(r.get("path", "")).name: r for r in rows}


def summary(sel: list[dict]) -> dict:
    v = np.array([c["verdict"] for c in sel])
    models = np.array([f"{c['lang']}/{c['model']}" for c in sel])

    def stat(idx):
        return {
            "likely_synthetic_pct": 100 * float((v[idx] == "likely synthetic").mean()),
            "likely_genuine_pct": 100 * float((v[idx] == "likely genuine").mean()),
        }

    out = {
        "n_clips": len(sel),
        "n_models": int(np.unique(models).size),
        "verdicts_pct": {k: round(100 * float((v == k).mean()), 2) for k in VERDICTS},
        "routed_to_phone_calibration_pct": round(
            100 * float(np.mean([c["band"] == "narrowband" for c in sel])), 2),
        "median_score": round(float(np.median([c["score"] for c in sel])), 4),
        "sample_rates": sorted({c["sample_rate"] for c in sel}),
        "median_duration_s": round(float(np.median([c["duration_s"] for c in sel])), 2),
    }  # fmt: skip
    if out["n_models"] > 1:
        out["bootstrap_over_models"] = cluster_bootstrap(models, stat, n_boot=1000)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--clips-per-model", type=int, default=20)
    ap.add_argument("--langs", default=",".join(LANGS), help="comma-separated MLAAD codes")
    ap.add_argument("--threads", type=int, default=2)
    args = ap.parse_args()
    if not os.environ.get("TRUSTVOICE_DATA_ROOT"):
        raise SystemExit("set TRUSTVOICE_DATA_ROOT")
    data = Path(os.environ["TRUSTVOICE_DATA_ROOT"]) / "MLAAD"
    data.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    langs = [x for x in args.langs.split(",") if x]
    t0 = time.time()

    lst = listing(data / "listing_indian.json")
    rng = random.Random(SEED)
    plan = []
    for lang in langs:
        for model, wavs in sorted(lst[lang].items()):
            pick = rng.sample(wavs, min(args.clips_per_model, len(wavs)))
            plan += [(lang, model, p) for p in sorted(pick)]
    print(f"{len(plan)} clips planned from {sum(len(lst[x]) for x in langs)} models", flush=True)

    import soundfile as sf

    from research.inference.analyze import FileAnalyzer

    fa = FileAnalyzer(("aasist5",), threads=args.threads)
    clips, metas = [], {}
    for lang, model, path in plan:
        if (lang, model) not in metas:
            metas[(lang, model)] = meta(lang, model, data)
        m = metas[(lang, model)].get(Path(path).name, {})
        wav = fetch(path, data)
        info = sf.info(wav)
        a = fa.analyze(wav)
        d = a.detectors[0]
        clips.append({
            "id": path.removeprefix("fake/"), "lang": lang, "model": model,
            "architecture": m.get("architecture", ""),
            "is_original_language": m.get("is_original_language", ""),
            "sample_rate": info.samplerate, "duration_s": round(info.duration, 3),
            "score": d.file_score, "llr": d.file_llr, "vote": d.vote, "verdict": a.verdict,
            "band": a.channel["band"], "high_band_db": a.channel["high_band_db"],
        })  # fmt: skip
        if len(clips) % 50 == 0:
            print(f"{len(clips)}/{len(plan)} clips scored ({time.time() - t0:.0f} s)", flush=True)

    with (OUT / "clips.tsv").open("w") as fh:
        keys = list(clips[0])
        fh.write("\t".join(keys) + "\n")
        fh.writelines("\t".join(str(c[k]) for k in keys) + "\n" for c in clips)

    result = {
        "experiment": "MLAAD Indian-language pilot: app verdicts on synthetic speech",
        "dataset": f"huggingface.co/datasets/{REPO} (fake/<lang>), CC BY-NC 4.0, research only",
        "note": "spoof side only, evaluation only (never trained on); MLAAD has no genuine speech",
        "sample": {"seed": SEED, "clips_per_model": args.clips_per_model, "langs": langs},
        "detector": "aasist5 via research.inference.analyze.FileAnalyzer.analyze (app path)",
        "reference_asvspoof5_dev_report_spoofs": {
            "likely synthetic": 75.68, "likely genuine": 5.23,
            "source": "experiments/fusion/asvspoof5_dev_probe"},
        "overall": summary(clips),
        "by_language": {LANGS[x]: summary([c for c in clips if c["lang"] == x]) for x in langs
                        if any(c["lang"] == x for c in clips)},
        "by_model": {f"{x}/{m}": summary([c for c in clips if c["lang"] == x and c["model"] == m])
                     for x, m in sorted({(c["lang"], c["model"]) for c in clips})},
        "wall_s": round(time.time() - t0, 1),
    }  # fmt: skip
    (OUT / "results.json").write_text(json.dumps(result, indent=2) + "\n")
    print("overall", result["overall"]["verdicts_pct"])
    for k, s in result["by_language"].items():
        print(f"{k:10s} n={s['n_clips']:4d} models={s['n_models']:2d} {s['verdicts_pct']}")
    for k, s in result["by_model"].items():
        print(f"{k:50s} {s['verdicts_pct']['likely synthetic']:6.1f} % likely synthetic")


if __name__ == "__main__":
    main()
