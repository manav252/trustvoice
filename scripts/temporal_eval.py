#!/usr/bin/env python
"""Compare ways of combining live window evidence over time (docs/fusion_spec.md §5).

Input: ``experiments/temporal/asvspoof5_dev_streams/streams.jsonl`` (scripts/temporal_streams.py):
constructed 20 s streams with 9 overlapping window scores each. Window scores become LLRs with
the app's clean calibration (fitted on dev_calibration clips). At every window t a method
gives a statistic S(t), turned into a three-way verdict with the app's rule:

    genuine if S >= hi, synthetic if S < lo, else inconclusive,

where hi is exceeded by 5 % of calibration-spoof (S, t) pairs and lo undercut by 5 % of
calibration-bona-fide pairs (pure streams of ``dev_calibration`` speakers, all t pooled).

Methods:
- ``single``: the latest window only;
- ``cumulative_median``: median of all window scores so far (the app today);
- ``cumulative_mean``: mean LLR so far;
- ``moving_average_k``: mean LLR of the last k windows;
- ``ema_a``: S(t) = a llr(t) + (1 - a) S(t-1);
- ``leaky_sum_l``: S(t) = l S(t-1) + llr(t) (forgetting-factor accumulator, the §5 proposal).

Each method's parameter is chosen on ``dev_calibration`` streams by the share of (stream, t)
with a correct decisive verdict, averaged over pure streams (speed and accuracy together, at
the fixed 5 % rates). Everything is then reported on ``dev_report`` streams, with 95 %
speaker-level bootstrap intervals for the main rates.

    TRUSTVOICE_DATA_ROOT=/data python scripts/temporal_eval.py
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from bandwidth_routing import calibration  # noqa: E402

from research.evaluation.bootstrap import cluster_bootstrap  # noqa: E402

STREAMS = ROOT / "experiments/temporal/asvspoof5_dev_streams/streams.jsonl"
OUT = ROOT / "experiments/temporal/asvspoof5_dev_streams/results.json"
RATE = 0.05
GRIDS = {
    "single": [None],
    "cumulative_median": [None],
    "cumulative_mean": [None],
    "moving_average": [2, 3, 4, 5],
    "ema": [0.2, 0.3, 0.5, 0.7],
    "leaky_sum": [0.3, 0.5, 0.7, 0.9],
}


def statistic(method: str, p, raw: np.ndarray, llr: np.ndarray) -> np.ndarray:
    """[N, T] window scores/LLRs -> [N, T] statistic S(t) using windows 1..t only."""
    n, t_max = llr.shape
    s = np.empty_like(llr)
    for t in range(t_max):
        if method == "single":
            s[:, t] = llr[:, t]
        elif method == "cumulative_median":  # the calibration map is affine and increasing
            s[:, t] = np.median(llr[:, : t + 1], axis=1)
        elif method == "cumulative_mean":
            s[:, t] = llr[:, : t + 1].mean(axis=1)
        elif method == "moving_average":
            s[:, t] = llr[:, max(0, t + 1 - p) : t + 1].mean(axis=1)
        elif method == "ema":
            s[:, t] = llr[:, 0] if t == 0 else p * llr[:, t] + (1 - p) * s[:, t - 1]
        elif method == "leaky_sum":
            s[:, t] = llr[:, 0] if t == 0 else p * s[:, t - 1] + llr[:, t]
        else:
            raise ValueError(method)
    return s


def thresholds(s_bona: np.ndarray, s_spoof: np.ndarray) -> tuple[float, float]:
    hi = float(np.quantile(s_spoof, 1 - RATE))
    lo = float(np.quantile(s_bona, RATE))
    if lo > hi:  # bands would overlap: one cut at the midpoint
        lo = hi = (lo + hi) / 2
    return hi, lo


def verdicts(s: np.ndarray, hi: float, lo: float) -> np.ndarray:
    v = np.full(s.shape, "inconclusive", dtype=object)
    v[s >= hi] = "genuine"
    v[s < lo] = "synthetic"
    return v


def correct_share(v: np.ndarray, kind: np.ndarray) -> float:
    want = np.where(kind == "bonafide", "genuine", "synthetic")[:, None]
    return float((v == want).mean())


def first_time(mask: np.ndarray, ends: np.ndarray) -> np.ndarray:
    """Seconds of audio at the first True per row; NaN if never."""
    idx = np.where(mask.any(axis=1), mask.argmax(axis=1), -1)
    return np.where(idx >= 0, ends[np.maximum(idx, 0)], np.nan)


def pct(x) -> float | None:
    """Percentage of True values, or None when there is nothing to count (NaN is not valid JSON)."""
    x = np.asarray(x)
    return round(100 * float(np.mean(x)), 2) if x.size else None


def fmt_pct(x: float | None) -> str:
    return "  n/a " if x is None else f"{x:5.1f}%"


def mean(x, digits: int) -> float | None:
    x = np.asarray(x)
    return round(float(x.mean()), digits) if x.size else None


def quantiles(x: np.ndarray) -> dict:
    x = x[~np.isnan(x)]
    if x.size == 0:
        return {"p50_s": None, "p95_s": None, "n": 0}
    return {"p50_s": round(float(np.percentile(x, 50)), 2),
            "p95_s": round(float(np.percentile(x, 95)), 2), "n": int(x.size)}  # fmt: skip


def report(v: np.ndarray, rows: list[dict], ends: np.ndarray, switch_s: float) -> dict:
    kind = np.array([r["kind"] for r in rows])
    attack = np.array([r["attack"] or "-" for r in rows])
    flips = (v[:, 1:] != v[:, :-1]).sum(axis=1)
    reversals = ((v[:, 1:] == "genuine") & (v[:, :-1] == "synthetic")) | (
        (v[:, 1:] == "synthetic") & (v[:, :-1] == "genuine")
    )
    out = {}
    for k, want, wrong in (("bonafide", "genuine", "synthetic"), ("spoof", "synthetic", "genuine")):
        m = kind == k
        vk = v[m]
        out[k] = {
            "n_streams": int(m.sum()),
            "final_20s": {c: pct(vk[:, -1] == c) for c in ("genuine", "inconclusive", "synthetic")},
            "wrong_decisive_any_time_pct": pct((vk == wrong).mean(axis=1) > 0),
            "wrong_decisive_share_of_windows_pct": pct(vk == wrong),
            "time_to_first_correct": quantiles(first_time(vk == want, ends)),
            "never_correct_pct": pct(~(vk == want).any(axis=1)),
            "flips_per_stream_mean": mean(flips[m], 2),
            "genuine_synthetic_reversals_per_stream_mean": mean(reversals[m].sum(axis=1), 3),
        }
    sp = kind == "spoof"
    out["spoof"]["final_20s_synthetic_by_attack_pct"] = {
        a: pct(v[sp & (attack == a), -1] == "synthetic") for a in sorted(set(attack[sp]))
    }
    m = kind == "switch"
    if m.any():
        vs = v[m]
        pre = ends <= switch_s  # windows entirely before the switch
        post = ends > switch_s
        det = first_time(vs[:, post] == "synthetic", ends[post]) - switch_s
        out["switch"] = {
            "n_streams": int(m.sum()),
            "false_synthetic_before_switch_pct": pct((vs[:, pre] == "synthetic").any(axis=1)),
            "detected_by_20s_pct": pct(~np.isnan(det)),
            "latency_after_switch": quantiles(det),
            "still_genuine_at_20s_pct": pct(vs[:, -1] == "genuine"),
            "final_20s": {c: pct(vs[:, -1] == c) for c in ("genuine", "inconclusive", "synthetic")},
        }
    return out


def main() -> None:
    t0 = time.time()
    rows = [json.loads(ln) for ln in STREAMS.read_text().splitlines() if ln.strip()]
    ends = np.array(rows[0]["window_end_s"])
    switch_s = next(r["switch_s"] for r in rows if r["kind"] == "switch")
    cal = calibration("wideband")
    raw = np.array([r["scores"] for r in rows], dtype=np.float64)
    llr = cal.a * raw + cal.b
    split = np.array([r["split"] for r in rows])
    kind = np.array([r["kind"] for r in rows])
    spk = np.array([r["speaker"] for r in rows])
    c_pure = (split == "dev_calibration") & (kind != "switch")
    rep = split == "dev_report"

    methods = {}
    for method, grid in GRIDS.items():
        tried = []
        for p in grid:
            s = statistic(method, p, raw, llr)
            hi, lo = thresholds(s[c_pure & (kind == "bonafide")], s[c_pure & (kind == "spoof")])
            tried.append((correct_share(verdicts(s[c_pure], hi, lo), kind[c_pure]), p, hi, lo, s))
        score, p, hi, lo, s = max(tried, key=lambda x: x[0])
        v = verdicts(s, hi, lo)
        rep_rows = [r for r, keep in zip(rows, rep, strict=True) if keep]
        vr = v[rep]
        kr, sr = kind[rep], spk[rep]
        is_b, is_s, is_w = kr == "bonafide", kr == "spoof", kr == "switch"

        def stat(idx, vr=vr, is_b=is_b, is_s=is_s, is_w=is_w):
            b, s_, w = idx[is_b[idx]], idx[is_s[idx]], idx[is_w[idx]]
            post = ends > switch_s
            return {
                "bonafide_final_synthetic_pct": 100 * float((vr[b, -1] == "synthetic").mean()),
                "spoof_final_synthetic_pct": 100 * float((vr[s_, -1] == "synthetic").mean()),
                "spoof_final_genuine_pct": 100 * float((vr[s_, -1] == "genuine").mean()),
                "switch_detected_pct": 100
                * float((vr[w][:, post] == "synthetic").any(axis=1).mean()),
            }

        methods[method if p is None else f"{method}_{p}"] = {
            "method": method,
            "parameter": p,
            "chosen_on_calibration": {
                "grid": grid,
                "correct_decisive_share_by_parameter": {
                    str(q): round(sc, 4) for sc, q, *_ in tried
                },
                "correct_decisive_share": round(score, 4),
            },
            "thresholds": {"genuine_at_or_above": round(hi, 4), "synthetic_below": round(lo, 4)},
            "report": report(vr, rep_rows, ends, switch_s),
            "report_bootstrap": cluster_bootstrap(sr, stat, n_boot=1000),
        }
        name = list(methods)[-1]
        r = methods[name]["report"]
        b_, s_, w_ = r["bonafide"], r["spoof"], r["switch"]
        print(
            f"{name:22s} bona->synth {fmt_pct(b_['final_20s']['synthetic'])} "
            f"| spoof->synth {fmt_pct(s_['final_20s']['synthetic'])} "
            f"t50 {s_['time_to_first_correct']['p50_s']} "
            f"| flips {b_['flips_per_stream_mean']}/{s_['flips_per_stream_mean']} "
            f"| switch {w_['detected_by_20s_pct']}% lat50 {w_['latency_after_switch']['p50_s']}",
            flush=True,
        )
    out = {
        "experiment": "temporal evidence aggregation for live analysis (fusion_spec §5)",
        "note": "constructed streams (concatenated ASVspoof 5 dev clips), not real calls",
        "streams": str(STREAMS.relative_to(ROOT)),
        "calibration": cal.source,
        "rule": f"three-way band at {RATE:.0%} calibration error rates per method, all t pooled",
        "n_streams": {s_: int((split == s_).sum()) for s_ in ("dev_calibration", "dev_report")},
        "window_end_s": ends.tolist(),
        "switch_at_s": switch_s,
        "bootstrap_method": "speaker-level, 1000 resamples of dev_report stream speakers",
        "methods": methods,
        "wall_s": round(time.time() - t0, 1),
    }
    OUT.write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")
    print(f"wrote {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
