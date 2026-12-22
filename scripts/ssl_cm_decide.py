#!/usr/bin/env python
"""Apply the rules of docs/podonos_submission_plan.md (fixed on 16 Dec 2026, before v2 results).

``threshold --run R``: the logit, on a 0.25 grid, that minimises the mean of the balanced error
  on In-the-Wild and on the Indian test (both held out); writes experiments/ssl_cm/R/
  threshold.json. Never reads Podonos clips or the real-half proxy.
  ``--rule jan`` (fixed on 22 Dec 2026, before any v3 result): adds a third term, the mean of
  the false alarms on clean English (set clean_en) and the misses on In-the-Wild; writes
  threshold_jan.json.
``compare --old v1 --new v2``: v2 replaces v1 only if, each at its own threshold,
  (1) In-the-Wild balanced error is lower, (2) Indian balanced error is at most 0.5 points
  higher, (3) the real-half proxy (studio, 8 kHz and 16 kHz versions pooled) calls at least as
  many real clips real. Writes experiments/ssl_cm/decision_<old>_vs_<new>.json.
  ``--short`` (v4 on, fixed before v4 was trained) adds (4): lower balanced error on clips of at
  most 2 s, real clean English against fake In-the-Wild (experiments/ssl_cm/short_clips.tsv).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "experiments/ssl_cm"


def load(run: str, s: str) -> tuple[np.ndarray, np.ndarray]:
    rows = [ln.split("\t") for ln in (RUNS / run / s / "scores.tsv").read_text().splitlines()[1:]]
    return np.array([float(r[3]) for r in rows]), np.array([r[1] == "1" for r in rows])


def balanced_error(z: np.ndarray, fake: np.ndarray, t: float) -> float:
    fa = float((z[~fake] > t).mean())  # real called fake
    miss = float((z[fake] <= t).mean())  # fake called real
    return 100 * (fa + miss) / 2


def threshold_jan(run: str) -> dict:
    itw, ind, (cz, cf) = load(run, "itw"), load(run, "indian"), load(run, "clean_en")
    if cf.any():
        raise SystemExit("clean_en must hold real clips only")
    # clean English has no fakes of its own: pair its real clips with the In-the-Wild fakes
    cz, cf = np.concatenate([cz, itw[0][itw[1]]]), np.r_[cf, itw[1][itw[1]]]
    grid = np.arange(-10, 20.001, 0.25)
    cost = [sum(balanced_error(*s, t) for s in (itw, ind, (cz, cf))) / 3 for t in grid]
    t = float(grid[int(np.argmin(cost))])
    return {"threshold_logit": t,
            "rule": "jan: minimise the mean of balanced error on In-the-Wild, the Indian test and "
                    "clean English (Hi-Fi TTS real, In-the-Wild fakes), 0.25 grid",
            "itw_balanced_error_pct": round(balanced_error(*itw, t), 2),
            "indian_balanced_error_pct": round(balanced_error(*ind, t), 2),
            "clean_en_called_real_pct": round(100 * float((cz[~cf] <= t).mean()), 2)}  # fmt: skip


def threshold(run: str) -> dict:
    itw, ind = load(run, "itw"), load(run, "indian")
    grid = np.arange(-10, 20.001, 0.25)
    cost = [(balanced_error(*itw, t) + balanced_error(*ind, t)) / 2 for t in grid]
    t = float(grid[int(np.argmin(cost))])  # first minimum on the grid
    return {"threshold_logit": t,
            "rule": "minimise the mean of balanced error on In-the-Wild and the Indian test "
                    "(both held out), 0.25 grid; fixed before scoring any Podonos clip",
            "itw_balanced_error_pct": round(balanced_error(*itw, t), 2),
            "indian_balanced_error_pct": round(balanced_error(*ind, t), 2)}  # fmt: skip


def proxy_called_real(run: str, t: float) -> float:
    z = []
    for d in ("podonos_real_proxy", "podonos_real_proxy_nb", "podonos_real_proxy_wb"):
        rows = (RUNS / run / d / "scores.tsv").read_text().splitlines()[1:]
        z += [float(r.split("\t")[3]) for r in rows]
    return round(100 * float((np.array(z) <= t).mean()), 2)


def short_error(run: str, t: float) -> float:
    """Clips are matched by set, reader/speaker and file name; every listed clip must be scored."""
    z = {}
    for s in ("clean_en", "itw"):
        for ln in (RUNS / run / s / "scores.tsv").read_text().splitlines()[1:]:
            i, fake, g, logit = ln.split("\t")
            z[(s, g, i)] = (float(logit), fake == "1")
    keys = [tuple(ln.split("\t")[:3]) for ln in
            (RUNS / "short_clips.tsv").read_text().splitlines()[1:]]  # fmt: skip
    zs, fs = zip(*(z[k] for k in keys), strict=True)
    return balanced_error(np.array(zs), np.array(fs), t)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("cmd", choices=("threshold", "compare"))
    ap.add_argument("--run")
    ap.add_argument("--old", default="v1")
    ap.add_argument("--new", default="v2")
    ap.add_argument("--rule", choices=("dec", "jan"), default="dec")
    ap.add_argument("--short", action="store_true", help="compare: add the short-clip condition")
    ap.add_argument("--check", action="store_true", help="recompute only; write nothing")
    a = ap.parse_args()
    tname = "threshold_jan.json" if a.rule == "jan" else "threshold.json"
    if a.cmd == "threshold":
        res = threshold_jan(a.run) if a.rule == "jan" else threshold(a.run)
        print(json.dumps(res, indent=1))
        out = RUNS / a.run / tname
        if not a.check:
            if out.exists():
                raise SystemExit(f"{out} exists: a threshold is fixed once and never re-chosen")
            out.write_text(json.dumps(res, indent=1))
        return
    m = {}
    for run in (a.old, a.new):
        th = json.loads((RUNS / run / tname).read_text())
        t = th["threshold_logit"]
        m[run] = {"threshold": t, "itw_be": balanced_error(*load(run, "itw"), t),
                  "indian_be": balanced_error(*load(run, "indian"), t),
                  "proxy_called_real": proxy_called_real(run, t)}  # fmt: skip
    o, n = m[a.old], m[a.new]
    checks = {"itw_lower": n["itw_be"] < o["itw_be"],
              "indian_within_0.5": n["indian_be"] <= o["indian_be"] + 0.5,
              "proxy_at_least": n["proxy_called_real"] >= o["proxy_called_real"]}  # fmt: skip
    if a.short:
        for run in (a.old, a.new):
            m[run]["short_be"] = short_error(run, m[run]["threshold"])
        checks["short_lower"] = n["short_be"] < o["short_be"]
    res = {"metrics": m, "checks": checks, "submit": a.new if all(checks.values()) else a.old}
    print(json.dumps(res, indent=1))
    if not a.check:
        suffix = "_jan" if a.rule == "jan" else ""
        (RUNS / f"decision_{a.old}_vs_{a.new}{suffix}.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
