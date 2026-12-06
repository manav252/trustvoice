#!/usr/bin/env python
"""Calibration and fusion probe on the speaker-disjoint ASVspoof 5 dev split.

Everything is *fitted* on ``dev_calibration`` speakers and *reported* on ``dev_report``
speakers (datasets/splits/asvspoof5_dev_speaker_split_seed1234.json). Both halves contain the
same attacks (A09-A16), so these are speaker-unseen, not attack-unseen, numbers.

Track 1 (countermeasure), per system and for F1 fusions:
  logistic calibration to LLR (prior 0.5) -> official minDCF / EER / Cllr / actDCF on the
  report half, min Cllr, and error rates at the threshold fitted on the calibration half.
Track 2 (SASV) when ``--sasv-asv`` and ``--sasv-cm`` are given (fusion_spec.md C0 / C1):
  ASV only, C0 product rule log P(bona) + log P(target) from calibrated LLRs, and C1 two
  thresholds (CM, ASV) chosen on the calibration half; min a-DCF (official) and actual a-DCF
  at the calibration-half operating point, both on the report half.

    python scripts/calibrate_fuse.py --protocol-dir <ASVspoof5/protocols> \
        --cm aasist5=<scores> --cm rawnet2=<scores> --fuse aasist5+rawnet2 \
        --sasv-asv <ecapa scores.tsv> --sasv-cm aasist5=<scores> --out <results.json>
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from research.evaluation import asvspoof5_metrics as a5  # noqa: E402
from research.evaluation.bootstrap import cluster_bootstrap  # noqa: E402
from research.evaluation.calibration import LogisticFusion, cllr, min_cllr  # noqa: E402
from research.evaluation.metrics import compute_eer  # noqa: E402

SPLIT = ROOT / "datasets" / "splits" / "asvspoof5_dev_speaker_split_seed1234.json"
PARTS = ("dev_calibration", "dev_report")


def _rel(p: Path) -> str:
    try:
        return str(p.resolve().relative_to(ROOT))
    except ValueError:
        return str(p)


def read_cm(path: Path) -> dict[str, tuple[str, float]]:
    """AASIST-format score file -> {utt: (key, score)}."""
    out = {}
    for line in path.read_text().splitlines():
        utt, _attack, key, score = line.split()
        out[utt] = (key, float(score))
    return out


def track1_speakers(protocol_dir: Path) -> dict[str, str]:
    spk = {}
    for line in (protocol_dir / "ASVspoof5.dev.track_1.tsv").read_text().splitlines():
        f = line.split()
        spk[f[1]] = f[0]
    return spk


def speaker_part(split_path: Path) -> dict[str, str]:
    parts = json.loads(split_path.read_text())["parts"]
    return {s: name for name in PARTS for s in parts[name]["speakers"]}


def rates(bona: np.ndarray, spoof: np.ndarray, thr: float) -> dict[str, float]:
    return {
        "frr_percent": round(100 * float((bona < thr).mean()), 3),
        "far_percent": round(100 * float((spoof >= thr).mean()), 3),
    }


def verdict_band(cb, cs, rb, rs, rate: float = 0.05) -> dict:
    """Three-way verdict thresholds fitted on cal; outcome shares measured on report.

    ``genuine_above``: LLR exceeded by only ``rate`` of calibration spoofs.
    ``synthetic_below``: LLR undercut by only ``rate`` of calibration bona fide.
    """
    hi = float(np.quantile(cs, 1 - rate))
    lo = float(np.quantile(cb, rate))
    if lo > hi:  # a very good detector: bands would overlap, use one cut
        lo = hi = float(compute_eer(cb, cs)[1])

    def shares(x):
        return {
            "likely_genuine": round(100 * float((x >= hi).mean()), 2),
            "inconclusive": round(100 * float(((x >= lo) & (x < hi)).mean()), 2),
            "likely_synthetic": round(100 * float((x < lo).mean()), 2),
        }

    return {
        "rate": rate,
        "genuine_above_llr": round(hi, 4),
        "synthetic_below_llr": round(lo, 4),
        "report_percent_of_bonafide": shares(rb),
        "report_percent_of_spoof": shares(rs),
    }


def track1_report(cal: tuple[np.ndarray, np.ndarray], rep: tuple[np.ndarray, np.ndarray]):
    """Fit on cal ([N,K] bona, [M,K] spoof); report on rep."""
    fus = LogisticFusion().fit(*cal)
    cb, cs = fus.transform(cal[0]), fus.transform(cal[1])
    rb, rs = fus.transform(rep[0]), fus.transform(rep[1])
    _, eer_thr_cal = compute_eer(cb, cs)
    t1 = a5.track1(rb, rs)
    return {
        "calibration": fus.to_dict(),
        "n_report": {"bonafide": int(rb.size), "spoof": int(rs.size)},
        "report": {
            "min_dcf": round(t1["min_dcf"], 4),
            "eer_percent": round(100 * t1["eer"], 3),
            "cllr_bits": round(t1["cllr_bits"], 4),
            "min_cllr_bits": round(min_cllr(rb, rs), 4),
            "act_dcf": round(t1["act_dcf"], 4),
        },
        "cal_eer_threshold_llr": round(float(eer_thr_cal), 4),
        "report_at_cal_eer_threshold": rates(rb, rs, eer_thr_cal),
        "report_at_llr_0": rates(rb, rs, 0.0),
        "verdict_band": verdict_band(cb, cs, rb, rs),
    }, fus


def track1_bootstrap(rep_llr, keys, spk, reference, n_boot):
    """Speaker-level CIs for report-half minDCF / actDCF (official functions) of every system,
    and for each system's paired difference from ``reference``."""

    def stat(idx):
        y = keys[idx]
        b, s = y == "bonafide", y == "spoof"
        if not b.any() or not s.any():
            return {}
        res = {}
        for name, llr in rep_llr.items():
            t1 = a5.track1(llr[idx][b], llr[idx][s])
            res[f"{name}|min_dcf"] = t1["min_dcf"]
            res[f"{name}|act_dcf"] = t1["act_dcf"]
        for name in rep_llr:
            if name != reference:
                for m in ("min_dcf", "act_dcf"):
                    res[f"diff|{name} - {reference}|{m}"] = (
                        res[f"{name}|{m}"] - res[f"{reference}|{m}"]
                    )
        return res

    return {
        "method": f"speaker-level bootstrap, {n_boot} resamples of dev_report speakers; "
        "calibration fixed from dev_calibration",
        "n_speakers": int(np.unique(spk).size),
        "intervals": cluster_bootstrap(spk, stat, n_boot=n_boot),
    }


def a_dcf_at(trg, non, spf, accept) -> float:
    """Normalised a-DCF of given accept decisions, with the package's CostModel."""
    cm = a5._mod("a_dcf").CostModel()
    frr = 1 - accept(trg).mean()
    fa_asv = accept(non).mean()
    fa_cm = accept(spf).mean()
    cost = cm.Cmiss * cm.Ptrg * frr + cm.Cfa_asv * cm.Pnontrg * fa_asv + cm.Cfa_cm * cm.Pspf * fa_cm
    norm = min(cm.Cfa_asv * cm.Pnontrg + cm.Cfa_cm * cm.Pspf, cm.Cmiss * cm.Ptrg)
    return float(cost / norm)


def best_threshold_1d(trg, non, spf) -> float:
    grid = np.unique(np.quantile(np.concatenate([trg, non, spf]), np.linspace(0, 1, 2001)))
    costs = [a_dcf_at(trg, non, spf, lambda x, t=t: x >= t) for t in grid]
    return float(grid[int(np.argmin(costs))])


def best_threshold_2d(cal_cls) -> tuple[float, float]:
    allv = np.concatenate([v for v in cal_cls.values()])
    g_cm = np.unique(np.quantile(allv[:, 0], np.linspace(0, 1, 201)))
    g_asv = np.unique(np.quantile(allv[:, 1], np.linspace(0, 1, 201)))
    best = (np.inf, 0.0, 0.0)
    for tc in g_cm:
        for ta in g_asv:
            c = a_dcf_at(*(cal_cls[k] for k in ("target", "nontarget", "spoof")),
                         lambda x, tc=tc, ta=ta: (x[:, 0] >= tc) & (x[:, 1] >= ta))  # fmt: skip
            if c < best[0]:
                best = (c, float(tc), float(ta))
    return best[1], best[2]


def sasv_probe(asv_path, cm_name, cm_path, cm_cal_llr, spk_part, n_boot=0):
    """cm_cal_llr: LogisticFusion fitted for the CM on Track 1 dev_calibration."""
    cm_scores = read_cm(cm_path)
    rows = {p: {"target": [], "nontarget": [], "spoof": []} for p in PARTS}
    missing = 0
    for line in asv_path.read_text().splitlines():
        enr, utt, _key, cls, asv = line.split()
        if utt not in cm_scores:
            missing += 1
            continue
        part = spk_part.get(enr)
        if part is None:
            raise SystemExit(f"enrollment speaker {enr} is in neither split part")
        rows[part][cls].append((cm_scores[utt][1], float(asv), enr))
    if missing:
        raise SystemExit(f"{missing} SASV trials have no CM score in {cm_path}")
    d = {p: {k: np.array([v[:2] for v in r[k]]) for k in r} for p, r in rows.items()}
    rep_spk = {k: np.array([v[2] for v in rows["dev_report"][k]]) for k in rows["dev_report"]}
    cal, rep = d["dev_calibration"], d["dev_report"]

    asv_cal = LogisticFusion().fit(cal["target"][:, 1:], cal["nontarget"][:, 1:])

    def llrs(x):
        return np.c_[cm_cal_llr.transform(x[:, :1]), asv_cal.transform(x[:, 1:])]

    def logsig(v):
        return -np.logaddexp(0, -v)

    out = {
        "cm": cm_name,
        "n_trials": {p: {k: int(len(v)) for k, v in r.items()} for p, r in d.items()},
        "asv_calibration": asv_cal.to_dict(),
    }
    systems = {
        "asv_only": lambda x: x[:, 1],
        "c0_product_rule": lambda x: logsig(llrs(x)[:, 0]) + logsig(llrs(x)[:, 1]),
    }
    for name, f in systems.items():
        ct, cn, cs = (f(cal[k]) for k in ("target", "nontarget", "spoof"))
        rt, rn, rs = (f(rep[k]) for k in ("target", "nontarget", "spoof"))
        thr = best_threshold_1d(ct, cn, cs)
        a_dcf_rep = a_dcf_at(rt, rn, rs, lambda x, t=thr: x >= t)
        out[name] = {
            "report_min_a_dcf": round(a5.min_a_dcf(rt, rn, rs)["min_a_dcf"], 4),
            "report_a_dcf_at_cal_threshold": round(a_dcf_rep, 4),
            "cal_threshold": round(thr, 4),
            "report_spoof_accepted_percent": round(100 * float((rs >= thr).mean()), 2),
            "report_target_rejected_percent": round(100 * float((rt < thr).mean()), 2),
        }
    tc, ta = best_threshold_2d(cal)
    r = (rep["target"], rep["nontarget"], rep["spoof"])

    def acc(x):
        return (x[:, 0] >= tc) & (x[:, 1] >= ta)

    out["c1_two_thresholds"] = {
        "cal_thresholds": {"cm_raw": round(tc, 4), "asv_cosine": round(ta, 4)},
        "report_a_dcf_at_cal_thresholds": round(a_dcf_at(*r, acc), 4),
        "report_spoof_accepted_percent": round(100 * float(acc(rep["spoof"]).mean()), 2),
        "report_target_rejected_percent": round(100 * float(1 - acc(rep["target"]).mean()), 2),
        "note": "C1 has no single score, so only the actual a-DCF at the fitted thresholds",
    }
    if n_boot:
        out["bootstrap"] = sasv_bootstrap(rep, rep_spk, systems, cal, (tc, ta), n_boot)
    return out


def sasv_bootstrap(rep, rep_spk, systems, cal, c1_thr, n_boot):
    """Speaker-level CIs for the report-half a-DCFs at the calibration-fitted operating points,
    and for the paired differences C0 - ASV-only and C1 - ASV-only."""
    classes = ("target", "nontarget", "spoof")
    x = np.concatenate([rep[k] for k in classes])
    cls = np.concatenate([np.full(len(rep[k]), k) for k in classes])
    spk = np.concatenate([rep_spk[k] for k in classes])
    thr = {}
    for name, f in systems.items():
        thr[name] = best_threshold_1d(*(f(cal[k]) for k in classes))
    score = {name: f(x) for name, f in systems.items()}
    tc, ta = c1_thr

    def stat(idx):
        c = cls[idx]
        m = [c == k for k in classes]
        if not all(mm.any() for mm in m):
            return {}
        res = {}
        for name, s in score.items():
            v = s[idx]
            res[f"{name}_a_dcf"] = a_dcf_at(*(v[mm] for mm in m), lambda z, t=thr[name]: z >= t)
        xi = x[idx]
        res["c1_two_thresholds_a_dcf"] = a_dcf_at(
            *(xi[mm] for mm in m), lambda z: (z[:, 0] >= tc) & (z[:, 1] >= ta)
        )
        res["diff_c0_minus_asv_only"] = res["c0_product_rule_a_dcf"] - res["asv_only_a_dcf"]
        res["diff_c1_minus_asv_only"] = res["c1_two_thresholds_a_dcf"] - res["asv_only_a_dcf"]
        return res

    return {
        "method": f"speaker-level bootstrap, {n_boot} resamples of dev_report enrollment speakers; "
        "thresholds fixed from dev_calibration",
        "n_speakers": int(np.unique(spk).size),
        "a_dcf_at_cal_operating_points": cluster_bootstrap(spk, stat, n_boot=n_boot),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--protocol-dir", type=Path, required=True)
    ap.add_argument("--split", type=Path, default=SPLIT)
    ap.add_argument("--cm", action="append", default=[], help="name=scores.txt (Track 1 dev)")
    ap.add_argument("--fuse", action="append", default=[], help="name1+name2[+...]")
    ap.add_argument("--sasv-asv", type=Path, help="ECAPA scores.tsv (enr utt key class score)")
    ap.add_argument("--sasv-cm", help="name=scores.txt for the SASV test utterances")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--bootstrap", type=int, default=1000, help="speaker resamples (0: off)")
    args = ap.parse_args()
    t0 = time.time()

    utt_spk = track1_speakers(args.protocol_dir)
    spk_part = speaker_part(args.split)
    cms = dict(c.split("=", 1) for c in args.cm)
    scores = {n: read_cm(Path(p)) for n, p in cms.items()}

    common = set.intersection(*(set(s) for s in scores.values()))
    for n, s in scores.items():
        if set(s) != common:
            print(f"note: {n} restricted to {len(common)} common trials (had {len(s)})")
    ids = sorted(common)
    keys = np.array([scores[next(iter(scores))][u][0] for u in ids])
    for n, s in scores.items():
        if any(s[u][0] != k for u, k in zip(ids, keys, strict=True)):
            raise SystemExit(f"{n}: keys disagree with the other score files")
    part = np.array([spk_part[utt_spk[u]] for u in ids])
    mat = {n: np.array([s[u][1] for u in ids]) for n, s in scores.items()}

    def split_xy(names):
        x = np.c_[tuple(mat[n] for n in names)]
        res = []
        for p in PARTS:
            m = part == p
            res.append((x[m & (keys == "bonafide")], x[m & (keys == "spoof")]))
        return res

    results: dict = {
        "command": "python scripts/calibrate_fuse.py "
        + " ".join(a if not a.startswith("/") else "<abs>/" + Path(a).name for a in sys.argv[1:]),
        "split": _rel(args.split),
        "protocol": "ASVspoof5.dev.track_1.tsv",
        "score_files": {n: _rel(Path(p)) for n, p in cms.items()},
        "n_trials": {p: int((part == p).sum()) for p in PARTS},
        "caveat": "dev_report is speaker-unseen, not attack-unseen (same A09-A16 as calibration)",
        "official_metrics_commit": a5.ASVSPOOF5_COMMIT,
        "track1": {},
    }
    fitted = {}
    rep_llr = {}  # report-half LLR of every system, over the same report trials
    rep_mask = part == "dev_report"
    for n in cms:
        cal, rep = split_xy([n])
        results["track1"][n], fus = track1_report(cal, rep)
        rep_llr[n] = fus.transform(mat[n][rep_mask][:, None])
        results["track1"][n]["report_raw"] = {
            "eer_percent": round(100 * compute_eer(rep[0][:, 0], rep[1][:, 0])[0], 3),
            "cllr_bits_raw_as_llr": round(cllr(rep[0][:, 0], rep[1][:, 0]), 4),
        }
        fitted[n] = LogisticFusion().fit(*cal)
    for spec in args.fuse:
        names = spec.split("+")
        cal, rep = split_xy(names)
        results["track1"]["F1:" + spec], fus = track1_report(cal, rep)
        rep_llr["F1:" + spec] = fus.transform(np.c_[tuple(mat[k][rep_mask] for k in names)])
    if args.bootstrap:
        results["track1_bootstrap"] = track1_bootstrap(
            rep_llr, keys[rep_mask], np.array([utt_spk[u] for u in np.array(ids)[rep_mask]]),
            reference=next(iter(cms)), n_boot=args.bootstrap,
        )  # fmt: skip

    if args.sasv_asv and args.sasv_cm:
        name, path = args.sasv_cm.split("=", 1)
        if name not in fitted:
            raise SystemExit(f"--sasv-cm {name} needs a matching --cm for its calibration")
        results["track2_sasv"] = sasv_probe(
            args.sasv_asv, name, Path(path), fitted[name], spk_part, n_boot=args.bootstrap
        )
        results["track2_sasv"]["asv_scores"] = _rel(args.sasv_asv)
        results["track2_sasv"]["cm_scores"] = _rel(Path(path))

    results["wall_s"] = round(time.time() - t0, 1)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
