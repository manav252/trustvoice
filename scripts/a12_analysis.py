#!/usr/bin/env python
"""Why does the ASVspoof 5 AASIST miss attack A12? Analysis of existing scores (no new scoring).

Uses the committed ASVspoof 5 dev 10 % subset scores of three detectors:

- ``aasist5``: organisers' AASIST trained on ASVspoof 5 (the app's detector);
- ``aasist``: AASIST trained on ASVspoof 2019 LA;
- ``rawnet2``: the ASVspoof 2021 DF RawNet2 baseline (trained on ASVspoof 2019 LA);

and the speaker-disjoint ``dev_calibration`` / ``dev_report`` split. Questions:

1. Per attack, how does each detector rank spoofs against bona fide (EER on dev_report)?
2. Is the aasist5 miss uniform over A12, or tied to a subgroup (attacker adaptation tag
   AC1-AC3, speaker gender)?
3. Is A12 separable from bona fide by trivial properties (duration, high-band level)? If so
   the miss is not about missing information in the signal.
4. Do the 2019-trained detectors catch A12, and does a fusion help? Two fusion fits:
   - ``attack-seen``: fitted on all dev_calibration trials (A12 included);
   - ``A12-held-out``: fitted on dev_calibration without A12 spoofs, so A12 is unseen by the
     fusion weights and band thresholds. Only this one says anything about generalisation.
   For each, the three-way verdict band at 5 % calibration rates, measured on dev_report per
   attack, with 95 % speaker-level bootstrap intervals for the A12 and bona fide rates.

Output: ``experiments/fusion/asvspoof5_dev_a12/results.json``.

    TRUSTVOICE_DATA_ROOT=/data python scripts/a12_analysis.py
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import calibrate_fuse as cf  # noqa: E402

from research.evaluation.bootstrap import cluster_bootstrap  # noqa: E402
from research.evaluation.calibration import LogisticFusion  # noqa: E402
from research.evaluation.metrics import compute_eer  # noqa: E402

SCORES = {
    "aasist5": "experiments/baseline/aasist_asvspoof5_pretrained/asvspoof5_dev_subset10/scores.txt",
    "aasist": "experiments/baseline/aasist_pretrained/asvspoof5_dev_subset10/scores.txt",
    "rawnet2": "experiments/baseline/rawnet2_pretrained/asvspoof5_dev_subset10/scores.txt",
}
HIGH_BAND = "experiments/fusion/asvspoof5_dev_bandwidth_routing/high_band_db.tsv"
SYSTEMS = {
    "aasist5": ["aasist5"],
    "aasist": ["aasist"],
    "rawnet2": ["rawnet2"],
    "aasist5+aasist": ["aasist5", "aasist"],
    "aasist5+rawnet2+aasist": ["aasist5", "rawnet2", "aasist"],
}
OUT = ROOT / "experiments/fusion/asvspoof5_dev_a12/results.json"
ATTACKS = ("A09", "A10", "A11", "A12", "A13", "A14", "A15", "A16")
RATE = 0.05
VETO_Q = (0, 1, 2, 3)


def eer_pct(bona: np.ndarray, spoof: np.ndarray) -> float:
    return round(100 * float(compute_eer(bona, spoof)[0]), 2)


def auc(pos: np.ndarray, neg: np.ndarray) -> float:
    """P(pos > neg) + 0.5 P(tie), by ranks."""
    x = np.concatenate([pos, neg])
    order = x.argsort(kind="mergesort")
    ranks = np.empty(x.size)
    ranks[order] = np.arange(1, x.size + 1)
    for v in np.unique(x[np.diff(np.sort(x), prepend=np.nan) == 0]):  # average tied ranks
        m = x == v
        ranks[m] = ranks[m].mean()
    return round(
        float((ranks[: pos.size].sum() - pos.size * (pos.size + 1) / 2) / (pos.size * neg.size)), 4
    )


def share(v: np.ndarray, m: np.ndarray, label: str) -> float:
    return 100 * float((v[m] == label).mean())


def band(cal_b: np.ndarray, cal_s: np.ndarray) -> tuple[float, float]:
    hi = float(np.quantile(cal_s, 1 - RATE))
    lo = float(np.quantile(cal_b, RATE))
    if lo > hi:
        lo = hi = float(compute_eer(cal_b, cal_s)[1])
    return hi, lo


def main() -> None:
    t0 = time.time()
    data = Path(os.environ.get("TRUSTVOICE_DATA_ROOT", "")) / "ASVspoof5"
    proto = data / "protocols" / "ASVspoof5.dev.track_1.tsv"
    if not proto.exists():
        raise SystemExit("set TRUSTVOICE_DATA_ROOT (needs ASVspoof5/protocols)")
    meta = {}
    for line in proto.read_text().splitlines():
        f = line.split()
        meta[f[1]] = {"speaker": f[0], "gender": f[2], "tag": f[6], "attack": f[7], "key": f[8]}
    part = cf.speaker_part(cf.SPLIT)
    cms = {n: cf.read_cm(ROOT / p) for n, p in SCORES.items()}
    utts = sorted(set.intersection(*(set(c) for c in cms.values())))
    hb = {}
    for line in (ROOT / HIGH_BAND).read_text().splitlines()[1:]:
        u, c, _ = line.split("\t")
        hb[u] = float(c)

    import soundfile as sf

    dur = {u: sf.info(data / "flac_D" / f"{u}.flac").duration for u in utts}

    att = np.array([meta[u]["attack"] for u in utts])
    is_b = att == "bonafide"
    split = np.array([part.get(meta[u]["speaker"], "") for u in utts])
    spk = np.array([meta[u]["speaker"] for u in utts])
    tag = np.array([meta[u]["tag"] for u in utts])
    gender = np.array([meta[u]["gender"] for u in utts])
    X = np.array([[cms[n][u][1] for n in SCORES] for u in utts])
    col = {n: i for i, n in enumerate(SCORES)}
    cal, rep = split == "dev_calibration", split == "dev_report"
    a12 = att == "A12"

    # 1. per-attack EER on dev_report, raw scores
    per_attack_eer = {
        n: {a: eer_pct(X[rep & is_b, col[n]], X[rep & (att == a), col[n]]) for a in ATTACKS}
        for n in SCORES
    }

    # 2. A12 subgroups (aasist5, dev_report)
    s5 = X[:, col["aasist5"]]
    subgroups = {}
    for name, key in (("attack_tag", tag), ("gender", gender)):
        groups = {}
        for g in sorted(set(key[rep & a12])):
            m = rep & a12 & (key == g)
            bm = rep & is_b if name == "attack_tag" else rep & is_b & (key == g)
            groups[g] = {
                "n": int(m.sum()),
                "eer_percent": eer_pct(s5[bm], s5[m]),
                "median_score": round(float(np.median(s5[m])), 3),
            }
        subgroups[name] = groups
    medians = {
        "bonafide": round(float(np.median(s5[rep & is_b])), 3),
        **{a: round(float(np.median(s5[rep & (att == a)])), 3) for a in ATTACKS},
    }

    # 3. trivial cues: can duration or high-band level separate A12 from bona fide?
    d = np.array([dur[u] for u in utts])
    h = np.array([hb.get(u, np.nan) for u in utts])
    cues = {}
    for cname, v in (("duration_s", d), ("high_band_db", h)):
        ok = ~np.isnan(v)
        cues[cname] = {
            "median": {
                "bonafide": round(float(np.median(v[rep & is_b & ok])), 3),
                "A12": round(float(np.median(v[rep & a12 & ok])), 3),
                "other_spoofs": round(float(np.median(v[rep & ~is_b & ~a12 & ok])), 3),
            },
            "auc_A12_vs_bonafide": auc(v[rep & a12 & ok], v[rep & is_b & ok]),
        }
    cues["note"] = "AUC 0.5 = no separation; far from 0.5 in either direction = a usable cue"

    # correlation of detector scores on A12 (do they fail on the same files?)
    corr = {
        f"{a}~{b}": round(float(np.corrcoef(X[rep & a12, col[a]], X[rep & a12, col[b]])[0, 1]), 3)
        for a, b in (("aasist5", "aasist"), ("aasist5", "rawnet2"), ("aasist", "rawnet2"))
    }

    # 4. fusion, attack-seen and A12-held-out
    fusion = {}
    for sname, members in SYSTEMS.items():
        idx = [col[m] for m in members]
        for mode in ("attack_seen", "A12_held_out"):
            train = cal & ~(a12 if mode == "A12_held_out" else np.zeros_like(a12))
            fus = LogisticFusion().fit(X[train & is_b][:, idx], X[train & ~is_b][:, idx])
            llr = fus.transform(X[:, idx])
            hi, lo = band(llr[train & is_b], llr[train & ~is_b])
            v = np.where(llr >= hi, "genuine", np.where(llr < lo, "synthetic", "inconclusive"))

            def stat(ix, v=v):
                r = ix[rep[ix]]
                b, s = r[is_b[r]], r[a12[r]]
                return {
                    "bonafide_called_synthetic_pct": share(v, b, "synthetic"),
                    "A12_detected_pct": share(v, s, "synthetic"),
                    "A12_called_genuine_pct": share(v, s, "genuine"),
                }

            per = {
                a: {
                    "detected_pct": round(share(v, rep & (att == a), "synthetic"), 2),
                    "called_genuine_pct": round(share(v, rep & (att == a), "genuine"), 2),
                    "eer_percent": eer_pct(llr[rep & is_b], llr[rep & (att == a)]),
                }
                for a in ATTACKS
            }
            sp = rep & ~is_b
            fusion.setdefault(sname, {})[mode] = {
                "weights": fus.to_dict(),
                "band": {"genuine_at_or_above": round(hi, 4), "synthetic_below": round(lo, 4)},
                "bonafide": {
                    c: round(100 * float((v[rep & is_b] == c).mean()), 2)
                    for c in ("genuine", "inconclusive", "synthetic")
                },
                "all_spoofs": {
                    c: round(100 * float((v[sp] == c).mean()), 2)
                    for c in ("genuine", "inconclusive", "synthetic")
                },
                "eer_percent_all": eer_pct(llr[rep & is_b], llr[sp]),
                "per_attack": per,
                "bootstrap": cluster_bootstrap(spk, stat, n_boot=1000),
            }
        r = fusion[sname]["A12_held_out"]
        print(
            f"{sname:24s} held-out: A12 det {r['per_attack']['A12']['detected_pct']:5.1f}% "
            f"gen {r['per_attack']['A12']['called_genuine_pct']:5.1f}% | bona->synth "
            f"{r['bonafide']['synthetic']:4.1f}% | all-spoof det {r['all_spoofs']['synthetic']}",
            flush=True,
        )

    # 5. veto: "synthetic" if aasist5 says so OR the 2019 AASIST falls below a threshold set
    # only from calibration bona fide (no spoof, so no attack, is used to place it). The total
    # bona fide budget stays at 5 %: aasist5's synthetic cut moves to (5 - q) %.
    s1 = X[:, col["aasist"]]
    hi5 = float(np.quantile(s5[cal & ~is_b], 1 - RATE))
    veto = {}
    for q in VETO_Q:
        lo5 = float(np.quantile(s5[cal & is_b], RATE - q / 100))
        cut = float(np.quantile(s1[cal & is_b], q / 100)) if q else -np.inf
        syn = (s5 < lo5) | (s1 < cut)
        gen = (s5 >= hi5) & ~syn
        v = np.where(syn, "synthetic", np.where(gen, "genuine", "inconclusive"))

        def vstat(ix, v=v):
            r = ix[rep[ix]]
            b, s, sp_ = r[is_b[r]], r[a12[r]], r[~is_b[r]]
            return {
                "bonafide_called_synthetic_pct": share(v, b, "synthetic"),
                "A12_detected_pct": share(v, s, "synthetic"),
                "spoof_detected_pct": share(v, sp_, "synthetic"),
                "spoof_called_genuine_pct": share(v, sp_, "genuine"),
            }

        veto[f"veto_{q}pct"] = {
            "aasist5_synthetic_below_raw": round(lo5, 4),
            "aasist_veto_below_raw": None if not q else round(cut, 4),
            "genuine_at_or_above_raw": round(hi5, 4),
            "calibration_bonafide_called_synthetic_pct": round(
                share(v, cal & is_b, "synthetic"), 2
            ),
            "per_attack": {
                a: {
                    "detected_pct": round(share(v, rep & (att == a), "synthetic"), 2),
                    "called_genuine_pct": round(share(v, rep & (att == a), "genuine"), 2),
                }
                for a in ATTACKS
            },
            "bootstrap": cluster_bootstrap(spk, vstat, n_boot=1000),
        }
        bs = veto[f"veto_{q}pct"]["bootstrap"]
        print(
            f"veto {q}%: " + ", ".join(f"{k} {x['value']:.2f} {x['ci95']}" for k, x in bs.items()),
            flush=True,
        )

    out = {
        "experiment": "A12 failure analysis of the ASVspoof 5 AASIST (existing scores only)",
        "scores": SCORES,
        "split": str(cf.SPLIT.relative_to(ROOT)),
        "n": {
            p: {
                "bonafide": int((split == p)[is_b].sum()),
                "A12": int((split == p)[a12].sum()),
                "spoof": int((split == p)[~is_b].sum()),
            }
            for p in cf.PARTS
        },
        "caveat": "dev_report is speaker-unseen; only the A12_held_out fusion keeps A12 unseen "
        "by the fitted weights and thresholds. 2019-trained detectors never saw any A09-A16.",
        "per_attack_eer_raw_dev_report": per_attack_eer,
        "aasist5_median_raw_score_dev_report": medians,
        "aasist5_A12_subgroups_dev_report": subgroups,
        "trivial_cues_dev_report": cues,
        "A12_score_correlation_dev_report": corr,
        "fusion": fusion,
        "veto_rule": {
            "note": "aasist5 three-way band, plus synthetic when the 2019 AASIST "
            "is below its q-th calibration bona fide percentile; "
            "total bona fide budget 5 %; "
            "q was not chosen on held-out data (exploratory)",
            **veto,
        },
        "verdict_rule": f"three-way band at {RATE:.0%} calibration error rates",
        "wall_s": round(time.time() - t0, 1),
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=2) + "\n")
    print(
        json.dumps(
            {
                k: out[k]
                for k in (
                    "per_attack_eer_raw_dev_report",
                    "aasist5_A12_subgroups_dev_report",
                    "trivial_cues_dev_report",
                    "A12_score_correlation_dev_report",
                )
            },
            indent=1,
        )
    )


if __name__ == "__main__":
    main()
