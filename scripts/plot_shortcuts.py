#!/usr/bin/env python
"""Figure: class-conditional distributions of trivial features, with the shortcut band.

In the style of arXiv 2612.07089 Figs. 1-2 (one panel per feature; the band where the Eq. 1 rule
says "fake" shaded). Reads ``experiments/shortcuts/<set>/{features.tsv,results.json}`` from
``scripts/shortcut_audit.py``; writes ``docs/figures/shortcuts.png``.

Colours: blue = real, orange = fake (validated colour-blind-safe pair; the paper's green/red is
not). Each class is normalised to its own total, so the two outlines compare shapes, not counts.
The x-axis shows the 1st..99th percentile of both classes together.

    python scripts/plot_shortcuts.py
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SETS = {"asvspoof5_dev_subset10": "ASVspoof 5 dev (10 %)",
        "in_the_wild_subset10": "In-the-Wild (10 %)"}  # fmt: skip
FEATURES = {
    "duration_s": ("Duration", "seconds"),
    "lufs": ("Loudness", "LUFS"),
    "sil_ratio": ("Silence ratio", "share of frames"),
    "lead_sil_s": ("Leading silence", "seconds"),
}
REAL, FAKE = "#257de0", "#f47230"
INK, INK2, GRID, BAND = "#191919", "#666666", "#e6e6e6", "#ececec"


def main() -> None:
    sets = [s for s in SETS if (ROOT / "experiments/shortcuts" / s / "results.json").exists()]
    fig, axes = plt.subplots(len(sets), len(FEATURES), figsize=(3.2 * len(FEATURES),
                             2.5 * len(sets)), squeeze=False)  # fmt: skip
    for r, s in enumerate(sets):
        d = ROOT / "experiments/shortcuts" / s
        res = json.loads((d / "results.json").read_text())["features"]
        lines = (d / "features.tsv").read_text().splitlines()
        head = lines[0].split("\t")
        rows = [dict(zip(head, ln.split("\t"), strict=True)) for ln in lines[1:]]
        bona = np.array([x["key"] == "bonafide" for x in rows])
        for c, (f, (title, unit)) in enumerate(FEATURES.items()):
            ax = axes[r][c]
            v = np.array([float(x[f]) for x in rows])
            ok = np.isfinite(v)
            lo, hi = np.percentile(v[ok], [1, 99])
            if hi <= lo:
                hi = lo + 1e-3
            bins = np.linspace(lo, hi, 41)
            band = res[f]["band"]
            if res[f]["inside"] == "spoof":
                spans = [(max(band[0], lo), min(band[1], hi))]
            else:  # rule says fake outside the band
                spans = [(lo, max(min(band[0], hi), lo)), (min(max(band[1], lo), hi), hi)]
            for a, b in spans:
                if b > a:
                    ax.axvspan(a, b, color=BAND, zorder=0, lw=0)
            for e in band:
                if lo < e < hi:
                    ax.axvline(e, color=INK2, lw=1, ls=(0, (4, 3)), zorder=1)
            for mask, col, name in ((bona, REAL, "real"), (~bona, FAKE, "fake")):
                h, _ = np.histogram(v[ok & mask], bins=bins)  # outside 1..99 % dropped
                h = h / max((ok & mask).sum(), 1)
                ax.step(bins, np.r_[h, h[-1]], where="post", color=col, lw=2, zorder=3,
                        label=name)  # fmt: skip
            eer = res[f]["in_sample_band_eer_percent"]
            paper = res[f].get("paper_eer_percent")
            sub = f"band-rule EER {eer:.1f} %" + (f" (paper {paper:.1f} %)" if paper else "")
            ax.set_title(f"{title}\n{sub}", fontsize=9, color=INK, loc="left")
            ax.set_xlabel(unit, fontsize=8, color=INK2)
            if c == 0:
                ax.set_ylabel(f"{SETS[s]}\nshare of clips", fontsize=8, color=INK2)
            ax.tick_params(labelsize=7, colors=INK2, length=0)
            ax.grid(axis="y", color=GRID, lw=0.8)
            ax.set_axisbelow(True)
            for sp in ("top", "right", "left"):
                ax.spines[sp].set_visible(False)
            ax.spines["bottom"].set_color(GRID)
    handles = [plt.Line2D([], [], color=REAL, lw=2), plt.Line2D([], [], color=FAKE, lw=2),
               plt.Rectangle((0, 0), 1, 1, color=BAND)]  # fmt: skip
    fig.legend(handles, ["real", "fake", "rule says fake"], loc="upper right", ncol=3,
               frameon=False, fontsize=8, labelcolor=INK)  # fmt: skip
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    out = ROOT / "docs/figures/shortcuts.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=200)
    print(f"wrote {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
