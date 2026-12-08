"""Analyse one recording with pretrained countermeasures (and an optional ECAPA speaker check).

This is a *baseline* tool for trying the current models on your own audio. It is not the
TrustVoice fusion model (see ``CAVEATS``).

Pipeline (no hidden preprocessing; every step is listed in ``processing``):
1. Load, down-mix to mono (mean) and resample to 16 kHz only if the file needs it.
2. Cut into windows of 64,600 samples (~4.04 s, the length the detectors were evaluated on),
   hop 2 s. If audio is left over, one more window is placed to end exactly at the end of the
   file (so it overlaps the previous one) instead of tiling a short leftover fragment, which
   the detectors score as fake. A clip shorter than one window gives one window, filled by
   the models' own official ``pad`` (tiling), exactly as in evaluation.
3. Set each window to one active speech level (``LEVEL_RANGE`` midpoint; upward gain capped
   below clipping, silence never amplified; listed in ``processing``) for the calibrated
   detectors, whose calibrations were fitted on level-corrected scores; the 2021 detectors get
   the window as it is. Score every window with each detector (higher = more likely bona
   fide); the file score is the median window score.
4. Default detector ``aasist5`` (the ASVspoof 5 organisers' AASIST) is *calibrated*: the file
   score is mapped to a log-likelihood ratio, and votes "genuine" only above the LLR that 5 %
   of calibration spoofs exceed, "synthetic" only below the LLR that 5 % of calibration bona
   fide fall under, otherwise "inconclusive". Map and thresholds come from
   ``scripts/calibrate_fuse.py`` on ASVspoof 5 dev_calibration speakers (``PROBE``).
   The 2021 detectors (``aasist``, ``rawnet2``) vote two-way at their ASVspoof 2019 LA EER
   thresholds.
   Phone audio shifts the scores, so each recording is routed by ``high_band_db`` (median
   over its windows): below the threshold fitted by ``scripts/bandwidth_routing.py`` on
   dev_calibration speakers it is treated as narrowband and uses the calibration fitted on
   simulated 8 kHz mu-law audio (``MULAW_PROBE``); otherwise the clean one. The choice is
   reported in ``channel``.
5. Verdict: all detectors vote genuine -> "likely genuine"; all synthetic -> "likely
   synthetic"; otherwise "inconclusive".
6. With reference clips of the claimed speaker: ECAPA-TDNN cosine between the mean of the
   references' normalised embeddings and the whole test clip, compared with the SV-EER
   threshold from our ASVspoof 5 Track 2 subset run.
"""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch

from research.inference.context import load_reference, recording_context
from research.preprocessing.audio_io import load_audio
from research.preprocessing.loudness import LevelRange, correct_level
from research.preprocessing.quality import high_band_db
from research.preprocessing.segmentation import window_bounds

ROOT = Path(__file__).resolve().parents[2]
SR = 16000
WIN = 64600
HOP = 32000

# Level correction: every scored window is set to one active speech level before the model
# (research.preprocessing.loudness), the midpoint of the dev_calibration level range. The
# detectors are not level-invariant and flagged quiet genuine speech as synthetic.
LEVEL_RANGE = "experiments/robustness/loudness/level_range.json"
PROBE = "experiments/fusion/asvspoof5_dev_level_probe/results.json"
# Calibrated detectors: affine score -> LLR map and decision threshold (in LLR), both fitted on
# ASVspoof 5 dev_calibration speakers by scripts/calibrate_fuse.py, on level-corrected scores.
CALIBRATION_SOURCES = {"aasist5": (PROBE, "aasist5")}
# Same detectors, fitted on dev_calibration after the simulated 8 kHz mu-law round trip.
MULAW_PROBE = "experiments/fusion/asvspoof5_dev_mulaw_level_probe/results.json"
NARROWBAND_CALIBRATION_SOURCES = {"aasist5": (MULAW_PROBE, "aasist5")}
ROUTING = "experiments/fusion/asvspoof5_dev_bandwidth_routing/results.json"
THRESHOLD_SOURCES = {
    "aasist": (
        "experiments/baseline/aasist_pretrained/asvspoof2019_la_eval/results.json",
        "eer_threshold",
    ),
    "rawnet2": (
        "experiments/baseline/rawnet2_pretrained/asvspoof2019_la_eval_subset10/results.json",
        "eer_threshold",
    ),
    "ecapa": (
        "experiments/baseline/ecapa_pretrained/asvspoof5_dev_sasv_subset/results.json",
        "sv_eer_threshold",
    ),
}


def _band_shares(rel: str) -> dict:
    """Report-half verdict shares (% of bona fide / spoof) of aasist5 in a calibration probe."""
    vb = json.loads((ROOT / rel).read_text())["track1"]["aasist5"]["verdict_band"]
    b, s = vb["report_percent_of_bonafide"], vb["report_percent_of_spoof"]
    return {
        "bona_genuine": b["likely_genuine"],
        "bona_inconclusive": b["inconclusive"],
        "bona_synthetic": b["likely_synthetic"],
        "spoof_genuine": s["likely_genuine"],
        "spoof_synthetic": s["likely_synthetic"],
    }


_WB, _NB = _band_shares(PROBE), _band_shares(MULAW_PROBE)
CAVEATS = (
    "Research baseline (the ASVspoof 5 organisers' AASIST), not the TrustVoice fusion model.",
    f"On held-out ASVspoof 5 dev speakers it called {_WB['spoof_genuine']:.1f}% of spoofs "
    f"'likely genuine' and {_WB['spoof_synthetic']:.1f}% 'likely synthetic'; only "
    f"{_WB['bona_genuine']:.1f}% of genuine speech was called 'likely genuine' "
    f"({_WB['bona_inconclusive']:.1f}% inconclusive). 'Inconclusive' is the expected result for "
    "most real voices.",
    "Each 4 s window is set to the same speech level before scoring; recordings that were "
    "clipped (distorted) stay distorted.",
    "It never saw codecs or phone audio in training. Phone-band recordings are detected and "
    "get a calibration fitted on simulated 8 kHz phone audio; real phone codecs other than "
    "G.711 are untested. Generators newer than ASVspoof 5 are unseen.",
    "The speaker check accepted 54% of ASVspoof 5 spoofs as the claimed speaker: a speaker "
    "match does not mean the voice is real.",
)


def load_threshold(name: str) -> tuple[float, str]:
    rel, key = THRESHOLD_SOURCES[name]
    return float(json.loads((ROOT / rel).read_text())[key]), f"{rel}:{key}"


@dataclass(frozen=True)
class Calibration:
    a: float
    b: float
    threshold_llr: float  # calibration-half EER point (reported as the detector threshold)
    genuine_above_llr: float  # only 5 % of calibration spoofs score higher
    synthetic_below_llr: float  # only 5 % of calibration bona fide score lower
    source: str

    def vote(self, llr: float) -> str:
        if llr >= self.genuine_above_llr:
            return "genuine"
        if llr < self.synthetic_below_llr:
            return "synthetic"
        return "inconclusive"

    def llr(self, score: float) -> float:
        return self.a * score + self.b

    @property
    def threshold_raw(self) -> float:
        return (self.threshold_llr - self.b) / self.a


def load_band_threshold() -> tuple[float, str]:
    """Routing threshold on ``high_band_db``: below it a recording is treated as narrowband."""
    return float(json.loads((ROOT / ROUTING).read_text())["routing"]["threshold_db"]), (
        f"{ROUTING}:routing.threshold_db"
    )


def load_level_target() -> tuple[float, str]:
    """Active speech level (dBFS) every window is set to: midpoint of the calibration range."""
    r = json.loads((ROOT / LEVEL_RANGE).read_text())
    return round((r["low_db"] + r["high_db"]) / 2, 2), f"{LEVEL_RANGE}:midpoint(low_db,high_db)"


def load_calibration(name: str, band: str = "wideband", rel: str | None = None) -> Calibration:
    """Deployed calibration of ``name`` for ``band``; ``rel`` reads another probe file instead."""
    sources = NARROWBAND_CALIBRATION_SOURCES if band == "narrowband" else CALIBRATION_SOURCES
    default_rel, system = sources[name]
    rel = rel or default_rel
    r = json.loads((ROOT / rel).read_text())["track1"][system]
    (a,), b = r["calibration"]["w"], r["calibration"]["b"]
    if a <= 0:
        raise ValueError(f"{rel}: non-positive calibration slope for {system}")
    band = r["verdict_band"]
    return Calibration(
        a,
        b,
        float(r["cal_eer_threshold_llr"]),
        float(band["genuine_above_llr"]),
        float(band["synthetic_below_llr"]),
        f"{rel}:track1.{system}",
    )


@dataclass
class DetectorResult:
    name: str
    threshold: float
    threshold_source: str
    window_scores: list[float]
    file_score: float  # median of window scores (files) or mean of the last k (live)
    above_threshold: bool  # True = looks bona fide to this detector
    file_llr: float | None = None  # calibrated log-likelihood ratio (bona fide vs spoof)
    vote: str | None = None  # genuine | synthetic | inconclusive

    def __post_init__(self):
        if self.vote is None:  # uncalibrated detector: two-way vote at its threshold
            self.vote = "genuine" if self.above_threshold else "synthetic"


@dataclass
class SpeakerResult:
    references: list[str]
    cosine: float
    threshold: float
    threshold_source: str
    match: bool


@dataclass
class Analysis:
    path: str
    duration_s: float
    original_sample_rate: int
    original_channels: int
    processing: list[str]
    windows: list[tuple[float, float]]  # (start_s, end_s) of real audio per window
    detectors: list[DetectorResult]
    verdict: str
    speaker: SpeakerResult | None = None
    caveats: list[str] = field(default_factory=lambda: list(CAVEATS))
    channel: dict | None = None  # wideband/narrowband routing: band, high_band_db, threshold
    context: dict | None = None  # trivial features vs the calibration data (not in the verdict)

    def to_dict(self) -> dict:
        return asdict(self)


def _load_16k_mono(path: str | Path) -> tuple[np.ndarray, object, list[str]]:
    a = load_audio(path, target_sr=SR, mono=True)
    return a.waveform[0].astype(np.float64), a.original, list(a.processing)


def analysis_windows(n: int, win: int = WIN, hop: int = HOP) -> list[tuple[int, int]]:
    """Full windows at ``hop``; a leftover tail gets one extra window ending at ``n``.
    Shorter than ``win`` -> a single (0, n) window, to be tiled by the model's pad()."""
    if n <= win:
        return [(0, n)]
    bounds = window_bounds(n, win, hop, tail="drop")
    if bounds[-1][1] < n:
        bounds.append((n - win, n))
    return bounds


NARROWBAND_CAVEAT = (
    "This recording has almost no energy above 4 kHz, as in phone calls, so the phone "
    f"calibration was used. On simulated phone audio it called {_NB['bona_synthetic']:.1f}% of "
    f"genuine speech 'likely synthetic' and caught only {_NB['spoof_synthetic']:.0f}% of spoofs "
    "as 'likely synthetic'; most others come out 'inconclusive'."
)


def window_high_band(segments: list[np.ndarray]) -> list[float | None]:
    """``high_band_db`` of each 16 kHz segment (None for silent or very short ones)."""
    return [high_band_db(s, SR) for s in segments]


def route_channel(values: list[float | None], threshold_db: float | None, source: str) -> dict:
    """Median of the windows' high-band values against the routing threshold. Without a
    usable value (silence) or without a threshold the recording stays wideband."""
    vals = [v for v in values if v is not None]
    med = float(np.median(vals)) if vals else None
    narrow = med is not None and threshold_db is not None and med < threshold_db
    return {
        "band": "narrowband" if narrow else "wideband",
        "high_band_db": None if med is None else round(med, 2),
        "threshold_db": threshold_db,
        "threshold_source": source,
    }


def _verdict(results: list[DetectorResult]) -> str:
    votes = {r.vote for r in results}
    if votes == {"genuine"}:
        return "likely genuine"
    if votes == {"synthetic"}:
        return "likely synthetic"
    return "inconclusive"


class FileAnalyzer:
    """Loads the models once; ``analyze`` can then be called for many files."""

    def __init__(self, detectors: tuple[str, ...] = ("aasist5",), threads: int = 4):
        torch.set_num_threads(threads)
        self.detectors = {}
        for name in detectors:
            if name in ("aasist", "aasist5"):
                from research.models.antispoofing.aasist import OfficialAASIST

                variant = "AASIST" if name == "aasist" else "AASIST-ASVspoof5"
                self.detectors[name] = OfficialAASIST(variant)
            elif name == "rawnet2":
                from research.models.antispoofing.rawnet2 import OfficialRawNet2

                self.detectors[name] = OfficialRawNet2()
            else:
                raise ValueError(f"unknown detector {name!r}")
        self.calibrations = {
            n: load_calibration(n) for n in self.detectors if n in CALIBRATION_SOURCES
        }
        self.thresholds = {n: (c.threshold_raw, c.source) for n, c in self.calibrations.items()} | {
            n: load_threshold(n) for n in self.detectors if n not in CALIBRATION_SOURCES
        }
        self.narrow_calibrations = {
            n: load_calibration(n, "narrowband")
            for n in self.detectors
            if n in NARROWBAND_CALIBRATION_SOURCES
        }
        self.band_threshold_db, self.band_threshold_source = load_band_threshold()
        self.level_target_db, self.level_source = load_level_target()
        self.reference = load_reference()
        self._encoder = None

    def _speaker(self, wav: np.ndarray, references: list[str]) -> SpeakerResult:
        from research.models.speaker import ecapa

        if self._encoder is None:
            self._encoder = ecapa.ECAPASpeakerEncoder()
        refs = [self._encoder.embed(_load_16k_mono(r)[0], SR) for r in references]
        model = ecapa.speaker_model(np.stack(refs))
        cos = float(ecapa.cosine(model, self._encoder.embed(wav, SR)))
        thr, src = load_threshold("ecapa")
        return SpeakerResult([str(r) for r in references], round(cos, 4), thr, src, cos >= thr)

    def score_segments(self, segments: list[np.ndarray]) -> dict[str, list[float]]:
        """16 kHz mono segments (each at most ``WIN`` samples; shorter ones are tiled by the
        model's official ``pad``) -> per-detector scores, one per segment."""
        out = {}
        raw = [np.asarray(s, dtype=np.float64) for s in segments]
        leveled = [self.correct_level(s) for s in raw]
        for name, model in self.detectors.items():
            # level-corrected input only where the calibration was fitted on it
            segs = leveled if name in CALIBRATION_SOURCES else raw
            batch = np.stack([model.pad(s) for s in segs])
            scores = model.score_batch(torch.from_numpy(batch).float())
            out[name] = [round(float(x), 4) for x in scores]
        return out

    def correct_level(self, segment: np.ndarray) -> np.ndarray:
        """One segment at the level the calibrations were fitted on (unchanged without a
        target, e.g. analyzers built before level correction existed)."""
        x = np.asarray(segment, dtype=np.float64)
        t = getattr(self, "level_target_db", None)
        return x if t is None else correct_level(x, LevelRange(t, t))[0]

    def level_steps(self, segments: list[np.ndarray]) -> list[str]:
        """``processing`` entry for the level correction: target and gain per window."""
        t = getattr(self, "level_target_db", None)
        if t is None or not any(n in CALIBRATION_SOURCES for n in self.detectors):
            return []
        gains = [correct_level(np.asarray(s, dtype=np.float64), LevelRange(t, t))[1].gain_db
                 for s in segments]  # fmt: skip
        return [f"level:{t:g}dBFS per window, gain dB {[round(g, 1) for g in gains]}"]

    def fingerprint(self) -> dict:
        """What exactly is being evaluated: weights, calibration files, routing threshold and
        code version. Recorded with every held-out test result (experiment_protocol §8)."""
        import hashlib
        import subprocess

        def sha(rel: str) -> str:
            return hashlib.sha256((ROOT / rel).read_bytes()).hexdigest()

        files = {PROBE, MULAW_PROBE, ROUTING, LEVEL_RANGE}
        files |= {r for r, _ in THRESHOLD_SOURCES.values()}
        try:
            commit = subprocess.run(
                ["git", "-C", str(ROOT), "rev-parse", "HEAD"],
                capture_output=True,
                text=True,
                check=True,
            ).stdout.strip()
            dirty = bool(subprocess.run(["git", "-C", str(ROOT), "status", "--porcelain",
                                         "--untracked-files=no", "--", "research", "backend"],
                                        capture_output=True, text=True).stdout.strip())  # fmt: skip
        except (OSError, subprocess.CalledProcessError):
            # no git checkout (e.g. the Docker image): the commit passed in at build time, if any
            commit, dirty = os.environ.get("TRUSTVOICE_CODE_COMMIT") or None, None
        return {
            "detectors": {n: getattr(m, "weights_sha256", None) for n, m in self.detectors.items()},
            "calibrations": {n: c.source for n, c in self.calibrations.items()},
            "narrowband_calibrations": {
                n: c.source for n, c in getattr(self, "narrow_calibrations", {}).items()
            },
            "band_threshold_db": getattr(self, "band_threshold_db", None),
            "level_target_db": getattr(self, "level_target_db", None),
            "files_sha256": {f: sha(f) for f in sorted(files) if (ROOT / f).exists()},
            "code_commit": commit,
            "code_dirty": dirty,
        }

    def channel(self, high_band: list[float | None]) -> dict:
        return route_channel(high_band, self.band_threshold_db, self.band_threshold_source)

    def summarize(
        self,
        window_scores: dict[str, list[float]],
        channel: dict | None = None,
        recent: int | None = None,
    ) -> tuple[list[DetectorResult], str]:
        """Per-detector results and the overall verdict. The detector score is the median of
        all window scores (files) or, with ``recent=k``, the mean of the last k window scores
        (live analysis, see ``streaming.LIVE_RECENT_WINDOWS``). ``channel`` from
        :meth:`channel`: narrowband recordings use the narrowband calibration where one
        exists."""
        narrow = channel is not None and channel["band"] == "narrowband"
        results = []
        for name, scores in window_scores.items():
            med = float(np.mean(scores[-recent:])) if recent else float(np.median(scores))
            cal = self.calibrations.get(name)
            if narrow and name in getattr(self, "narrow_calibrations", {}):
                cal = self.narrow_calibrations[name]
            thr, src = (cal.threshold_raw, cal.source) if cal else self.thresholds[name]
            results.append(
                DetectorResult(
                    name,
                    round(thr, 6),
                    src,
                    list(scores),
                    round(med, 4),
                    med >= thr,
                    round(cal.llr(med), 4) if cal else None,
                    cal.vote(cal.llr(med)) if cal else None,
                )
            )
        return results, _verdict(results)

    def speaker_check(self, wav: np.ndarray, references: list[str]) -> SpeakerResult:
        return self._speaker(wav, references)

    def analyze(self, path: str | Path, references: list[str] | None = None) -> Analysis:
        wav, info, steps = _load_16k_mono(path)
        bounds = analysis_windows(len(wav))
        segments = [wav[s:e] for s, e in bounds]
        channel = self.channel(window_high_band(segments))
        results, verdict = self.summarize(self.score_segments(segments), channel)
        steps = steps + self.level_steps(segments)
        caveats = list(CAVEATS) + ([NARROWBAND_CAVEAT] if channel["band"] == "narrowband" else [])
        return Analysis(
            path=str(path),
            duration_s=round(len(wav) / SR, 3),
            original_sample_rate=info.sample_rate,
            original_channels=info.channels,
            processing=steps,
            windows=[(round(s / SR, 3), round(e / SR, 3)) for s, e in bounds],
            detectors=results,
            verdict=verdict,
            speaker=self._speaker(wav, references) if references else None,
            caveats=caveats,
            channel=channel,
            context=recording_context(wav, SR, self.reference),
        )
