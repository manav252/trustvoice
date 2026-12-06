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
3. Score every window with each detector (higher = more likely bona fide); the file score is
   the median window score.
4. Default detector ``aasist5`` (the ASVspoof 5 organisers' AASIST) is *calibrated*: the file
   score is mapped to a log-likelihood ratio, and votes "genuine" only above the LLR that 5 %
   of calibration spoofs exceed, "synthetic" only below the LLR that 5 % of calibration bona
   fide fall under, otherwise "inconclusive". Map and thresholds come from
   ``scripts/calibrate_fuse.py`` on ASVspoof 5 dev_calibration speakers (``PROBE``).
   The 2021 detectors (``aasist``, ``rawnet2``) vote two-way at their ASVspoof 2019 LA EER
   thresholds.
5. Verdict: all detectors vote genuine -> "likely genuine"; all synthetic -> "likely
   synthetic"; otherwise "inconclusive".
6. With reference clips of the claimed speaker: ECAPA-TDNN cosine between the mean of the
   references' normalised embeddings and the whole test clip, compared with the SV-EER
   threshold from our ASVspoof 5 Track 2 subset run.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch

from research.preprocessing.audio_io import load_audio
from research.preprocessing.segmentation import window_bounds

ROOT = Path(__file__).resolve().parents[2]
SR = 16000
WIN = 64600
HOP = 32000

PROBE = "experiments/fusion/asvspoof5_dev_probe/results.json"
# Calibrated detectors: affine score -> LLR map and decision threshold (in LLR), both fitted on
# ASVspoof 5 dev_calibration speakers by scripts/calibrate_fuse.py.
CALIBRATION_SOURCES = {"aasist5": (PROBE, "aasist5")}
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

CAVEATS = (
    "Research baseline (the ASVspoof 5 organisers' AASIST), not the TrustVoice fusion model.",
    "On held-out ASVspoof 5 dev speakers it called 5.2% of spoofs 'likely genuine' and 75.7% "
    "'likely synthetic'; only 8.7% of genuine speech was called 'likely genuine' (87.5% "
    "inconclusive). 'Inconclusive' is the expected result for most real voices.",
    "It never saw codecs or phone audio in training. On simulated 8 kHz phone audio it called "
    "23.8% of genuine speech 'likely synthetic' (3.8% on clean audio), so treat a 'synthetic' "
    "result on a phone recording with extra caution. Generators newer than ASVspoof 5 are unseen.",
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


def load_calibration(name: str) -> Calibration:
    rel, system = CALIBRATION_SOURCES[name]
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
    file_score: float  # median of window scores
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
        for name, model in self.detectors.items():
            batch = np.stack([model.pad(np.asarray(s, dtype=np.float64)) for s in segments])
            scores = model.score_batch(torch.from_numpy(batch).float())
            out[name] = [round(float(x), 4) for x in scores]
        return out

    def summarize(self, window_scores: dict[str, list[float]]) -> tuple[list[DetectorResult], str]:
        """Per-detector file results (median of window scores) and the overall verdict."""
        results = []
        for name, scores in window_scores.items():
            thr, src = self.thresholds[name]
            med = float(np.median(scores))
            cal = self.calibrations.get(name)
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
        results, verdict = self.summarize(self.score_segments([wav[s:e] for s, e in bounds]))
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
        )
