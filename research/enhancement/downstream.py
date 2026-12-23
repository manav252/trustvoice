"""Hand the original or the enhanced audio to the existing speaker modules, unchanged.

Verification: the repository's own path, ``FileAnalyzer.speaker_check`` (pretrained ECAPA-TDNN,
cosine against the mean of the reference embeddings, threshold from our ASVspoof 5 Track 2 run).
It is created without the deepfake detectors: enhanced audio must not be fed to those, since they
were calibrated on unprocessed audio and denoising changes the traces they look for.

Diarization: this repository has no diarization module. ``load_diarizer`` connects one by name
(setting ``diarizer``); until then the stage reports "not_connected" and nothing is made up.
"""

from __future__ import annotations

import importlib
from collections.abc import Callable
from typing import NamedTuple

import numpy as np

from research.preprocessing.transforms import resample

VERIFICATION_SR = 16000


class Segment(NamedTuple):
    start_s: float
    end_s: float
    speaker: str


Diarizer = Callable[[np.ndarray, int], list[Segment]]


def load_diarizer(spec: str | None) -> Diarizer | None:
    """ "package.module:callable" -> the callable; None stays None."""
    if spec is None:
        return None
    module, _, attr = spec.partition(":")
    if not attr:
        raise ValueError(f"diarizer must look like 'package.module:callable', not {spec!r}")
    fn = getattr(importlib.import_module(module), attr)
    if not callable(fn):
        raise TypeError(f"{spec} is not callable")
    return fn


def diarize(fn: Diarizer | None, x: np.ndarray, sr: int) -> dict:
    if fn is None:
        return {
            "status": "not_connected",
            "reason": "no diarization module in this repository; set 'diarizer'",
        }
    dur, segs = len(x) / sr, []
    for start, end, speaker in fn(x, sr):
        s = Segment(float(start), float(end), str(speaker))
        if not 0 <= s.start_s < s.end_s <= dur + 0.05:
            raise ValueError(f"diarizer returned {s} for {dur:.2f} s of audio")
        segs.append(s)
    segs.sort()
    talk: dict[str, float] = {}
    for s in segs:
        talk[s.speaker] = round(talk.get(s.speaker, 0.0) + s.end_s - s.start_s, 3)
    return {
        "status": "ok",
        "n_speakers": len(talk),
        "talk_time_s": talk,
        "segments": [s._asdict() for s in segs],
    }


class Verifier:
    """Thin wrapper over the existing speaker check. Loads ECAPA on first use."""

    def __init__(self, threads: int | None = None):
        import torch

        from research.inference.analyze import FileAnalyzer

        self.analyzer = FileAnalyzer(detectors=(), threads=threads or torch.get_num_threads())

    @staticmethod
    def to_input(x: np.ndarray, sr: int) -> np.ndarray:
        """Same conversion as the existing loader: 16 kHz mono."""
        return resample(np.asarray(x, np.float32)[None], sr, VERIFICATION_SR)[0]

    def verify(self, x: np.ndarray, sr: int, references: list[str]) -> dict:
        r = self.analyzer.speaker_check(self.to_input(x, sr), [str(p) for p in references])
        return {
            "cosine": r.cosine,
            "threshold": round(r.threshold, 4),
            "match": bool(r.match),
            "threshold_source": r.threshold_source,
        }

    def embed(self, x: np.ndarray, sr: int) -> np.ndarray:
        from research.models.speaker.ecapa import ECAPASpeakerEncoder

        if self.analyzer._encoder is None:
            self.analyzer._encoder = ECAPASpeakerEncoder()
        return self.analyzer._encoder.embed(self.to_input(x, sr), VERIFICATION_SR)


def speaker_preservation(
    verifier: Verifier, original: np.ndarray, enhanced: np.ndarray, sr: int
) -> dict:
    """Cosine between the ECAPA embeddings of the same recording before and after enhancement."""
    from research.models.speaker.ecapa import cosine

    c = float(cosine(verifier.embed(original, sr), verifier.embed(enhanced, sr)))
    return {
        "cosine_original_vs_enhanced": round(c, 4),
        "model": "speechbrain/spkrec-ecapa-voxceleb",
        "note": "Same words in both, and noise in the original also moves its embedding: a high "
        "value does not prove the voice is unchanged, a low one does not prove damage. Whether "
        "speakers are still told apart needs labelled trials (scripts/enhancement_eval.py).",
    }
