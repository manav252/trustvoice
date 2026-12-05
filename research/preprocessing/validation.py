"""Audio validation: turn quality measurements into explicit, typed issues.

Validation never alters audio. Errors mean the audio must not be scored (the system should
return *inconclusive*); warnings are recorded and can condition confidence later.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from research.preprocessing.quality import QualityReport, analyze_quality


@dataclass(frozen=True, slots=True)
class ValidationPolicy:
    expected_sample_rate: int | None = 16000
    min_duration_s: float = 0.5
    max_duration_s: float | None = 600.0
    silent_rms_dbfs: float = -60.0  # whole-signal RMS below this => silent
    max_silence_ratio: float = 0.9  # warn above
    max_clipped_ratio: float = 0.001  # warn above 0.1% clipped samples
    max_clip_run: int = 16  # error-free but warn on long flat-topped runs
    allow_multichannel: bool = False


@dataclass(frozen=True, slots=True)
class Issue:
    code: str
    severity: str  # "error" | "warning"
    message: str


@dataclass(frozen=True, slots=True)
class ValidationReport:
    quality: QualityReport
    issues: tuple[Issue, ...] = field(default_factory=tuple)

    @property
    def ok(self) -> bool:
        return not any(i.severity == "error" for i in self.issues)

    def codes(self) -> set[str]:
        return {i.code for i in self.issues}


def validate_audio(
    wav: np.ndarray, sr: int, policy: ValidationPolicy | None = None
) -> ValidationReport:
    p = policy or ValidationPolicy()
    q = analyze_quality(wav, sr)
    issues: list[Issue] = []

    def add(code: str, sev: str, msg: str) -> None:
        issues.append(Issue(code, sev, msg))

    if wav.ndim != 2 or wav.shape[-1] == 0:
        add("empty", "error", "no samples")
        return ValidationReport(q, tuple(issues))
    if q.non_finite:
        add("non_finite", "error", f"{q.non_finite} NaN/inf samples")
    if p.expected_sample_rate is not None and sr != p.expected_sample_rate:
        add("sample_rate", "error", f"{sr} Hz != expected {p.expected_sample_rate} Hz")
    if q.channels > 1 and not p.allow_multichannel:
        add("multichannel", "error", f"{q.channels} channels; down-mix explicitly first")
    if q.duration_s < p.min_duration_s:
        add("too_short", "error", f"{q.duration_s:.3f}s < {p.min_duration_s}s")
    if p.max_duration_s is not None and q.duration_s > p.max_duration_s:
        add("too_long", "warning", f"{q.duration_s:.1f}s > {p.max_duration_s}s; segment it")
    if q.rms_dbfs < p.silent_rms_dbfs:
        add("silent", "error", f"RMS {q.rms_dbfs:.1f} dBFS < {p.silent_rms_dbfs} dBFS")
    elif q.silence_ratio > p.max_silence_ratio:
        add("mostly_silent", "warning", f"{q.silence_ratio:.0%} of frames are silent")
    if q.clipped_ratio > p.max_clipped_ratio or q.longest_clip_run > p.max_clip_run:
        add(
            "clipping",
            "warning",
            f"{q.clipped_ratio:.2%} clipped samples, longest run {q.longest_clip_run}",
        )
    return ValidationReport(q, tuple(issues))
