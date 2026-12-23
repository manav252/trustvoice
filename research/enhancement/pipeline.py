"""Load -> validate -> enhance -> measure -> plot -> save -> existing speaker modules.

    from research.enhancement.pipeline import Enhancer
    result = Enhancer().process("meeting.wav", method="deepfilternet")
    result.audio("enhanced")          # mono float32, for any downstream module
    result.save("out/meeting")        # the nine files

The input file is only read. ``method="none"`` passes the original on, so the same code runs the
comparison without enhancement.
"""

from __future__ import annotations

import json
import logging
import platform
import shutil
from dataclasses import dataclass, field
from datetime import UTC, datetime
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import numpy as np
import soundfile as sf

from research.enhancement import metrics, plots
from research.enhancement.config import load_config
from research.enhancement.denoise import METHODS, Denoised, make_denoiser
from research.enhancement.downstream import Verifier, diarize, load_diarizer, speaker_preservation
from research.preprocessing.audio_io import AudioInfo, AudioLoadError, inspect_audio, load_audio
from research.preprocessing.validation import ValidationPolicy, validate_audio

log = logging.getLogger("trustvoice.enhancement")

PEAK_CEILING = 0.99
PACKAGES = (
    "numpy",
    "torch",
    "torchaudio",
    "librosa",
    "deepfilternet",
    "deepfilterlib",
    "noisereduce",
    "pesq",
    "pystoi",
    "speechbrain",
)


class InvalidAudio(ValueError):
    """The recording cannot be processed; the message says why."""


@dataclass(frozen=True)
class Recording:
    path: Path
    samples: np.ndarray  # mono float32 at the file's own sample rate
    sr: int
    info: AudioInfo
    steps: tuple[str, ...]
    warnings: tuple[str, ...]


def load_recording(path: str | Path, cfg: dict) -> Recording:
    """Read and check one file. Sample rate is kept; stereo is mixed to mono in memory only."""
    path = Path(path)
    try:
        info = inspect_audio(path)
        if info.format not in cfg["allowed_formats"]:
            raise InvalidAudio(
                f"{path.name}: {info.format} is not supported; use "
                f"{' or '.join(cfg['allowed_formats'])}"
            )
        if info.duration_s > cfg["max_duration_s"]:  # before decoding, to bound memory
            raise InvalidAudio(
                f"{path.name}: {info.duration_s:.0f} s is longer than the "
                f"{cfg['max_duration_s']} s limit"
            )
        data = load_audio(path, mono=True, mono_method=cfg["mono_method"])
    except AudioLoadError as exc:
        raise InvalidAudio(str(exc)) from exc
    policy = ValidationPolicy(
        expected_sample_rate=None, min_duration_s=cfg["min_duration_s"], max_duration_s=None
    )
    report = validate_audio(data.waveform, data.sample_rate, policy)
    if not report.ok:
        errors = "; ".join(i.message for i in report.issues if i.severity == "error")
        raise InvalidAudio(f"{path.name}: {errors}")
    x, steps = data.waveform[0], list(data.processing)
    peak = float(np.abs(x).max())
    if peak > PEAK_CEILING:
        # float files may exceed full scale, and denoising can add a little overshoot; quieter
        # recordings are left alone because raising them would only hide their real level
        x = x * np.float32(PEAK_CEILING / peak)
        steps.append(f"gain:{20 * np.log10(PEAK_CEILING / peak):.2f} dB (peak to {PEAK_CEILING})")
    return Recording(
        path,
        x,
        data.sample_rate,
        data.original,
        tuple(steps),
        tuple(i.message for i in report.issues),
    )


def _versions() -> dict:
    out = {"python": platform.python_version()}
    for p in PACKAGES:
        try:
            out[p] = version(p)
        except PackageNotFoundError:
            out[p] = None
    return out


@dataclass
class Result:
    recording: Recording
    method: str
    denoised: Denoised | None  # None for method "none"
    report: dict
    config: dict = field(repr=False)

    @property
    def sr(self) -> int:
        return self.recording.sr

    def audio(self, which: str) -> np.ndarray:
        """``original`` or ``enhanced``: mono float32 at ``sr``, ready for a downstream module."""
        if which == "original" or (which == "enhanced" and self.denoised is None):
            return self.recording.samples
        if which == "enhanced":
            return self.denoised.waveform
        raise ValueError(f"which must be 'original' or 'enhanced', not {which!r}")

    def figures(self) -> dict:
        return plots.figures(
            self.audio("original"),
            self.audio("enhanced"),
            self.sr,
            self.method,
            self.config["plots"],
        )

    def write_enhanced(self, dest) -> None:
        """``dest``: a path or a binary file object."""
        sf.write(
            dest,
            self.audio("enhanced"),
            self.sr,
            format="WAV",
            subtype=self.config["output_subtype"],
        )

    def save(self, folder: str | Path, overwrite: bool = False) -> list[Path]:
        """Write the nine output files. An existing non-empty folder is refused by default."""
        folder = Path(folder)
        if folder.exists() and any(folder.iterdir()) and not overwrite:
            raise FileExistsError(f"{folder} is not empty; choose another folder or overwrite")
        folder.mkdir(parents=True, exist_ok=True)
        original, enhanced = folder / "original_audio.wav", folder / "denoised_audio.wav"
        if self.recording.path.resolve() != original.resolve():
            shutil.copyfile(self.recording.path, original)  # byte for byte, stereo included
        self.write_enhanced(enhanced)
        files = [
            original,
            enhanced,
            *plots.save(self.figures(), folder, self.config["plots"]["dpi"]),
        ]
        files.append(folder / "evaluation_metrics.json")
        files[-1].write_text(json.dumps(self.report, indent=2) + "\n")
        log.info("saved %d files to %s", len(files), folder)
        return files


class Enhancer:
    """Keeps the models loaded between recordings."""

    def __init__(self, config: dict | None = None):
        self.cfg = config or load_config()
        self.diarizer = load_diarizer(self.cfg["diarizer"])
        self._denoisers: dict = {}
        self._verifier: Verifier | None = None

    def denoiser(self, method: str):
        if method not in self._denoisers:
            self._denoisers[method] = make_denoiser(method, self.cfg)
        return self._denoisers[method]

    @property
    def verifier(self) -> Verifier:
        if self._verifier is None:
            self._verifier = Verifier(self.cfg["threads"])
        return self._verifier

    def process(
        self,
        path: str | Path,
        method: str = "deepfilternet",
        clean_reference: str | Path | None = None,
        speaker: bool = True,
    ) -> Result:
        """Enhance one file and measure the result.

        clean_reference: the noise-free recording of the same speech, sample-aligned; enables
        SI-SDR, PESQ and STOI. speaker: also compare ECAPA embeddings before and after.
        """
        if method != "none" and method not in METHODS:
            raise ValueError(f"unknown method {method!r}; use none, {', '.join(METHODS)}")
        rec = load_recording(path, self.cfg)
        den = None if method == "none" else self.denoiser(method)(rec.samples, rec.sr)
        out = rec.samples if den is None else den.waveform
        clip_gain = 1.0
        if den is not None and (peak := float(np.abs(out).max())) > PEAK_CEILING:
            clip_gain = PEAK_CEILING / peak
            out = out * np.float32(clip_gain)
            den = Denoised(
                out,
                den.method,
                den.elapsed_s,
                (*den.steps, f"gain:{20 * np.log10(clip_gain):.2f} dB (peak limit)"),
                den.settings,
            )
        report = {
            "created_utc": datetime.now(UTC).isoformat(timespec="seconds"),
            "method": method,
            "input": {
                "file": rec.path.name,
                "format": rec.info.format,
                "bit_depth": rec.info.subtype,
                "sample_rate": rec.info.sample_rate,
                "channels": rec.info.channels,
                "duration_s": round(rec.info.duration_s, 4),
                "steps": list(rec.steps),
                "warnings": list(rec.warnings),
            },
            "enhancement": None
            if den is None
            else {
                "steps": list(den.steps),
                "settings": den.settings,
                "processing_time_s": round(den.elapsed_s, 4),
                "real_time_factor": round(den.elapsed_s / (len(out) / rec.sr), 4),
            },
            "measured": {
                "original": metrics.measured(rec.samples, rec.sr),
                "enhanced": metrics.measured(out, rec.sr),
                "delay_of_enhanced_samples": metrics.lag_samples(rec.samples, out, rec.sr),
            },
            "estimated": metrics.estimated(rec.samples, out, rec.sr),
            "reference_based": self._reference(clean_reference, rec, out),
            "speaker_preservation": speaker_preservation(self.verifier, rec.samples, out, rec.sr)
            if speaker
            else None,
            "config": self.cfg,
            "versions": _versions(),
        }
        log.info("%s: %s on %.1f s of audio", rec.path.name, method, len(out) / rec.sr)
        return Result(rec, method, den, report, self.cfg)

    def _reference(self, path, rec: Recording, out: np.ndarray) -> dict:
        if path is None:
            return {"status": "no clean reference given; SI-SDR, PESQ and STOI need one"}
        ref = load_recording(path, self.cfg)
        if ref.sr != rec.sr:
            raise InvalidAudio(f"clean reference is {ref.sr} Hz, the recording {rec.sr} Hz")
        sr2 = self.cfg["metrics"]["eval_sr"]
        try:
            return {
                "status": "ok",
                "original": metrics.against_reference(ref.samples, rec.samples, rec.sr, sr2),
                "enhanced": metrics.against_reference(ref.samples, out, rec.sr, sr2),
            }
        except ValueError as exc:
            raise InvalidAudio(f"clean reference: {exc}") from exc

    def downstream(self, result: Result, which: str, references: list[str] | None = None) -> dict:
        """Run the connected diarization and the existing verification on either version."""
        x = result.audio(which)
        return {
            "input": which,
            "method": result.method if which == "enhanced" else "none",
            "diarization": diarize(self.diarizer, x, result.sr),
            "verification": self.verifier.verify(x, result.sr, references)
            if references
            else {"status": "skipped", "reason": "no reference recording of the speaker"},
        }
