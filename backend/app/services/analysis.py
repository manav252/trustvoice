"""Analysis service: owns upload handling and wraps research.inference (no model code here).

Privacy: each request's audio is written to a private temporary directory, analysed, and the
directory is deleted in ``finally`` (also on errors). Nothing is stored or logged except
timings and the outcome.
"""

from __future__ import annotations

import logging
import shutil
import subprocess
import tempfile
import threading
import time
from dataclasses import dataclass
from pathlib import Path

from backend.app.config import Settings
from research.preprocessing.audio_io import AudioLoadError, inspect_audio

log = logging.getLogger("trustvoice.analysis")


class InputError(ValueError):
    """The client sent something we will not analyse (format, size, length, consent)."""


@dataclass
class Upload:
    filename: str
    data: bytes


class AnalysisService:
    def __init__(self, settings: Settings, analyzer=None):
        self.settings = settings
        self.analyzer = analyzer  # research.inference.analyze.FileAnalyzer, or None
        self._lock = threading.Lock()  # one CPU inference at a time
        self.ffmpeg = shutil.which("ffmpeg")

    @classmethod
    def create(cls, settings: Settings) -> AnalysisService:
        analyzer = None
        if settings.load_models:
            from research.inference.analyze import FileAnalyzer

            analyzer = FileAnalyzer(settings.detectors, threads=settings.threads)
        return cls(settings, analyzer)

    # ------------------------------------------------------------------ input handling

    def _check_upload(self, up: Upload) -> str:
        suffix = Path(up.filename or "").suffix.lower()
        if suffix not in self.settings.allowed_suffixes:
            raise InputError(
                f"unsupported file type {suffix or '(none)'}; "
                f"use one of {', '.join(self.settings.allowed_suffixes)}"
            )
        if not up.data:
            raise InputError(f"{up.filename}: empty file")
        if len(up.data) > self.settings.max_upload_mb * 1e6:
            raise InputError(f"{up.filename}: larger than {self.settings.max_upload_mb:g} MB")
        return suffix

    def _materialise(self, up: Upload, workdir: Path, stem: str) -> tuple[Path, list[str]]:
        """Write the upload; decode with ffmpeg only if libsndfile cannot read it."""
        suffix = self._check_upload(up)
        raw = workdir / f"{stem}{suffix}"
        raw.write_bytes(up.data)
        notes: list[str] = []
        try:
            info = inspect_audio(raw)
        except AudioLoadError:
            if not self.ffmpeg:
                raise InputError(
                    f"{up.filename}: cannot decode this file (install ffmpeg on the server for "
                    "m4a/webm/aac, or send WAV, FLAC, OGG or MP3)"
                ) from None
            wav = workdir / f"{stem}.ffmpeg.wav"
            p = subprocess.run(
                [self.ffmpeg, "-nostdin", "-loglevel", "error", "-y", "-i", str(raw),
                 "-c:a", "pcm_s16le", str(wav)],
                capture_output=True, text=True, timeout=60,
            )  # fmt: skip
            if p.returncode != 0:
                raise InputError(f"{up.filename}: not a readable audio file") from None
            raw, notes = wav, ["decoded with ffmpeg to 16-bit PCM WAV (original sample rate)"]
            info = inspect_audio(raw)
        if info.duration_s > self.settings.max_duration_s:
            raise InputError(
                f"{up.filename}: {info.duration_s:.0f} s is longer than the "
                f"{self.settings.max_duration_s:g} s limit"
            )
        return raw, notes

    # ------------------------------------------------------------------ analysis

    def analyze(self, audio: Upload, references: list[Upload], consent: bool) -> dict:
        if self.analyzer is None:
            raise RuntimeError("models are not loaded")
        if references and not consent:
            raise InputError(
                "the speaker check compares voices and needs consent: set consent=true to "
                "confirm you have the speaker's permission to use these recordings"
            )
        if len(references) > self.settings.max_references:
            raise InputError(f"at most {self.settings.max_references} reference clips")
        t0 = time.perf_counter()
        workdir = Path(tempfile.mkdtemp(prefix="trustvoice-"))
        try:
            path, notes = self._materialise(audio, workdir, "input")
            refs = [
                str(self._materialise(r, workdir, f"ref{i}")[0]) for i, r in enumerate(references)
            ]
            with self._lock:
                result = self.analyzer.analyze(path, refs or None).to_dict()
        except AudioLoadError as exc:
            raise InputError(str(exc).replace(str(workdir), "<upload>")) from None
        finally:
            shutil.rmtree(workdir, ignore_errors=True)
        result["path"] = audio.filename  # never expose server paths
        if result.get("speaker"):
            result["speaker"]["references"] = [r.filename for r in references]
        result["processing"] = notes + result["processing"]
        result["elapsed_s"] = round(time.perf_counter() - t0, 3)
        log.info("analysed %.1f s of audio in %.2f s: %s", result["duration_s"],
                 result["elapsed_s"], result["verdict"])  # fmt: skip
        return result
