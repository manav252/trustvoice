"""Backend settings, read from environment variables (see .env.example)."""

from __future__ import annotations

import os
from dataclasses import dataclass, field


def _env_list(name: str, default: str) -> tuple[str, ...]:
    return tuple(x.strip() for x in os.environ.get(name, default).split(",") if x.strip())


@dataclass(frozen=True)
class Settings:
    max_upload_mb: float = field(
        default_factory=lambda: float(os.environ.get("TRUSTVOICE_MAX_UPLOAD_MB", "25"))
    )
    max_duration_s: float = field(
        default_factory=lambda: float(os.environ.get("TRUSTVOICE_MAX_DURATION_S", "180"))
    )
    max_references: int = field(
        default_factory=lambda: int(os.environ.get("TRUSTVOICE_MAX_REFERENCES", "5"))
    )
    detectors: tuple[str, ...] = field(
        default_factory=lambda: _env_list("TRUSTVOICE_DETECTORS", "aasist,rawnet2")
    )
    threads: int = field(default_factory=lambda: int(os.environ.get("TRUSTVOICE_THREADS", "4")))
    # Load models at startup. Tests set this to "0" to exercise the API without weights.
    load_models: bool = field(
        default_factory=lambda: os.environ.get("TRUSTVOICE_LOAD_MODELS", "1") == "1"
    )
    allowed_suffixes: tuple[str, ...] = (".wav", ".flac", ".ogg", ".mp3", ".m4a", ".webm", ".aac")
