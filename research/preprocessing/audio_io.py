"""Audio loading and inspection.

Uses soundfile (libsndfile): WAV, FLAC, OGG/Vorbis, OGG/Opus (libsndfile >= 1.0.29), AIFF, etc.
``torchaudio.load`` is deliberately not used (it requires TorchCodec in torchaudio >= 2.9).

Conventions
- Waveforms are ``float32`` numpy arrays shaped ``[channels, samples]``, values nominally in
  [-1, 1]. Shape is always 2-D, even for mono.
- Loading applies **no** normalisation, trimming, DC removal or dithering. Optional mono
  down-mix and resampling happen only when requested, and the original properties are kept in
  :class:`AudioInfo` so nothing about the source is lost.
"""

from __future__ import annotations

import struct
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soundfile as sf

from research.preprocessing.transforms import resample, to_mono


class AudioLoadError(RuntimeError):
    """The file is missing, unreadable, corrupt or contains no samples."""


@dataclass(frozen=True, slots=True)
class AudioInfo:
    """Properties of the file on disk (before any processing)."""

    path: str
    sample_rate: int
    channels: int
    frames: int
    format: str  # e.g. "FLAC", "WAV"
    subtype: str  # e.g. "PCM_16", "FLOAT"

    @property
    def duration_s(self) -> float:
        return self.frames / self.sample_rate if self.sample_rate else 0.0


@dataclass(frozen=True, slots=True)
class AudioData:
    waveform: np.ndarray  # float32 [channels, samples], after requested processing
    sample_rate: int  # rate of ``waveform``
    original: AudioInfo  # the file as stored
    processing: tuple[str, ...]  # ordered log of what was applied, e.g. ("mono:mean", ...)

    @property
    def num_samples(self) -> int:
        return int(self.waveform.shape[-1])

    @property
    def duration_s(self) -> float:
        return self.num_samples / self.sample_rate


def wav_truncation(path: str | Path) -> tuple[int, int] | None:
    """For RIFF/WAVE files, return ``(declared_data_bytes, available_data_bytes)`` if the data
    chunk is shorter than its header declares, else ``None``.

    Needed because libsndfile silently clamps the frame count of a truncated WAV and decodes
    the remainder without error. Non-WAV files return ``None`` (FLAC truncation is reported by
    the decoder itself). Streaming placeholders (size 0 or 0xFFFFFFFF) are not flagged.
    """
    path = Path(path)
    size = path.stat().st_size
    with open(path, "rb") as fh:
        head = fh.read(12)
        if len(head) < 12 or head[:4] != b"RIFF" or head[8:12] != b"WAVE":
            return None
        pos = 12
        while pos + 8 <= size:
            fh.seek(pos)
            cid, csize = struct.unpack("<4sI", fh.read(8))
            if cid == b"data":
                available = size - (pos + 8)
                if csize in (0, 0xFFFFFFFF):
                    return None
                return (csize, available) if available < csize else None
            pos += 8 + csize + (csize & 1)
    return None


def inspect_audio(path: str | Path) -> AudioInfo:
    """Read the header only. Raises :class:`AudioLoadError` for missing/corrupt files."""
    path = Path(path)
    if not path.is_file():
        raise AudioLoadError(f"file not found: {path}")
    try:
        info = sf.info(str(path))
    except (sf.LibsndfileError, RuntimeError) as exc:
        raise AudioLoadError(f"cannot read audio header of {path}: {exc}") from exc
    return AudioInfo(
        path=str(path),
        sample_rate=int(info.samplerate),
        channels=int(info.channels),
        frames=int(info.frames),
        format=str(info.format),
        subtype=str(info.subtype),
    )


def load_audio(
    path: str | Path,
    *,
    target_sr: int | None = None,
    mono: bool = False,
    mono_method: str = "mean",
    strict: bool = True,
) -> AudioData:
    """Load an audio file.

    Args:
        target_sr: resample to this rate if given and different from the file's rate.
        mono: down-mix to one channel (``mono_method`` "mean" or "first").
        strict: raise on truncated WAV files (default). With ``strict=False`` the readable
            part is returned and ``"truncated"`` is recorded in ``processing``.

    Raises:
        AudioLoadError: missing/corrupt file, decode failure or zero samples.
    """
    info = inspect_audio(path)
    if info.frames == 0:
        raise AudioLoadError(f"no audio samples in {path}")
    trunc = wav_truncation(path)
    if trunc and strict:
        raise AudioLoadError(f"truncated WAV {path}: {trunc[1]} of {trunc[0]} data bytes present")
    try:
        data, sr = sf.read(str(path), dtype="float32", always_2d=True)
    except (sf.LibsndfileError, RuntimeError) as exc:
        raise AudioLoadError(f"cannot decode {path}: {exc}") from exc
    if data.size == 0:
        raise AudioLoadError(f"decoded zero samples from {path}")

    wav = np.ascontiguousarray(data.T)  # [C, T]
    steps: list[str] = ["truncated"] if trunc else []
    if mono and wav.shape[0] > 1:
        wav = to_mono(wav, method=mono_method)
        steps.append(f"mono:{mono_method}")
    if target_sr is not None and target_sr != sr:
        wav = resample(wav, sr, target_sr)
        steps.append(f"resample:{sr}->{target_sr}")
        sr = target_sr
    return AudioData(waveform=wav, sample_rate=int(sr), original=info, processing=tuple(steps))


def iter_audio_blocks(
    path: str | Path, block_frames: int, overlap_frames: int = 0
) -> Iterator[np.ndarray]:
    """Stream a long file in blocks of ``[channels, <=block_frames]`` without loading it all.

    No resampling is done here (resampling block-by-block causes edge artefacts); use
    :class:`research.preprocessing.segmentation.StreamingWindower` on already-standardised audio.
    """
    if block_frames <= 0 or not 0 <= overlap_frames < block_frames:
        raise ValueError("need block_frames > 0 and 0 <= overlap_frames < block_frames")
    inspect_audio(path)  # raises a clean error for missing/corrupt files
    try:
        for block in sf.blocks(
            str(path),
            blocksize=block_frames,
            overlap=overlap_frames,
            dtype="float32",
            always_2d=True,
        ):
            yield np.ascontiguousarray(block.T)
    except (sf.LibsndfileError, RuntimeError) as exc:
        raise AudioLoadError(f"cannot decode {path}: {exc}") from exc
