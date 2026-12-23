"""Speaker diarization with pretrained parts: nothing is trained here.

1. Speech regions: Silero VAD (MIT) at 16 kHz.
2. Windows of 1.5 s every 0.75 s inside each region, embedded with the repository's pretrained
   ECAPA-TDNN and length-normalised.
3. Average-linkage clustering of cosine distances. ``threshold`` (chosen on VoxConverse dev
   recordings, docs/DIARIZATION.md) decides the number of speakers unless the caller gives it.
   Clusters with very little speech are merged into the nearest larger one.
4. Every 10 ms of speech goes to the speaker whose centroid fits the windows covering it best.

One speaker at a time: where people talk over each other only one of them is reported.
Labels are ``SPEAKER_00``, ``SPEAKER_01``... in order of first appearance and mean nothing outside
the recording.

    from research.diarization.diarizer import Diarizer
    Diarizer()(samples, sample_rate)      # [(start_s, end_s, "SPEAKER_00"), ...]
"""

from __future__ import annotations

import threading
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from research.preprocessing.transforms import resample

SR = 16000
STEP = 160  # 10 ms


@dataclass(frozen=True)
class Settings:
    window_s: float = 1.5
    hop_s: float = 0.75
    min_window_s: float = 0.4  # shorter speech regions are labelled from their neighbours' voices
    threshold: float = 0.75  # cosine distance at which two clusters stay apart
    min_speaker_s: float = 2.0  # clusters with fewer seconds of windows are merged away
    vad_threshold: float = 0.5
    max_gap_s: float = 0.3  # same speaker again within this gap: one segment
    batch_size: int = 8  # larger batches fall out of the CPU cache: 32 was 3 times slower

    def __post_init__(self):
        if not 0 < self.hop_s <= self.window_s or not 0 < self.threshold < 2:
            raise ValueError(f"invalid diarization settings: {self}")


def windows(regions: list[tuple[int, int]], cfg: Settings) -> list[tuple[int, int]]:
    """Sample bounds of the embedding windows; the last one of a region ends at its end."""
    size, hop = round(cfg.window_s * SR), round(cfg.hop_s * SR)
    out = []
    for a, b in regions:
        if b - a <= size:
            out.append((a, b))
            continue
        starts = list(range(a, b - size + 1, hop))
        if starts[-1] + size < b:
            starts.append(b - size)
        out += [(s, s + size) for s in starts]
    return out


def cluster(
    emb: np.ndarray, weight_s: np.ndarray, cfg: Settings, num_speakers: int | None = None
) -> np.ndarray:
    """Speaker index of each length-normalised embedding."""
    from scipy.cluster.hierarchy import fcluster, linkage
    from scipy.spatial.distance import pdist

    n = len(emb)
    if n == 1 or num_speakers == 1:
        return np.zeros(n, int)
    tree = linkage(np.clip(pdist(emb, "cosine"), 0, 2), "average")
    if num_speakers:
        return fcluster(tree, min(num_speakers, n), "maxclust") - 1
    lab = fcluster(tree, cfg.threshold, "distance") - 1
    size = np.bincount(lab, weights=weight_s)
    keep = np.flatnonzero(size >= cfg.min_speaker_s)
    if keep.size == 0:
        keep = np.array([int(np.argmax(size))])
    centroids = _centroids(emb, lab)
    for k in np.setdiff1d(np.arange(size.size), keep):
        lab[lab == k] = keep[int(np.argmax(centroids[keep] @ centroids[k]))]
    return np.unique(lab, return_inverse=True)[1]


def _centroids(emb: np.ndarray, lab: np.ndarray) -> np.ndarray:
    c = np.stack([emb[lab == k].mean(0) for k in range(lab.max() + 1)])
    return c / np.maximum(np.linalg.norm(c, axis=1, keepdims=True), 1e-12)


def assign(
    n: int,
    regions: list[tuple[int, int]],
    wins: list[tuple[int, int]],
    emb: np.ndarray,
    lab: np.ndarray,
    cfg: Settings,
) -> list[tuple[float, float, str]]:
    """Frame-wise speaker choice and merging into segments."""
    frames = n // STEP + 1
    fit = emb @ _centroids(emb, lab).T
    score = np.zeros((frames, fit.shape[1]), np.float32)
    for (a, b), f in zip(wins, fit, strict=True):
        score[a // STEP : max(a // STEP + 1, b // STEP)] += f
    who = score.argmax(1)
    segs: list[list] = []
    for a, b in regions:
        f = who[a // STEP : max(a // STEP + 1, b // STEP)]
        cuts = [0, *(np.flatnonzero(np.diff(f)) + 1), len(f)]
        for i, j in zip(cuts[:-1], cuts[1:], strict=True):
            start = a if i == 0 else (a // STEP + i) * STEP
            end = b if j == len(f) else (a // STEP + j) * STEP
            if segs and segs[-1][2] == f[i] and start - segs[-1][1] <= cfg.max_gap_s * SR:
                segs[-1][1] = end
            else:
                segs.append([start, end, f[i]])
    names: dict = {}
    for s in segs:
        names.setdefault(s[2], f"SPEAKER_{len(names):02d}")
    return [(round(a / SR, 3), round(b / SR, 3), names[k]) for a, b, k in segs]


class Diarizer:
    """Loads both models once. Safe to call from several threads (one recording at a time)."""

    def __init__(self, settings: Settings | None = None, encoder=None):
        from research.models.speaker.ecapa import ECAPASpeakerEncoder

        try:
            from silero_vad import get_speech_timestamps, load_silero_vad
        except ModuleNotFoundError as exc:
            raise RuntimeError("silero-vad is not installed: see docs/DIARIZATION.md") from exc
        self.settings = settings or Settings()
        self.encoder = encoder or ECAPASpeakerEncoder()
        self._vad, self._timestamps = load_silero_vad(onnx=True), get_speech_timestamps
        self._lock = threading.Lock()

    def speech(self, x: np.ndarray) -> list[tuple[int, int]]:
        import torch

        s = self._timestamps(
            torch.from_numpy(x), self._vad, threshold=self.settings.vad_threshold, sampling_rate=SR
        )
        return [(int(r["start"]), min(int(r["end"]), len(x))) for r in s]

    def embed(self, x: np.ndarray, wins: list[tuple[int, int]]) -> np.ndarray:
        """Length-normalised embeddings; only windows of equal length share a batch."""
        import torch

        out: list = [None] * len(wins)
        order = sorted(range(len(wins)), key=lambda i: wins[i][1] - wins[i][0])
        i = 0
        while i < len(order):
            size = wins[order[i]][1] - wins[order[i]][0]
            batch = [k for k in order[i : i + self.settings.batch_size]
                     if wins[k][1] - wins[k][0] == size]  # fmt: skip
            t = torch.from_numpy(np.stack([x[wins[k][0] : wins[k][1]] for k in batch]))
            with torch.inference_mode():
                e = self.encoder.model.encode_batch(t, normalize=False)[:, 0].numpy()
            for k, v in zip(batch, e, strict=True):
                out[k] = v / max(float(np.linalg.norm(v)), 1e-12)
            i += len(batch)
        return np.stack(out)

    def analyse(self, x: np.ndarray, sr: int):
        """The slow part: ``(samples at 16 kHz, speech regions, windows, embeddings)``."""
        x = np.asarray(x, dtype=np.float32)
        if x.ndim != 1:
            raise ValueError(f"expected mono samples, got shape {x.shape}")
        x = np.ascontiguousarray(resample(x[None], sr, SR)[0])
        with self._lock:
            regions = self.speech(x)
            wins = windows(regions, self.settings)
            usable = [w for w in wins if w[1] - w[0] >= self.settings.min_window_s * SR] or wins
            return len(x), regions, usable, self.embed(x, usable) if usable else None

    def label(self, analysis, num_speakers: int | None = None) -> list[tuple[float, float, str]]:
        n, regions, wins, emb = analysis
        if not wins:
            return []
        weight = np.array([min(b - a, self.settings.hop_s * SR) / SR for a, b in wins])
        lab = cluster(emb, weight, self.settings, num_speakers)
        return assign(n, regions, wins, emb, lab, self.settings)

    def __call__(
        self, x: np.ndarray, sr: int, num_speakers: int | None = None
    ) -> list[tuple[float, float, str]]:
        if num_speakers is not None and num_speakers < 1:
            raise ValueError("num_speakers must be at least 1")
        return self.label(self.analyse(x, sr), num_speakers)


@lru_cache(maxsize=1)
def _default() -> Diarizer:
    return Diarizer()


def diarize(x: np.ndarray, sr: int) -> list[tuple[float, float, str]]:
    """Default settings, models loaded on first use (the entry point for ``enhancement.yaml``)."""
    return _default()(x, sr)
