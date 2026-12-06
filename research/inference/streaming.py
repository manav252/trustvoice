"""Live (streaming) analysis with the same decision rule as file analysis.

Audio arrives in chunks of any size. Every time a full 4.04 s window is available (hop 2 s)
it is scored, and the running result is recomputed: **mean of the last 5 window scores**
(about 12 s of audio) -> calibrated LLR -> three-way vote -> verdict. Files use the median of
all windows instead. The recent mean was chosen in ``docs/fusion_spec.md`` §5: on constructed
20 s streams it ties with the running median on recordings that are entirely real or entirely
synthetic, but catches a cloned voice taking over mid-call far more often (67.5 % vs 10.0 %
of switch streams with the app's calibration band), because it forgets the genuine start.
At ``finish`` the same leftover-tail window as ``analysis_windows`` is added (or, for a clip
shorter than one window, the whole clip is scored once), so the live windows equal the file
windows, and the final live verdict equals ``summarize(file windows, recent=5)`` (checked in
tests at 16 kHz). For recordings of up to 5 windows that is the mean of all windows.

Input at another sample rate is buffered at that rate and each window is resampled to 16 kHz
on its own; this is listed in ``processing`` and can differ slightly from resampling a whole
file at once.

The wideband/narrowband calibration choice is made like file analysis (median high-band
level of the windows so far), so it can switch while audio arrives.

The forgetting-factor accumulator proposed in ``docs/fusion_spec.md`` §5 was compared and did
not beat the plain recent mean.

Privacy: audio is held in memory only for the current window (plus one window of tail), and
is discarded when the session ends. Nothing is written to disk.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from research.inference.analyze import HOP, SR, WIN, DetectorResult, window_high_band
from research.preprocessing.segmentation import StreamingWindower
from research.preprocessing.transforms import resample

LIVE_RECENT_WINDOWS = 5  # live score: mean of the last 5 windows (fusion_spec §5)
LIVE_AGGREGATION = f"mean of the last {LIVE_RECENT_WINDOWS} window scores"


@dataclass
class StreamUpdate:
    final: bool
    audio_s: float  # audio received so far
    window: tuple[float, float] | None  # (start_s, end_s) of the window just scored
    window_scores: dict[str, float]
    detectors: list[DetectorResult]
    verdict: str
    n_windows: int
    channel: dict | None = None  # wideband/narrowband routing over the windows so far
    aggregation: str = LIVE_AGGREGATION

    def to_dict(self) -> dict:
        return asdict(self)


class StreamSession:
    def __init__(self, analyzer, sample_rate: int = SR, max_s: float | None = None):
        if not 8000 <= sample_rate <= 96000:
            raise ValueError(f"sample rate {sample_rate} outside 8000-96000 Hz")
        self.analyzer = analyzer
        self.sr = sample_rate
        self.max_s = max_s
        self.win_s, self.hop_s = WIN / SR, HOP / SR
        self._win = round(self.win_s * sample_rate)
        self._windower = StreamingWindower(sample_rate, self.win_s, self.hop_s, tail="drop")
        self._tail = np.zeros(0, dtype=np.float32)  # last window's worth of samples
        self._scores: dict[str, list[float]] = {}
        self._bounds: list[tuple[int, int]] = []
        self._high_band: list[float | None] = []
        self._total = 0
        self.finished = False
        self.processing = [] if sample_rate == SR else [f"resample per window:{sample_rate}->{SR}"]

    @property
    def audio_s(self) -> float:
        return self._total / self.sr

    def _to16k(self, seg: np.ndarray) -> np.ndarray:
        seg = np.asarray(seg, dtype=np.float64)
        if self.sr == SR:
            return seg
        out = resample(seg[None], self.sr, SR)[0]
        target = round(len(seg) * SR / self.sr)
        return out[:target] if len(out) >= target else np.pad(out, (0, target - len(out)))

    def _score(self, seg: np.ndarray, start: int, end: int, final: bool) -> StreamUpdate:
        seg16 = self._to16k(seg)
        scores = self.analyzer.score_segments([seg16])
        self._high_band += window_high_band([seg16])
        for name, v in scores.items():
            self._scores.setdefault(name, []).extend(v)
        self._bounds.append((start, end))
        return self._update(final, (start, end), {k: v[0] for k, v in scores.items()})

    def _update(self, final, bounds, window_scores) -> StreamUpdate:
        route = getattr(self.analyzer, "channel", None)
        channel = route(self._high_band) if route and self._high_band else None
        if self._scores:
            dets, verdict = self.analyzer.summarize(
                self._scores, channel, recent=LIVE_RECENT_WINDOWS
            )
        else:
            dets, verdict = [], "inconclusive"
        win = (round(bounds[0] / self.sr, 3), round(bounds[1] / self.sr, 3)) if bounds else None
        return StreamUpdate(final, round(self.audio_s, 3), win, window_scores, dets, verdict,
                            len(self._bounds), channel)  # fmt: skip

    def push(self, chunk: np.ndarray) -> list[StreamUpdate]:
        """Mono float audio in [-1, 1] at ``sample_rate``; returns one update per new window."""
        if self.finished:
            raise RuntimeError("session already finished")
        x = np.asarray(chunk, dtype=np.float32).reshape(-1)
        if not np.isfinite(x).all():
            raise ValueError("audio contains NaN or infinite values")
        if self.max_s is not None and (self._total + x.size) / self.sr > self.max_s:
            raise ValueError(f"stream longer than {self.max_s:g} s")
        self._total += x.size
        self._tail = np.concatenate([self._tail, x])[-self._win :]
        return [
            self._score(w.samples[0], w.start, w.end, final=False)
            for w in self._windower.push(x[None])
        ]

    def finish(self) -> StreamUpdate:
        """Score the leftover tail like ``analysis_windows`` and return the final result."""
        if self.finished:
            raise RuntimeError("session already finished")
        self.finished = True
        n = self._total
        if n == 0:
            return self._update(True, None, {})
        if not self._bounds:  # shorter than one window: score the whole clip once (tiled)
            return self._score(self._tail[-n:], 0, n, final=True)
        if self._bounds[-1][1] < n:  # leftover audio: one more window ending at the end
            return self._score(self._tail, n - self._win, n, final=True)
        return self._update(True, None, {})
