"""Segmentation into fixed-length, optionally overlapping windows (offline and streaming).

Both paths produce identical windows for the same input, so research evaluation and the
real-time pipeline see the same segments. A window is described by its start/end sample
index in the original stream, so per-window predictions can be aligned in time.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np

TAIL_POLICIES = ("drop", "pad", "keep")


@dataclass(frozen=True, slots=True)
class Window:
    index: int
    start: int  # sample index in the stream (inclusive)
    end: int  # exclusive; for padded windows this is the real-data end
    samples: np.ndarray  # [C, win]; for "keep" the last window may be shorter
    padded: int  # number of zero samples appended

    def start_s(self, sr: int) -> float:
        return self.start / sr


def _validate(win: int, hop: int, tail: str) -> None:
    if win <= 0 or hop <= 0:
        raise ValueError("window and hop must be positive")
    if hop > win:
        raise ValueError("hop > window would skip samples")
    if tail not in TAIL_POLICIES:
        raise ValueError(f"tail must be one of {TAIL_POLICIES}")


def window_bounds(n: int, win: int, hop: int, tail: str = "pad") -> list[tuple[int, int]]:
    """(start, end) of every window for a signal of ``n`` samples.

    tail policy for the final partial window (and for signals shorter than ``win``):
      "drop": discard it; "pad": zero-pad to ``win``; "keep": return it shorter.
    A partial window is only emitted if it contains samples not covered by a previous window.
    """
    _validate(win, hop, tail)
    bounds: list[tuple[int, int]] = []
    start = 0
    while start + win <= n:
        bounds.append((start, start + win))
        start += hop
    covered = bounds[-1][1] if bounds else 0
    if tail != "drop" and covered < n:
        start = bounds[-1][0] + hop if bounds else 0
        bounds.append((start, n))
    return bounds


def segment(
    wav: np.ndarray, sr: int, win_s: float, hop_s: float, tail: str = "pad"
) -> list[Window]:
    """Offline segmentation of ``[C, T]`` audio into windows of ``win_s`` seconds."""
    if wav.ndim != 2:
        raise ValueError(f"expected [channels, samples], got {wav.shape}")
    win, hop = round(win_s * sr), round(hop_s * sr)
    out = []
    for i, (s, e) in enumerate(window_bounds(wav.shape[1], win, hop, tail)):
        chunk = wav[:, s:e]
        pad = 0
        if tail == "pad" and chunk.shape[1] < win:
            pad = win - chunk.shape[1]
            chunk = np.pad(chunk, ((0, 0), (0, pad)))
        out.append(Window(i, s, e, chunk, pad))
    return out


class StreamingWindower:
    """Incremental windowing for live audio.

    Push arbitrary-sized chunks with :meth:`push`; complete windows are yielded as soon as
    they are available. Call :meth:`flush` at end of stream to apply the tail policy.
    Memory is bounded by one window plus one chunk.
    """

    def __init__(self, sr: int, win_s: float, hop_s: float, channels: int = 1, tail="pad"):
        self.sr, self.channels, self.tail = sr, channels, tail
        self.win, self.hop = round(win_s * sr), round(hop_s * sr)
        _validate(self.win, self.hop, tail)
        self._buf = np.zeros((channels, 0), dtype=np.float32)
        self._buf_start = 0  # stream index of _buf[:, 0]
        self._next_start = 0  # stream index of the next window start
        self._total = 0
        self._index = 0
        self._last_end = 0

    @property
    def samples_seen(self) -> int:
        return self._total

    def push(self, chunk: np.ndarray) -> Iterator[Window]:
        if chunk.ndim != 2 or chunk.shape[0] != self.channels:
            raise ValueError(f"expected [{self.channels}, n] chunk, got {chunk.shape}")
        self._buf = np.concatenate([self._buf, chunk.astype(np.float32, copy=False)], axis=1)
        self._total += chunk.shape[1]
        while self._next_start + self.win <= self._total:
            off = self._next_start - self._buf_start
            yield self._emit(self._buf[:, off : off + self.win].copy(), self.win, 0)
            self._next_start += self.hop
        drop = self._next_start - self._buf_start  # samples no future window needs
        if drop > 0:
            self._buf = self._buf[:, drop:]
            self._buf_start += drop

    def flush(self) -> Iterator[Window]:
        if self.tail == "drop" or self._last_end >= self._total:
            return
        off = self._next_start - self._buf_start
        chunk = self._buf[:, off:].copy()
        n = chunk.shape[1]
        pad = 0
        if self.tail == "pad":
            pad = self.win - n
            chunk = np.pad(chunk, ((0, 0), (0, pad)))
        yield self._emit(chunk, n, pad)

    def _emit(self, samples: np.ndarray, n_real: int, pad: int) -> Window:
        w = Window(self._index, self._next_start, self._next_start + n_real, samples, pad)
        self._index += 1
        self._last_end = w.end
        return w
