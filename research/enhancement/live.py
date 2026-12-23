"""Real-time noise reduction: audio goes in block by block, cleaned audio comes out at once.

- ``BandpassStream``: Butterworth band-pass. Removes only what lies outside the band; noise at the
  same frequencies as speech stays. Any sample rate, no waiting time beyond the block.
- ``GtcrnStream``: GTCRN (Rong et al., ICASSP 2024; code and weights MIT), a 0.5 MB causal network
  trained for speech enhancement on DNS3. 16 kHz only, 32 ms delay, onnxruntime on one CPU thread.

Needs only numpy, scipy and onnxruntime: no torch.

    stream = GtcrnStream()
    for block in microphone:          # mono float32, any block length
        play(stream.push(block))      # may return fewer samples until enough have arrived
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.signal import butter, sosfilt

from research.paths import data_root

GTCRN_COMMIT = "502ebfab64da7c4a9af78dcb9c6ceef1ebb01c73"
GTCRN_URL = (
    f"https://raw.githubusercontent.com/Xiaobin-Rong/gtcrn/{GTCRN_COMMIT}"
    "/stream/onnx_models/gtcrn_simple.onnx"
)
GTCRN_SHA256 = "b4718df6228e7bdf1a8a435cf98f838636eb2fd331acabf86ba87c5192ebcb87"


def gtcrn_path() -> Path:
    return data_root() / "models" / "gtcrn" / "gtcrn_simple.onnx"


class BandpassStream:
    delay = 0  # samples by which the output lags the input

    def __init__(self, sr: int, low_hz: float = 300, high_hz: float = 3400, order: int = 4):
        if not 0 < low_hz < high_hz < sr / 2:
            raise ValueError(f"band {low_hz}-{high_hz} Hz does not fit audio at {sr} Hz")
        self.sr = sr
        self.sos = butter(order, (low_hz, high_hz), "bandpass", fs=sr, output="sos")
        self.reset()

    def reset(self) -> None:
        self._state = np.zeros((len(self.sos), 2))

    def push(self, x: np.ndarray) -> np.ndarray:
        if len(x) == 0:
            return np.zeros(0, np.float32)
        y, self._state = sosfilt(self.sos, x, zi=self._state)
        return y.astype(np.float32)


class GtcrnStream:
    sr = 16000
    hop = 256
    delay = 256  # plus up to one hop until a block is full: 32 ms in total

    def __init__(self, atten_lim_db: float | None = None, path: Path | None = None):
        import onnxruntime

        path = Path(path or gtcrn_path())
        if not path.exists():
            raise FileNotFoundError(f"{path}: run scripts/fetch_gtcrn.py first")
        opt = onnxruntime.SessionOptions()
        opt.intra_op_num_threads = opt.inter_op_num_threads = 1
        self._net = onnxruntime.InferenceSession(str(path), opt, ["CPUExecutionProvider"])
        self._window = np.sqrt(0.5 - 0.5 * np.cos(2 * np.pi * np.arange(512) / 512)).astype("f4")
        self._keep = 10 ** (-atten_lim_db / 20) if atten_lim_db else 0.0  # share of the original
        self.reset()

    def reset(self) -> None:
        self._waiting = np.zeros(0, np.float32)
        self._last = np.zeros(self.hop, np.float32)
        self._tail = np.zeros(self.hop, np.float32)
        self._cache = {
            "conv_cache": np.zeros((2, 1, 16, 16, 33), np.float32),
            "tra_cache": np.zeros((2, 3, 1, 1, 16), np.float32),
            "inter_cache": np.zeros((2, 1, 33, 16), np.float32),
        }

    def push(self, x: np.ndarray) -> np.ndarray:
        self._waiting = np.concatenate([self._waiting, np.asarray(x, np.float32)])
        n = len(self._waiting) // self.hop
        out = [self._frame(self._waiting[i * self.hop : (i + 1) * self.hop]) for i in range(n)]
        self._waiting = self._waiting[n * self.hop :]
        return np.concatenate(out) if out else np.zeros(0, np.float32)

    def _frame(self, new: np.ndarray) -> np.ndarray:
        s = np.fft.rfft(np.concatenate([self._last, new]) * self._window)
        mix = np.stack([s.real, s.imag], -1).astype(np.float32)[None, :, None]
        enh, *cache = self._net.run(None, {"mix": mix, **self._cache})
        self._cache = dict(zip(self._cache, cache, strict=True))
        e = enh[0, :, 0]
        y = (np.fft.irfft(e[:, 0] + 1j * e[:, 1]) * self._window).astype(np.float32)
        out = self._tail + y[: self.hop]
        if self._keep:
            out = (1 - self._keep) * out + self._keep * self._last
        self._tail, self._last = y[self.hop :], new.copy()
        return out.astype(np.float32)


def run_all(stream, x: np.ndarray) -> np.ndarray:
    """A whole recording through a stream, with the stream's delay removed."""
    stream.reset()
    hop = getattr(stream, "hop", 1)
    pad = stream.delay + (-len(x)) % hop
    return stream.push(np.concatenate([x, np.zeros(pad, np.float32)]))[stream.delay :][: len(x)]
