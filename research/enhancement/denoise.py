"""Noise reduction: DeepFilterNet3 (deep model), spectral gating (classical baseline), and the two
real-time methods of live.py (GTCRN, band-pass) applied to whole recordings.

All take and return mono float32 at the caller's sample rate, with the same number of samples
and no time shift, so segment times found on the enhanced audio are valid for the original.
None re-normalises the output level: a changed level would look like a changed recording.

DeepFilterNet (Schroeter et al.; code and weights MIT or Apache-2.0) is a 48 kHz full-band model.
Other rates are resampled to 48 kHz and back; the steps are returned in ``Denoised.steps``. For
16 kHz input the model sees nothing above 8 kHz, which it was not mainly trained for.
"""

from __future__ import annotations

import hashlib
import importlib
import logging
import sys
import threading
import time
import types
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from research.enhancement import live
from research.enhancement.config import resolve_device
from research.paths import data_root
from research.preprocessing.transforms import resample

log = logging.getLogger("trustvoice.enhancement")

DFN_NAME = "DeepFilterNet3"
DFN_URL = f"https://raw.githubusercontent.com/Rikorose/DeepFilterNet/main/models/{DFN_NAME}.zip"
DFN_ZIP_SHA256 = "49c52edc8947ae1f9bf50d81530beaf3a2c3245aeaf34b6f31ff535cd22284d2"
DFN_CKPT = "checkpoints/model_120.ckpt.best"


@dataclass(frozen=True)
class Denoised:
    waveform: np.ndarray  # mono float32, same length and rate as the input
    method: str
    elapsed_s: float  # processing time without model loading
    steps: tuple[str, ...]  # ordered log of what was applied
    settings: dict


def _check(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    if x.ndim != 1 or x.size == 0:
        raise ValueError(f"expected non-empty mono samples, got shape {x.shape}")
    if not np.isfinite(x).all():
        raise ValueError("audio contains NaN or infinite samples")
    return x


def _fit(y: np.ndarray, n: int) -> np.ndarray:
    """Resampling there and back can differ by a sample or so at the end."""
    if abs(len(y) - n) > 16:
        raise RuntimeError(f"enhanced audio has {len(y)} samples, expected {n}")
    return np.ascontiguousarray(y[:n] if len(y) >= n else np.pad(y, (0, n - len(y))), np.float32)


# ------------------------------------------------------------------------------ DeepFilterNet


def dfn_dir() -> Path:
    return data_root() / "models" / DFN_NAME


def _import_df():
    """Import DeepFilterNet 0.5.6 next to current torchaudio.

    ``df.io`` imports ``torchaudio.backend.common.AudioMetaData``, removed from torchaudio, only
    for a type annotation. A stand-in module supplies that one name; file reading in ``df.io``
    is not used here (we load audio ourselves).
    """
    try:
        importlib.import_module("torchaudio.backend.common")
    except ModuleNotFoundError:
        pkg, common = (
            types.ModuleType(n) for n in ("torchaudio.backend", "torchaudio.backend.common")
        )
        common.AudioMetaData = type("AudioMetaData", (), {})
        pkg.common = common
        sys.modules.update({pkg.__name__: pkg, common.__name__: common})
    try:
        return importlib.import_module("df.enhance"), importlib.import_module("df.config")
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            f"DeepFilterNet is not installed ({exc.name} is missing): see docs/AUDIO_ENHANCEMENT.md"
        ) from exc


class DeepFilterNetDenoiser:
    name = "deepfilternet"

    def __init__(self, cfg: dict, model_dir: Path | None = None):
        self.cfg = dict(cfg["deepfilternet"])
        self.device = resolve_device(cfg["device"])
        model_dir = Path(model_dir or dfn_dir())
        if not (model_dir / DFN_CKPT).exists():
            raise FileNotFoundError(f"{model_dir}: run scripts/fetch_deepfilternet.py first")
        self._enhance_mod, conf = _import_df()
        # init_df moves the model to a GPU whenever one exists; the device is set again below
        self.model, self.state, _ = self._enhance_mod.init_df(
            str(model_dir),
            post_filter=bool(self.cfg["post_filter"]),
            log_level="none",
            log_file=None,
        )
        conf.config.set("DEVICE", self.device, str, section="train")
        self.model = self.model.to(self.device).eval()
        if self.state.sr() != self.cfg["model_sr"]:
            raise ValueError(f"model runs at {self.state.sr()} Hz, config says {self.cfg}")
        self.weights_sha256 = hashlib.sha256((model_dir / DFN_CKPT).read_bytes()).hexdigest()
        self._lock = threading.Lock()  # the STFT state and the model's GRU state are shared

    def _run(self, x48: np.ndarray) -> np.ndarray:
        import torch

        # The GRU synchronises its CPU threads at every 10 ms frame. With several threads on a
        # busy machine that took 30 s for 3 s of audio; one thread takes about 0.03 s per second.
        before = torch.get_num_threads()
        torch.set_num_threads(int(self.cfg["cpu_threads"]))
        try:
            self.state.reset()
            y = self._enhance_mod.enhance(
                self.model,
                self.state,
                torch.from_numpy(x48)[None],
                pad=True,
                atten_lim_db=self.cfg["atten_lim_db"],
            )
        finally:
            torch.set_num_threads(before)
        return y[0].numpy()

    def _chunked(self, x: np.ndarray) -> tuple[np.ndarray, int]:
        sr = self.cfg["model_sr"]
        size, ctx = round(self.cfg["chunk_s"] * sr), round(self.cfg["context_s"] * sr)
        fade = round(0.02 * sr)
        if len(x) <= size + ctx:
            return self._run(x), 1
        out = np.zeros_like(x)
        starts = range(0, len(x), size)
        for s in starts:
            a, b = max(0, s - ctx), min(len(x), s + size + fade)
            y = self._run(np.ascontiguousarray(x[a:b]))[s - a :]
            if s:  # blend the first 20 ms with the end of the previous chunk
                k = min(fade, len(y))
                w = np.linspace(0, 1, k, dtype=np.float32)
                y[:k] = out[s : s + k] * (1 - w) + y[:k] * w
            out[s:b] = y
        return out, len(starts)

    def __call__(self, x: np.ndarray, sr: int) -> Denoised:
        x = _check(x)
        msr = self.cfg["model_sr"]
        t0 = time.perf_counter()
        steps = [f"resample:{sr}->{msr}"] if sr != msr else []
        with self._lock:
            y, n = self._chunked(np.ascontiguousarray(resample(x[None], sr, msr)[0]))
        lim = self.cfg["atten_lim_db"]
        steps.append(f"{DFN_NAME}:{n} chunk(s), limit {'none' if not lim else f'{lim:g} dB'}")
        if sr != msr:
            y = resample(y[None], msr, sr)[0]
            steps.append(f"resample:{msr}->{sr}")
        return Denoised(
            _fit(y, len(x)),
            self.name,
            time.perf_counter() - t0,
            tuple(steps),
            {
                **self.cfg,
                "device": self.device,
                "model": DFN_NAME,
                "weights_sha256": self.weights_sha256,
            },
        )


# ----------------------------------------------------------------------------- spectral gating


class SpectralGateDenoiser:
    name = "spectral_gate"

    def __init__(self, cfg: dict):
        self.cfg = dict(cfg["spectral_gate"])
        try:
            import noisereduce
        except ModuleNotFoundError as exc:
            raise RuntimeError(
                "noisereduce is not installed: see docs/AUDIO_ENHANCEMENT.md"
            ) from exc
        self._nr = noisereduce

    def __call__(self, x: np.ndarray, sr: int) -> Denoised:
        x = _check(x)
        c = self.cfg
        # the window is set in seconds, so 8, 16 and 48 kHz audio get the same time resolution
        n_fft = 2 ** round(np.log2(c["window_s"] * sr))
        kw = {
            k: c[k]
            for k in (
                "stationary",
                "prop_decrease",
                "time_constant_s",
                "freq_mask_smooth_hz",
                "time_mask_smooth_ms",
            )
        }
        # noisereduce rejects smoothing finer than one STFT bin or frame
        kw["freq_mask_smooth_hz"] = max(kw["freq_mask_smooth_hz"], int(np.ceil(sr / (n_fft / 2))))
        t0 = time.perf_counter()
        y = self._nr.reduce_noise(y=x, sr=sr, n_fft=n_fft, **kw)
        dt = time.perf_counter() - t0
        kind = "stationary" if c["stationary"] else "non-stationary"
        return Denoised(
            _fit(y, len(x)),
            self.name,
            dt,
            (f"noisereduce:{kind}, n_fft {n_fft} at {sr} Hz",),
            {**c, **kw, "n_fft": n_fft},
        )


# ------------------------------------------------------------------------- real-time methods


class BandpassDenoiser:
    name = "bandpass"

    def __init__(self, cfg: dict):
        self.cfg = dict(cfg["bandpass"])

    def __call__(self, x: np.ndarray, sr: int) -> Denoised:
        x = _check(x)
        t0 = time.perf_counter()
        y = live.run_all(live.BandpassStream(sr, **self.cfg), x)
        step = f"bandpass:{self.cfg['low_hz']:g}-{self.cfg['high_hz']:g} Hz"
        return Denoised(_fit(y, len(x)), self.name, time.perf_counter() - t0, (step,), self.cfg)


class GtcrnDenoiser:
    name = "gtcrn"

    def __init__(self, cfg: dict):
        self.cfg = dict(cfg["gtcrn"])
        self._stream = live.GtcrnStream(self.cfg["atten_lim_db"])
        self._lock = threading.Lock()

    def __call__(self, x: np.ndarray, sr: int) -> Denoised:
        x = _check(x)
        msr = live.GtcrnStream.sr
        t0 = time.perf_counter()
        with self._lock:
            y = live.run_all(self._stream, resample(x[None], sr, msr)[0])
        lim = self.cfg["atten_lim_db"]
        steps = [f"gtcrn:limit {'none' if not lim else f'{lim:g} dB'}"]
        if sr != msr:
            y = resample(y[None], msr, sr)[0]
            steps = [f"resample:{sr}->{msr}", *steps, f"resample:{msr}->{sr}"]
        return Denoised(
            _fit(y, len(x)),
            self.name,
            time.perf_counter() - t0,
            tuple(steps),
            {**self.cfg, "weights_sha256": live.GTCRN_SHA256},
        )


METHODS = {
    "deepfilternet": DeepFilterNetDenoiser,
    "spectral_gate": SpectralGateDenoiser,
    "gtcrn": GtcrnDenoiser,
    "bandpass": BandpassDenoiser,
}


def make_denoiser(method: str, cfg: dict):
    if method not in METHODS:
        raise ValueError(f"unknown method {method!r}; use one of {', '.join(METHODS)}")
    return METHODS[method](cfg)
