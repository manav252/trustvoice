#!/usr/bin/env python
"""Pack the GTCRN weights for the Android app's Kotlin version (NoiseFilter.kt).

    python scripts/export_gtcrn_android.py checkpoint.tar

``checkpoint.tar``: stream/onnx_models/model_trained_on_dns3.tar of the GTCRN repository (MIT) at
the commit in research/enhancement/live.py. Writes float32 values in the order NoiseFilter.kt
reads them, with batch normalisation folded into the convolutions and transposed convolutions of
stride 1 turned into ordinary ones. Also writes the unit test's reference: a synthetic noisy
signal and what the official streaming ONNX model makes of it.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from research.enhancement.live import GtcrnStream  # noqa: E402

APP = ROOT / "android/sound/src"


def pack(m: dict[str, np.ndarray]) -> np.ndarray:
    out: list[np.ndarray] = []

    def folded(conv: str, bn: str, w: np.ndarray, axis: int) -> None:
        """``w`` with output channels on ``axis``; appended with that axis first, then the bias."""
        g = m[bn + ".weight"] / np.sqrt(m[bn + ".running_var"] + 1e-5)
        w = np.moveaxis(w, axis, 0)
        out.append(w * g.reshape(-1, *[1] * (w.ndim - 1)))
        out.append((m[conv + ".bias"] - m[bn + ".running_mean"]) * g + m[bn + ".bias"])

    def gru(name: str, suffix: str = "") -> None:
        out.extend(
            m[f"{name}.{k}_l0{suffix}"] for k in ("weight_ih", "weight_hh", "bias_ih", "bias_hh")
        )

    def block(name: str, deconv: bool) -> None:
        axis = 1 if deconv else 0
        folded(
            f"{name}.point_conv1",
            f"{name}.point_bn1",
            m[f"{name}.point_conv1.weight"][..., 0, 0],
            axis,
        )
        out.append(m[f"{name}.point_act.weight"])
        d = m[f"{name}.depth_conv.weight"][:, 0]
        folded(f"{name}.depth_conv", f"{name}.depth_bn", d[:, ::-1, ::-1] if deconv else d, 0)
        out.append(m[f"{name}.depth_act.weight"])
        folded(
            f"{name}.point_conv2",
            f"{name}.point_bn2",
            m[f"{name}.point_conv2.weight"][..., 0, 0],
            axis,
        )
        gru(f"{name}.tra.att_gru")
        out.extend([m[f"{name}.tra.att_fc.weight"], m[f"{name}.tra.att_fc.bias"]])

    np.testing.assert_array_equal(m["erb.erb_fc.weight"], m["erb.ierb_fc.weight"].T)
    out.append(m["erb.erb_fc.weight"])
    for i in (0, 1):
        n = f"encoder.en_convs.{i}"
        folded(f"{n}.conv", f"{n}.bn", m[f"{n}.conv.weight"][:, :, 0], 0)
        out.append(m[f"{n}.act.weight"])
    for i in (2, 3, 4):
        block(f"encoder.en_convs.{i}", False)
    for d in ("dpgrnn1", "dpgrnn2"):
        for k in ("rnn1", "rnn2"):
            gru(f"{d}.intra_rnn.{k}")
            gru(f"{d}.intra_rnn.{k}", "_reverse")
        out.extend(m[f"{d}.intra_{k}"] for k in ("fc.weight", "fc.bias", "ln.weight", "ln.bias"))
        for k in ("rnn1", "rnn2"):
            gru(f"{d}.inter_rnn.{k}")
        out.extend(m[f"{d}.inter_{k}"] for k in ("fc.weight", "fc.bias", "ln.weight", "ln.bias"))
    for i in (0, 1, 2):
        block(f"decoder.de_convs.{i}", True)
    # strided transposed convolutions keep PyTorch's [in, out / groups, kernel] order
    n = "decoder.de_convs.3"
    w = m[f"{n}.conv.weight"][:, :, 0]  # two groups of 8 -> 8
    g = m[f"{n}.bn.weight"] / np.sqrt(m[f"{n}.bn.running_var"] + 1e-5)
    out.append(np.concatenate([w[:8] * g[None, :8, None], w[8:] * g[None, 8:, None]]))
    out.append((m[f"{n}.conv.bias"] - m[f"{n}.bn.running_mean"]) * g + m[f"{n}.bn.bias"])
    out.append(m[f"{n}.act.weight"])
    n = "decoder.de_convs.4"
    g = m[f"{n}.bn.weight"] / np.sqrt(m[f"{n}.bn.running_var"] + 1e-5)
    out.append(m[f"{n}.conv.weight"][:, :, 0] * g[None, :, None])
    out.append((m[f"{n}.conv.bias"] - m[f"{n}.bn.running_mean"]) * g + m[f"{n}.bn.bias"])
    return np.concatenate([np.asarray(a, np.float64).ravel() for a in out]).astype("<f4")


def reference() -> tuple[np.ndarray, np.ndarray]:
    """0.8 s of synthetic voiced sound (gliding harmonics, syllable-like level) in noise."""
    n = 256 * 50
    t = np.arange(n) / 16000
    phase = 2 * np.pi * np.cumsum(140 + 30 * np.sin(2 * np.pi * 2 * t)) / 16000
    x = sum(np.sin(k * phase) / k for k in range(1, 20)) * np.maximum(0, np.sin(2 * np.pi * 3 * t))
    x = (0.1 * x + 0.03 * np.random.default_rng(0).standard_normal(n)).astype("<f4")
    return x, GtcrnStream().push(x).astype("<f4")


def main() -> int:
    ck = torch.load(sys.argv[1], map_location="cpu", weights_only=True)["model"]
    w = pack({k: v.numpy() for k, v in ck.items()})
    x, y = reference()
    for path, data in (
        (APP / "main/assets/gtcrn.bin", w),
        (APP / "test/resources/gtcrn_reference.bin", np.concatenate([x, y])),
    ):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data.tobytes())
        print(path.relative_to(ROOT), data.size, "values")
    return 0


if __name__ == "__main__":
    sys.exit(main())
