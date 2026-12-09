"""Export the deployed aasist5 detector to ONNX for on-device use (browser and Android).

Writes, outside Git (``$TRUSTVOICE_DATA_ROOT/models/aasist5_onnx/``):
  aasist5.onnx       float32 model: input ``audio`` [batch, 64600] at 16 kHz -> ``score`` [batch]
                     (the official bona fide logit, ``out[:, 1]``)
  aasist5_int8.onnx  dynamically quantised copy (weights int8), if ``--int8``
  meta.json          window/hop, calibration constants of the deployed analyser, weight and file
                     hashes, and the parity check against PyTorch

Parity: the ONNX scores are compared with ``OfficialAASIST.score_batch`` on random noise and on
real windows from the ASVspoof 5 dev subset (if present). The export fails if the float model
differs by more than ``--tol`` on any window.

Usage:
  python scripts/export_aasist5_onnx.py [--int8] [--windows 64]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from research.inference import analyze  # noqa: E402
from research.models.antispoofing.aasist import OfficialAASIST  # noqa: E402
from research.paths import data_root  # noqa: E402

NB_SAMP = analyze.WIN


class ScoreOnly(torch.nn.Module):
    """Official AASIST forward, returning only the bona fide logit."""

    def __init__(self, model: torch.nn.Module):
        super().__init__()
        self.model = model

    def forward(self, audio: torch.Tensor) -> torch.Tensor:
        _, out = self.model(audio)
        return out[:, 1]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def real_windows(n: int) -> list[np.ndarray]:
    """Up to ``n`` windows from ASVspoof 5 dev files (a fixed random pick)."""
    import soundfile as sf

    root = data_root()
    cands = sorted(root.glob("ASVspoof5/**/*.flac"))[: n * 4]
    rng = np.random.default_rng(0)
    rng.shuffle(cands)
    out = []
    for p in cands[:n]:
        x, sr = sf.read(p, dtype="float32")
        if sr != analyze.SR:
            continue
        out.append(x[:NB_SAMP])
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--int8", action="store_true")
    ap.add_argument("--windows", type=int, default=32)
    ap.add_argument("--tol", type=float, default=1e-3)
    args = ap.parse_args()

    root = data_root()
    out_dir = args.out or root / "models" / "aasist5_onnx"
    out_dir.mkdir(parents=True, exist_ok=True)

    det = OfficialAASIST("AASIST-ASVspoof5")
    wrapper = ScoreOnly(det.model).eval()
    dummy = torch.zeros(1, NB_SAMP)
    onnx_path = out_dir / "aasist5.onnx"
    torch.onnx.export(
        wrapper,
        (dummy,),
        str(onnx_path),
        input_names=["audio"],
        output_names=["score"],
        dynamic_axes={"audio": {0: "batch"}, "score": {0: "batch"}},
        opset_version=17,
        dynamo=False,
    )

    import onnxruntime as ort

    rng = np.random.default_rng(1)
    windows = [det.pad(w) for w in real_windows(args.windows)]
    n_real = len(windows)
    windows += [rng.standard_normal(NB_SAMP).astype(np.float32) * a for a in (0.01, 0.1, 0.3)]
    batch = np.stack(windows).astype(np.float32)
    ref = det.score_batch(torch.from_numpy(batch))

    def check(path: Path) -> dict:
        sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        got = np.concatenate(
            [sess.run(None, {"audio": batch[i : i + 1]})[0] for i in range(len(batch))]
        )
        t0 = time.perf_counter()
        for _ in range(5):
            sess.run(None, {"audio": batch[:1]})
        ms = (time.perf_counter() - t0) / 5 * 1000
        diff = np.abs(got - ref)
        return {
            "file": path.name,
            "bytes": path.stat().st_size,
            "sha256": sha256(path),
            "max_abs_diff": float(diff.max()),
            "mean_abs_diff": float(diff.mean()),
            "ms_per_window_server_cpu": round(ms, 1),
        }

    report = {"float32": check(onnx_path)}
    if report["float32"]["max_abs_diff"] > args.tol:
        raise SystemExit(f"ONNX parity failed: {report['float32']}")

    if args.int8:
        from onnxruntime.quantization import QuantType, quantize_dynamic

        q_path = out_dir / "aasist5_int8.onnx"
        quantize_dynamic(str(onnx_path), str(q_path), weight_type=QuantType.QInt8)
        report["int8"] = check(q_path)

    def cal(band: str) -> dict:
        c = analyze.load_calibration("aasist5", band)
        return {
            "a": c.a,
            "b": c.b,
            "threshold_llr": c.threshold_llr,
            "genuine_above_llr": c.genuine_above_llr,
            "synthetic_below_llr": c.synthetic_below_llr,
            "source": c.source,
        }

    meta = {
        "model": "aasist5 (AASIST, ASVspoof 5 organisers' baseline weights)",
        "weights_sha256": det.weights_sha256,
        "num_params": det.num_params,
        "sample_rate": analyze.SR,
        "window": analyze.WIN,
        "hop": analyze.HOP,
        "input": "audio float32 [batch, 64600], 16 kHz mono in [-1, 1]; shorter windows are "
        "tiled (official pad)",
        "output": "score float32 [batch]: bona fide logit; higher = more likely human",
        "file_score": "median of window scores; llr = a * score + b",
        "calibration": {"wideband": cal("wideband"), "narrowband": cal("narrowband")},
        "parity": {"real_windows": n_real, "noise_windows": 3, **report},
    }
    level = getattr(analyze, "load_level_target", None)
    if level is not None:
        meta["level_target_dbfs"] = level()[0]
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
