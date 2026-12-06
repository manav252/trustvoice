"""API tests. Most use a stand-in analyser (fast, no weights); one runs the real models."""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from fastapi.testclient import TestClient

from backend.app.config import Settings
from backend.app.main import create_app
from backend.app.services.analysis import AnalysisService
from research.inference.analyze import Analysis, DetectorResult


def wav_bytes(seconds: float = 2.0, sr: int = 16000, channels: int = 1) -> bytes:
    rng = np.random.default_rng(0)
    buf = io.BytesIO()
    sf.write(buf, 0.05 * rng.standard_normal((int(seconds * sr), channels)), sr, format="WAV")
    return buf.getvalue()


class FakeAnalyzer:
    """Records what it was given; returns a fixed, schema-complete result."""

    def __init__(self):
        self.calls: list[tuple[Path, list[str] | None]] = []

    def analyze(self, path, references=None):
        p = Path(path)
        assert p.exists(), "upload must exist while being analysed"
        self.calls.append((p, references))
        d = DetectorResult("aasist", 1.49, "experiments/x/results.json:eer_threshold",
                           [2.0], 2.0, True)  # fmt: skip
        return Analysis(str(p), 2.0, 16000, 1, [], [(0.0, 2.0)], [d], "likely genuine")


@pytest.fixture
def fake():
    return FakeAnalyzer()


@pytest.fixture
def client(fake):
    settings = Settings(max_upload_mb=1, max_duration_s=10, load_models=False)
    svc = AnalysisService(settings, analyzer=fake)
    with TestClient(create_app(settings, svc)) as c:
        yield c


def test_health(client):
    r = client.get("/api/v1/health")
    assert r.status_code == 200
    body = r.json()
    assert body["models_loaded"] is True and "Research prototype" in body["disclaimer"]


def test_index_page_served(client):
    r = client.get("/")
    assert r.status_code == 200 and "TrustVoice" in r.text and "/api/v1/analyze" in r.text


def test_analyze_ok_and_upload_deleted(client, fake):
    r = client.post("/api/v1/analyze", files={"audio": ("clip.wav", wav_bytes(), "audio/wav")})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["verdict"] == "likely genuine" and body["path"] == "clip.wav"
    used = fake.calls[0][0]
    assert not used.exists() and not used.parent.exists(), "temp upload must be deleted"
    assert "trustvoice-" not in r.text, "server paths must not leak"


def test_references_need_consent(client):
    files = [("audio", ("a.wav", wav_bytes(), "audio/wav")),
             ("references", ("r.wav", wav_bytes(), "audio/wav"))]  # fmt: skip
    r = client.post("/api/v1/analyze", files=files)
    assert r.status_code == 422 and "consent" in r.json()["detail"]
    r = client.post("/api/v1/analyze", files=files, data={"consent": "true"})
    assert r.status_code == 200


def test_rejects_bad_type_size_length_and_garbage(client):
    r = client.post("/api/v1/analyze", files={"audio": ("x.txt", b"hello", "text/plain")})
    assert r.status_code == 422 and "unsupported" in r.json()["detail"]
    big = b"\0" * int(1.2e6)
    r = client.post("/api/v1/analyze", files={"audio": ("big.wav", big, "audio/wav")})
    assert r.status_code == 422 and "larger than" in r.json()["detail"]
    r = client.post("/api/v1/analyze", files={"audio": ("long.wav", wav_bytes(12, 8000), "x")})
    assert r.status_code == 422 and "limit" in r.json()["detail"]
    r = client.post("/api/v1/analyze", files={"audio": ("bad.wav", b"RIFFjunkjunk", "x")})
    assert r.status_code == 422
    assert "<upload>" in r.json()["detail"] or "readable" in r.json()["detail"]


def test_503_without_models():
    settings = Settings(load_models=False)
    with TestClient(create_app(settings, AnalysisService(settings, analyzer=None))) as c:
        r = c.post("/api/v1/analyze", files={"audio": ("a.wav", wav_bytes(), "audio/wav")})
        assert r.status_code == 503


def _models_fetched() -> bool:
    from research.models.antispoofing import aasist, rawnet2

    return (
        aasist._EXTERNAL / "asvspoof5" / "Baseline-AASIST" / "models" / "AASIST.py"
    ).exists() and (rawnet2.default_weights_path().exists())


@pytest.mark.skipif(not _models_fetched(), reason="fetch AASIST and RawNet2 first")
def test_end_to_end_real_models_stereo_44k():
    settings = Settings(max_upload_mb=5, max_duration_s=30)
    with TestClient(create_app(settings)) as c:
        r = c.post(
            "/api/v1/analyze", files={"audio": ("s.wav", wav_bytes(5, 44100, 2), "audio/wav")}
        )
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["processing"] == ["mono:mean", "resample:44100->16000"]
    assert [d["name"] for d in body["detectors"]] == ["aasist5"]
    assert body["detectors"][0]["vote"] in {"genuine", "synthetic", "inconclusive"}
    assert len(body["windows"]) == 2
