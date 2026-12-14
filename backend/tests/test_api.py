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


def test_too_many_references_are_refused_before_reading(client, fake, monkeypatch):
    from backend.app.api import routes

    reads = []
    real = routes._read

    async def counting_read(f, limit):
        reads.append(f.filename)
        return await real(f, limit)

    monkeypatch.setattr(routes, "_read", counting_read)
    files = [("audio", ("a.wav", wav_bytes(), "audio/wav"))]
    files += [("references", (f"r{i}.wav", wav_bytes(0.5), "audio/wav")) for i in range(6)]
    r = client.post("/api/v1/analyze", files=files, data={"consent": "true"})
    assert r.status_code == 422 and "at most 5" in r.json()["detail"]
    assert reads == [] and fake.calls == []


def test_missing_speaker_model_is_a_clear_503_not_a_500(fake):
    class NoSpeakerModel(FakeAnalyzer):
        def analyze(self, path, references=None):
            if references:
                raise FileNotFoundError("/x/models/spkrec: run scripts/fetch_ecapa.py first")
            return super().analyze(path, references)

    settings = Settings(max_upload_mb=1, max_duration_s=10, load_models=False)
    svc = AnalysisService(settings, analyzer=NoSpeakerModel())
    files = [("audio", ("a.wav", wav_bytes(), "audio/wav")),
             ("references", ("r.wav", wav_bytes(), "audio/wav"))]  # fmt: skip
    with TestClient(create_app(settings, svc)) as c:
        r = c.post("/api/v1/analyze", files=files, data={"consent": "true"})
        assert r.status_code == 503 and "fetch_ecapa.py" in r.json()["detail"]
        assert "/x/models" not in r.text, "server paths must not leak"
        r = c.post("/api/v1/analyze", files={"audio": ("a.wav", wav_bytes(), "audio/wav")})
        assert r.status_code == 200


def test_any_speaker_failure_is_explained_not_a_bare_500(fake):
    class BrokenSpeaker(FakeAnalyzer):
        def analyze(self, path, references=None):
            if references:
                raise OSError("symlink not permitted")
            return super().analyze(path, references)

    settings = Settings(max_upload_mb=1, max_duration_s=10, load_models=False)
    svc = AnalysisService(settings, analyzer=BrokenSpeaker())
    files = [("audio", ("a.wav", wav_bytes(), "audio/wav")),
             ("references", ("r.wav", wav_bytes(), "audio/wav"))]  # fmt: skip
    with TestClient(create_app(settings, svc)) as c:
        r = c.post("/api/v1/analyze", files=files, data={"consent": "true"})
        assert r.status_code == 503
        assert "OSError: symlink not permitted" in r.json()["detail"]


def test_ffmpeg_timeout_is_a_422_not_a_500(client, monkeypatch):
    import subprocess

    from backend.app.services import analysis

    def hang(cmd, **kwargs):
        raise subprocess.TimeoutExpired(cmd, kwargs.get("timeout"))

    svc = client.app.state.service
    monkeypatch.setattr(svc, "ffmpeg", "/usr/bin/ffmpeg")
    monkeypatch.setattr(analysis.subprocess, "run", hang)
    r = client.post(
        "/api/v1/analyze", files={"audio": ("clip.m4a", b"not really audio", "audio/mp4")}
    )
    assert r.status_code == 422
    assert "took too long" in r.json()["detail"]


def test_failed_stream_setup_frees_its_slot(fake, monkeypatch):
    from research.inference import streaming

    svc = AnalysisService(Settings(load_models=False), analyzer=fake)

    def broken(*args, **kwargs):
        raise RuntimeError("resampler missing")

    monkeypatch.setattr(streaming, "StreamSession", broken)
    for _ in range(svc.MAX_STREAMS + 1):
        with pytest.raises(RuntimeError):
            svc.open_stream(16000)
    assert svc._streams == 0


def test_data_root_defaults_to_home_folder(monkeypatch, tmp_path):
    from research import paths

    monkeypatch.delenv("TRUSTVOICE_DATA_ROOT", raising=False)
    monkeypatch.setenv("HOME", str(tmp_path))
    assert paths.data_root() == tmp_path / "trustvoice-data"
    monkeypatch.setenv("TRUSTVOICE_DATA_ROOT", "/srv/tv")
    assert str(paths.data_root()) == "/srv/tv"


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


class StreamFake(FakeAnalyzer):
    """Adds the streaming interface: RMS score per segment, the real summarize rule."""

    thresholds = {"toy": (0.05, "toy")}
    calibrations: dict = {}

    def score_segments(self, segments):
        return {"toy": [round(float(np.sqrt(np.mean(np.square(s)))), 4) for s in segments]}

    def summarize(self, window_scores, channel=None, recent=None):
        from research.inference.analyze import FileAnalyzer

        return FileAnalyzer.summarize(self, window_scores, channel, recent)


@pytest.fixture
def sclient():
    settings = Settings(max_duration_s=10, load_models=False)
    with TestClient(create_app(settings, AnalysisService(settings, analyzer=StreamFake()))) as c:
        yield c


def _f32(seconds, sr=16000, amp=0.1):
    rng = np.random.default_rng(0)
    return (amp * rng.standard_normal(int(seconds * sr))).astype("<f4")


def test_stream_happy_path(sclient):
    x = _f32(7.3)
    with sclient.websocket_connect("/api/v1/stream") as ws:
        ws.send_json({"type": "start", "sample_rate": 16000})
        assert ws.receive_json()["type"] == "ready"
        updates = []
        for i in range(0, len(x), 4096):
            ws.send_bytes(x[i : i + 4096].tobytes())
        ws.send_json({"type": "stop"})
        while True:
            m = ws.receive_json()
            if m["type"] != "update":
                break
            updates.append(m)
    assert [u["n_windows"] for u in updates] == [1, 2]  # full windows at 0 s and 2 s
    assert m["type"] == "final" and m["n_windows"] == 3 and m["verdict"] == "likely genuine"
    assert "Research prototype" in m["disclaimer"] and m["processing"] == []


def test_stream_errors(sclient):
    with sclient.websocket_connect("/api/v1/stream") as ws:
        ws.send_json({"type": "hello"})
        assert ws.receive_json()["type"] == "error"
    # Audio, a JSON array, a JSON string or plain text before the start message.
    for send in (
        lambda ws: ws.send_bytes(b"\0\0\0\0"),
        lambda ws: ws.send_json([1]),
        lambda ws: ws.send_text('"start"'),
        lambda ws: ws.send_text("start"),
    ):
        with sclient.websocket_connect("/api/v1/stream") as ws:
            send(ws)
            m = ws.receive_json()
            assert m["type"] == "error" and "first message" in m["detail"]
    with sclient.websocket_connect("/api/v1/stream") as ws:
        ws.send_json({"type": "start", "sample_rate": 1000})
        assert "sample_rate" in ws.receive_json()["detail"]
    with sclient.websocket_connect("/api/v1/stream") as ws:
        ws.send_json({"type": "start", "sample_rate": 16000})
        ws.receive_json()
        ws.send_bytes(b"abc")
        assert "float32" in ws.receive_json()["detail"]
    # A message that mentions "stop" but is not a stop message.
    with sclient.websocket_connect("/api/v1/stream") as ws:
        ws.send_json({"type": "start", "sample_rate": 16000})
        ws.receive_json()
        ws.send_json({"type": "pause", "reason": "stop"})
        m = ws.receive_json()
        assert m["type"] == "error" and "not accepted" in m["detail"]
    with sclient.websocket_connect("/api/v1/stream") as ws:  # longer than max_duration_s
        ws.send_json({"type": "start", "sample_rate": 16000})
        ws.receive_json()
        ws.send_bytes(_f32(11).tobytes())
        while (m := ws.receive_json())["type"] == "update":
            pass
        assert m["type"] == "error" and "longer than" in m["detail"]


def test_stream_without_models():
    settings = Settings(load_models=False)
    with TestClient(create_app(settings, AnalysisService(settings, analyzer=None))) as c:
        with c.websocket_connect("/api/v1/stream") as ws:
            ws.send_json({"type": "start", "sample_rate": 16000})
            assert "not loaded" in ws.receive_json()["detail"]


@pytest.mark.skipif(not _models_fetched(), reason="fetch AASIST and RawNet2 first")
def test_stream_real_model_48k():
    settings = Settings(max_duration_s=30)
    x = _f32(6.0, sr=48000, amp=0.05)
    with TestClient(create_app(settings)) as c, c.websocket_connect("/api/v1/stream") as ws:
        ws.send_json({"type": "start", "sample_rate": 48000})
        assert ws.receive_json()["type"] == "ready"
        for i in range(0, len(x), 4096):  # browser-sized frames (the server caps a frame at 1 MB)
            ws.send_bytes(x[i : i + 4096].tobytes())
        ws.send_json({"type": "stop"})
        msgs = []
        while not msgs or msgs[-1]["type"] == "update":
            msgs.append(ws.receive_json())
    final = msgs[-1]
    assert final["type"] == "final" and final["n_windows"] == 2  # one full window + the tail
    assert final["processing"] == ["resample per window:48000->16000"]
    assert final["detectors"][0]["name"] == "aasist5"
    assert final["verdict"] in {"likely genuine", "likely synthetic", "inconclusive"}
