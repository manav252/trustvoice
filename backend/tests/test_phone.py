"""Web phone: page, assets and the signalling / encrypted-message relay."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from backend.app.api import phone
from backend.app.config import Settings
from backend.app.main import create_app
from backend.app.services.analysis import AnalysisService

KEY = {"kty": "EC", "crv": "P-256", "x": "abc", "y": "def"}


@pytest.fixture
def client():
    phone.board.__init__()  # fresh switchboard per test
    settings = Settings(load_models=False)
    with TestClient(create_app(settings, AnalysisService(settings, analyzer=None))) as c:
        yield c


def register(ws, number, key=KEY):
    ws.send_json({"type": "register", "number": number, "key": key})
    return ws.receive_json()


def test_page_and_assets(client):
    r = client.get("/phone")
    assert r.status_code == 200 and "TrustVoice Phone" in r.text
    js = client.get("/phone/app.js")
    assert js.status_code == 200 and js.headers["content-type"].startswith("text/javascript")
    assert client.get("/phone/../main.py").status_code == 404
    assert client.get("/phone/nope.js").status_code == 404
    assert client.get("/phone/model/secret.pth").status_code == 404
    assert client.get("/phone/vendor/evil.js").status_code == 404


def test_register_rules(client):
    with (
        client.websocket_connect("/api/v1/phone/ws") as a,
        client.websocket_connect("/api/v1/phone/ws") as b,
    ):
        assert register(a, "12")["type"] == "error"
        assert register(a, "9000000001") == {"type": "registered", "number": "9000000001"}
        err = register(b, "9000000001")
        assert err["type"] == "error" and "in use" in err["error"]
        b.send_json({"type": "lookup", "to": "9000000001"})
        assert b.receive_json()["type"] == "error"  # must register first


def test_signal_relay_and_unavailable(client):
    with (
        client.websocket_connect("/api/v1/phone/ws") as a,
        client.websocket_connect("/api/v1/phone/ws") as b,
    ):
        register(a, "1111")
        register(b, "2222")
        a.send_json({"type": "lookup", "to": "2222"})
        assert a.receive_json() == {"type": "peer", "number": "2222", "online": True, "key": KEY}
        a.send_json({"type": "signal", "to": "2222", "data": {"kind": "offer", "sdp": "v=0"}})
        assert b.receive_json() == {
            "type": "signal",
            "from": "1111",
            "data": {"kind": "offer", "sdp": "v=0"},
        }
        a.send_json({"type": "signal", "to": "3333", "data": {"kind": "offer"}})
        assert a.receive_json() == {
            "type": "signal",
            "from": "3333",
            "data": {"kind": "unavailable"},
        }


def test_messages_are_relayed_and_queued(client):
    with client.websocket_connect("/api/v1/phone/ws") as a:
        register(a, "1111")
        a.send_json({"type": "msg", "to": "2222", "id": "m1", "iv": "aXY=", "ct": "Y3Q=", "at": 1})
        assert a.receive_json() == {"type": "sent", "id": "m1"}
        with client.websocket_connect("/api/v1/phone/ws") as b:
            assert register(b, "2222")["type"] == "registered"
            m = b.receive_json()  # queued while offline, delivered on register
            assert (
                m["type"] == "msg" and m["from"] == "1111" and m["ct"] == "Y3Q=" and m["key"] == KEY
            )
    assert not phone.board.queue.get("2222")


def test_disconnect_frees_number(client):
    with client.websocket_connect("/api/v1/phone/ws") as a:
        register(a, "1111")
    with client.websocket_connect("/api/v1/phone/ws") as b:
        assert register(b, "1111")["type"] == "registered"


def test_model_route_head_and_whitelist(client, tmp_path, monkeypatch):
    target = tmp_path / "models" / "vosk" / "vosk-model-small-hi-0.22.tar.gz"
    target.parent.mkdir(parents=True)
    target.write_bytes(b"\x1f\x8b fake")
    monkeypatch.setattr(phone, "data_root", lambda: tmp_path)
    r = client.head("/phone/model/vosk-model-small-hi-0.22.tar.gz")
    assert r.status_code == 200 and "max-age" in r.headers["cache-control"]
    assert r.headers["cross-origin-embedder-policy"] == "require-corp"
    assert client.get("/phone/model/vosk-model-small-hi-0.22.tar.gz").content == b"\x1f\x8b fake"
    assert client.head("/phone/model/meta.json").status_code == 404  # not present here
    assert client.get("/phone/model/other.tar.gz").status_code == 404
    # The English model is whitelisted too; it is simply not present in this temp folder.
    assert client.head("/phone/model/vosk-model-small-en-in-0.4.tar.gz").status_code == 404
    assert "vosk-model-small-en-in-0.4.tar.gz" in phone.MODEL_FILES
