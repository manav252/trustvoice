"""Web phone: signalling and message relay for browser-to-browser calls (``/phone``).

The server only connects browsers. It never sees call audio, which flows peer to peer over
WebRTC (DTLS-SRTP encrypted), and it never sees message text, which browsers encrypt end to end
before sending. It keeps nothing on disk. In memory it holds:
- which number each connected browser registered, with that browser's public key;
- undelivered encrypted messages for offline numbers, capped per number and dropped on restart.

The AI-voice model runs in the browser; this module only serves its file
(``$TRUSTVOICE_DATA_ROOT/models/aasist5_onnx/``, written by ``scripts/export_aasist5_onnx.py``).
"""

from __future__ import annotations

import logging
import re
from collections import defaultdict, deque
from pathlib import Path

from fastapi import APIRouter, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse

from research.paths import data_root

log = logging.getLogger(__name__)

STATIC = Path(__file__).resolve().parents[1] / "static" / "phone"
NUMBER_RE = re.compile(r"^[0-9]{3,15}$")
MAX_QUEUED = 50
MAX_FRAME = 64 * 1024
MODEL_FILES = {
    "aasist5.onnx": "aasist5_onnx",
    "meta.json": "aasist5_onnx",
    "vosk-model-small-hi-0.22.tar.gz": "vosk",
    "vosk-model-small-en-in-0.4.tar.gz": "vosk",
}
VENDOR_FILES = {
    "ort.wasm.min.js",
    "ort-wasm-simd-threaded.mjs",
    "ort-wasm-simd-threaded.wasm",
    "vosk.js",
}
# Cross-origin isolation lets ONNX Runtime Web use several threads (SharedArrayBuffer). All the
# phone's files are same-origin, so nothing else is affected.
ISOLATED = {
    "Cross-Origin-Opener-Policy": "same-origin",
    "Cross-Origin-Embedder-Policy": "require-corp",
}
NO_STORE = {"Cache-Control": "no-store", **ISOLATED}
# Set explicitly: module scripts and streaming WebAssembly compilation need exact types.
MEDIA_TYPES = {
    ".js": "text/javascript",
    ".mjs": "text/javascript",
    ".wasm": "application/wasm",
    ".css": "text/css",
    ".html": "text/html",
}


def model_path(name: str) -> Path:
    return data_root() / "models" / MODEL_FILES[name] / name


class Switchboard:
    """Connected numbers, their public keys and queued encrypted messages."""

    def __init__(self) -> None:
        self.peers: dict[str, WebSocket] = {}
        self.keys: dict[str, dict] = {}
        self.queue: dict[str, deque] = defaultdict(lambda: deque(maxlen=MAX_QUEUED))

    async def send(self, number: str, msg: dict) -> bool:
        ws = self.peers.get(number)
        if ws is None:
            return False
        try:
            await ws.send_json(msg)
            return True
        except Exception:  # peer went away mid-send
            return False


router = APIRouter()
board = Switchboard()


@router.get("/phone", include_in_schema=False)
def phone_page() -> FileResponse:
    return FileResponse(STATIC / "index.html", headers=NO_STORE)


@router.get("/phone/{name}", include_in_schema=False)
def phone_asset(name: str) -> FileResponse:
    allowed = {p.name for p in STATIC.iterdir() if p.is_file()} if STATIC.exists() else set()
    if name not in allowed:
        raise HTTPException(404)
    return FileResponse(
        STATIC / name, headers=NO_STORE, media_type=MEDIA_TYPES.get(Path(name).suffix)
    )


@router.get("/phone/vendor/{name}", include_in_schema=False)
def phone_vendor(name: str) -> FileResponse:
    path = STATIC / "vendor" / name
    if name not in VENDOR_FILES or not path.exists():
        raise HTTPException(404, "run scripts/fetch_web_vendor.sh")
    return FileResponse(path, media_type=MEDIA_TYPES.get(path.suffix), headers=ISOLATED)


@router.api_route("/phone/model/{name}", methods=["GET", "HEAD"], include_in_schema=False)
def phone_model(name: str) -> FileResponse:
    if name not in MODEL_FILES or not model_path(name).exists():
        vosk = name.startswith("vosk")
        hint = "scripts/fetch_vosk_model.sh" if vosk else "scripts/export_aasist5_onnx.py"
        raise HTTPException(404, f"run {hint}")
    # The 42 MB speech model is cached by the browser; the small detector files are not.
    cache = {"Cache-Control": "max-age=86400"} if name.endswith(".tar.gz") else NO_STORE
    return FileResponse(model_path(name), headers={**ISOLATED, **cache})


@router.websocket("/api/v1/phone/ws")
async def phone_ws(ws: WebSocket) -> None:
    await ws.accept()
    me: str | None = None
    try:
        while True:
            msg = await ws.receive_json()
            if not isinstance(msg, dict) or len(str(msg)) > MAX_FRAME:
                await ws.send_json({"type": "error", "error": "bad message"})
                continue
            kind = msg.get("type")

            if kind == "register":
                number = str(msg.get("number", ""))
                if not NUMBER_RE.match(number):
                    await ws.send_json({"type": "error", "error": "number must be 3-15 digits"})
                    continue
                if number in board.peers and board.peers[number] is not ws:
                    await ws.send_json({"type": "error", "error": "number in use in another tab"})
                    continue
                if me and me != number:
                    board.peers.pop(me, None)
                me = number
                board.peers[me] = ws
                if isinstance(msg.get("key"), dict):
                    board.keys[me] = msg["key"]
                await ws.send_json({"type": "registered", "number": me})
                pending = board.queue.pop(me, None) or ()
                for m in pending:
                    await ws.send_json(m)
                continue

            if me is None:
                await ws.send_json({"type": "error", "error": "register first"})
                continue

            to = str(msg.get("to", ""))
            if kind == "lookup":
                await ws.send_json(
                    {
                        "type": "peer",
                        "number": to,
                        "online": to in board.peers,
                        "key": board.keys.get(to),
                    }
                )
            elif kind == "signal":
                delivered = await board.send(
                    to, {"type": "signal", "from": me, "data": msg.get("data")}
                )
                if not delivered:
                    await ws.send_json(
                        {"type": "signal", "from": to, "data": {"kind": "unavailable"}}
                    )
            elif kind == "msg":
                out = {
                    "type": "msg",
                    "from": me,
                    "id": msg.get("id"),
                    "iv": msg.get("iv"),
                    "ct": msg.get("ct"),
                    "key": board.keys.get(me),
                    "at": msg.get("at"),
                }
                if not await board.send(to, out):
                    if not NUMBER_RE.match(to):
                        await ws.send_json({"type": "error", "error": "bad number"})
                        continue
                    board.queue[to].append(out)
                await ws.send_json({"type": "sent", "id": msg.get("id")})
            else:
                await ws.send_json({"type": "error", "error": f"unknown type {kind!r}"})
    except WebSocketDisconnect:
        pass
    finally:
        if me and board.peers.get(me) is ws:
            board.peers.pop(me, None)
