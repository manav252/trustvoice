"""HTTP routes. No inference logic here: handlers validate input and call the service."""

from __future__ import annotations

import asyncio
import json
from typing import Annotated

from fastapi import (
    APIRouter,
    File,
    Form,
    HTTPException,
    Request,
    UploadFile,
    WebSocket,
    WebSocketDisconnect,
)
from starlette.concurrency import run_in_threadpool

from backend.app.schemas.analysis import AnalysisOut, HealthOut
from backend.app.services.analysis import AnalysisService, InputError, Unavailable, Upload

router = APIRouter(prefix="/api/v1")

DISCLAIMER = (
    "Research prototype using a public baseline detector (ASVspoof 5 AASIST). Not a reliable "
    "deepfake detector: most genuine voices come out inconclusive, some clones pass, and "
    "phone audio and newer voice generators were not part of its training."
)


def _service(request: Request) -> AnalysisService:
    return request.app.state.service


@router.get("/health", response_model=HealthOut)
def health(request: Request) -> HealthOut:
    svc = _service(request)
    return HealthOut(
        status="ok",
        models_loaded=svc.analyzer is not None,
        detectors=list(svc.settings.detectors),
        max_upload_mb=svc.settings.max_upload_mb,
        max_duration_s=svc.settings.max_duration_s,
        ffmpeg_available=svc.ffmpeg is not None,
        disclaimer=DISCLAIMER,
    )


async def _read(f: UploadFile, limit_bytes: float) -> Upload:
    data = await f.read(int(limit_bytes) + 1)  # read one byte past the limit to detect overflow
    return Upload(filename=f.filename or "upload", data=data)


@router.post("/analyze", response_model=AnalysisOut)
async def analyze(
    request: Request,
    audio: Annotated[UploadFile, File(description="recording to analyse")],
    references: Annotated[
        list[UploadFile] | None, File(description="optional clips of the claimed speaker")
    ] = None,
    consent: Annotated[bool, Form(description="required with references")] = False,
) -> AnalysisOut:
    svc = _service(request)
    if svc.analyzer is None:
        raise HTTPException(503, "models are not loaded on this server")
    ref_files = [r for r in (references or []) if r.filename]
    # Check the count before reading, so a request with many large references is
    # refused without holding all of them in memory.
    if len(ref_files) > svc.settings.max_references:
        raise HTTPException(422, f"at most {svc.settings.max_references} reference clips")
    limit = svc.settings.max_upload_mb * 1e6
    up = await _read(audio, limit)
    refs = [await _read(r, limit) for r in ref_files]
    try:
        result = await run_in_threadpool(svc.analyze, up, refs, consent)
    except InputError as exc:
        raise HTTPException(422, str(exc)) from None
    except Unavailable as exc:
        raise HTTPException(503, str(exc)) from None
    return AnalysisOut(**result)


def _json_object(text: str | None) -> dict | None:
    """The JSON object in a text frame, or None for binary frames, invalid JSON and non-objects."""
    if text is None:
        return None
    try:
        message = json.loads(text)
    except ValueError:
        return None
    return message if isinstance(message, dict) else None


def _is_stop(text: str) -> bool:
    """True only for a JSON object whose type is "stop" (not any text that mentions it)."""
    message = _json_object(text)
    return message is not None and message.get("type") == "stop"


@router.websocket("/stream")
async def stream(ws: WebSocket) -> None:
    """Live analysis. Client: text {"type": "start", "sample_rate": N}, then binary frames of
    little-endian float32 mono samples, then text {"type": "stop"}. Server: {"type": "ready"},
    one {"type": "update", ...} per scored 4 s window (every 2 s of audio), then
    {"type": "final", ...} and close. Audio is kept in memory only."""
    await ws.accept()
    svc: AnalysisService = ws.app.state.service
    session = None
    try:
        try:
            first = await asyncio.wait_for(ws.receive(), timeout=10)
        except TimeoutError:
            await ws.send_json({"type": "error", "detail": "send a start message first"})
            await ws.close(code=1008)
            return
        if first["type"] == "websocket.disconnect":
            return
        start = _json_object(first.get("text"))
        if start is None or start.get("type") != "start":
            # Also covers audio sent before the start message, and JSON that is not an object.
            raise InputError('first message must be {"type": "start", "sample_rate": N}')
        if svc.analyzer is None:
            await ws.send_json({"type": "error", "detail": "models are not loaded on this server"})
            await ws.close(code=1011)
            return
        session = svc.open_stream(start.get("sample_rate"))
        await ws.send_json({"type": "ready", "disclaimer": DISCLAIMER})
        while True:
            msg = await ws.receive()
            if msg["type"] == "websocket.disconnect":
                return
            if msg.get("bytes") is not None:
                for upd in await run_in_threadpool(svc.stream_push, session, msg["bytes"]):
                    await ws.send_json({"type": "update", **upd})
            elif msg.get("text") is not None:
                if not _is_stop(msg["text"]):
                    raise InputError('text messages other than {"type": "stop"} are not accepted')
                final = await run_in_threadpool(svc.stream_finish, session)
                await ws.send_json({"type": "final", "disclaimer": DISCLAIMER, **final})
                await ws.close(code=1000)
                return
    except InputError as exc:
        await ws.send_json({"type": "error", "detail": str(exc)})
        await ws.close(code=1008)
    except WebSocketDisconnect:
        return
    finally:
        if session is not None:
            svc.close_stream(session)
