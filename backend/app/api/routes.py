"""HTTP routes. No inference logic here: handlers validate input and call the service."""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, File, Form, HTTPException, Request, UploadFile
from starlette.concurrency import run_in_threadpool

from backend.app.schemas.analysis import AnalysisOut, HealthOut
from backend.app.services.analysis import AnalysisService, InputError, Upload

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
    limit = svc.settings.max_upload_mb * 1e6
    up = await _read(audio, limit)
    refs = [await _read(r, limit) for r in (references or []) if r.filename]
    try:
        result = await run_in_threadpool(svc.analyze, up, refs, consent)
    except InputError as exc:
        raise HTTPException(422, str(exc)) from None
    return AnalysisOut(**result)
