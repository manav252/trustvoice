"""TrustVoice API (Week 2 prototype).

    TRUSTVOICE_DATA_ROOT=/data uvicorn backend.app.main:app --host 0.0.0.0 --port 8000

Serves the JSON API under /api/v1, the web phone at /phone (/ redirects there) and the older
audio test page at /lab.
"""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse, RedirectResponse

from backend.app.api.phone import router as phone_router
from backend.app.api.routes import router
from backend.app.config import Settings
from backend.app.services.analysis import AnalysisService

STATIC = Path(__file__).resolve().parent / "static"


def create_app(settings: Settings | None = None, service: AnalysisService | None = None) -> FastAPI:
    settings = settings or Settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.service = service or AnalysisService.create(settings)
        yield

    app = FastAPI(
        title="TrustVoice API",
        version="0.1.0",
        description="Research prototype: voice authenticity analysis with baseline models.",
        lifespan=lifespan,
    )
    app.include_router(router)
    app.include_router(phone_router)

    @app.get("/", include_in_schema=False)
    def index() -> RedirectResponse:
        return RedirectResponse("/phone", status_code=307)

    @app.get("/lab", include_in_schema=False)
    def lab() -> FileResponse:
        return FileResponse(STATIC / "index.html", headers={"Cache-Control": "no-store"})

    return app


logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
app = create_app()
