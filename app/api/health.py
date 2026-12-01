from __future__ import annotations

import asyncio

from fastapi import APIRouter
from sqlalchemy import text

from app.api.deps import RunnerDep, SessionDep
from app.core.errors import error_response

router = APIRouter(prefix="/health", tags=["health"])


@router.get("/live", summary="Is the process alive?")
async def live() -> dict[str, str]:
    """Answers `ok` while the server process runs. It checks nothing else (no database).

    Used by Docker to decide whether to restart the container. No API key needed.
    """
    return {"status": "ok"}


@router.get(
    "/ready",
    response_model=None,
    summary="Is the service ready to work?",
    responses={503: {"description": "The database or the face model is not available yet."}},
)
async def ready(session: SessionDep, runner: RunnerDep) -> object:
    """Check the database and the face model. Use it as a readiness probe.

    On success it returns the model that is loaded. It stays `ok` even when the work queue
    is full. No API key needed.
    """
    try:
        await session.execute(text("SELECT 1"))
        model_name, model_version = await asyncio.wait_for(runner.ping(), timeout=10)
    except Exception as exc:
        return error_response(
            503, "server_busy", "Service is not ready", {"reason": type(exc).__name__}
        )
    return {"status": "ok", "model_name": model_name, "model_version": model_version}
