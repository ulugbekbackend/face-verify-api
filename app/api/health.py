from __future__ import annotations

import asyncio

from fastapi import APIRouter
from sqlalchemy import text

from app.api.deps import RunnerDep, SessionDep
from app.core.errors import error_response

router = APIRouter(prefix="/health", tags=["health"])


@router.get("/live")
async def live() -> dict[str, str]:
    return {"status": "ok"}


@router.get("/ready", response_model=None)
async def ready(session: SessionDep, runner: RunnerDep) -> object:
    """Ready when the database answers and a worker has the model loaded."""
    try:
        await session.execute(text("SELECT 1"))
        model_name, model_version = await asyncio.wait_for(runner.ping(), timeout=10)
    except Exception as exc:
        return error_response(
            503, "server_busy", "Service is not ready", {"reason": type(exc).__name__}
        )
    return {"status": "ok", "model_name": model_name, "model_version": model_version}
