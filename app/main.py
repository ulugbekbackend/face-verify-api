"""FastAPI application factory."""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import TYPE_CHECKING

from fastapi import FastAPI

from app.api import health
from app.api.docs import API_DESCRIPTION, TAGS
from app.api.v1 import router as v1_router
from app.core.config import Settings, get_settings
from app.core.database import create_engine, create_sessionmaker
from app.core.errors import register_error_handlers
from app.core.log import configure_logging
from app.core.middleware import BodySizeLimitMiddleware, RequestContextMiddleware
from app.core.rate_limit import RateLimiter
from app.storage.local import LocalStorage
from app.workers.runner import EngineRunner, ProcessPoolRunner

if TYPE_CHECKING:
    from collections.abc import AsyncIterator


def create_app(settings: Settings | None = None, runner: EngineRunner | None = None) -> FastAPI:
    """Build the app. ``settings`` and ``runner`` can be injected (tests do)."""
    settings = settings or get_settings()
    configure_logging(settings.log_level)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        engine = create_engine(settings)
        active_runner = runner or ProcessPoolRunner(settings)
        await active_runner.start()
        app.state.settings = settings
        app.state.engine = engine
        app.state.sessionmaker = create_sessionmaker(engine)
        app.state.runner = active_runner
        app.state.storage = LocalStorage(settings.storage_dir) if settings.store_images else None
        app.state.rate_limiter = (
            RateLimiter(settings.rate_limit_per_minute) if settings.rate_limit_per_minute else None
        )
        try:
            yield
        finally:
            await active_runner.shutdown()
            await engine.dispose()

    app = FastAPI(
        title="face-verify-api",
        version="0.1.0",
        description=API_DESCRIPTION,
        openapi_tags=TAGS,
        openapi_url="/openapi.json" if settings.docs_enabled else None,
        lifespan=lifespan,
    )
    register_error_handlers(app)
    # The last middleware added runs first: the request id exists before the size check.
    app.add_middleware(BodySizeLimitMiddleware, max_bytes=settings.max_request_bytes)
    app.add_middleware(RequestContextMiddleware)
    app.include_router(health.router)
    app.include_router(v1_router)
    return app
