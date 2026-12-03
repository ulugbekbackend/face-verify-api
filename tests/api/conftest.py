from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING

import asyncpg
import httpx
import pytest
import pytest_asyncio
from alembic import command
from alembic.config import Config
from sqlalchemy import text
from sqlalchemy.ext.asyncio import create_async_engine
from sqlalchemy.pool import NullPool

from app.core.config import Settings
from app.main import create_app
from app.workers import tasks
from tests.conftest import database_unavailable
from tests.helpers import ColourEngine

if TYPE_CHECKING:
    from collections.abc import AsyncIterator

    from fastapi import FastAPI

    from app.workers.results import DetectOutcome, EmbedOutcome, PairOutcome

ADMIN_KEY = "test-admin-key-0123456789abcdef0123"  # 32+ chars, as Settings requires


class InlineRunner:
    """Runs the worker tasks in-process with a fake engine (no models, no processes)."""

    def __init__(self) -> None:
        tasks._ENGINE = ColourEngine(largest_face_only=False)

    async def start(self) -> None:
        return None

    async def shutdown(self) -> None:
        return None

    async def ping(self) -> tuple[str, str]:
        return tasks.ping_task()

    async def detect(self, data: bytes) -> DetectOutcome:
        return tasks.detect_task(data)

    async def verify_pair(self, first: bytes, second: bytes) -> PairOutcome:
        return tasks.verify_pair_task(first, second)

    async def embed(self, data: bytes) -> EmbedOutcome:
        return tasks.embed_task(data)


def _make_settings(**overrides: object) -> Settings:
    base = Settings()
    return Settings(
        db_name=f"{base.db_name}_test",
        admin_api_key=ADMIN_KEY,
        workers=1,
        **overrides,  # type: ignore[arg-type]
    )


@pytest.fixture(scope="session")
def test_settings() -> Settings:
    return _make_settings()


async def _ensure_database(settings: Settings) -> None:
    connection = await asyncpg.connect(
        user=settings.db_user,
        password=settings.db_password.get_secret_value(),
        host=settings.db_host,
        port=settings.db_port,
        database=settings.db_name.removesuffix("_test"),
        timeout=5,
    )
    try:
        exists = await connection.fetchval(
            "SELECT 1 FROM pg_database WHERE datname = $1", settings.db_name
        )
        if not exists:
            await connection.execute(f'CREATE DATABASE "{settings.db_name}"')
    finally:
        await connection.close()


@pytest.fixture(scope="session", autouse=True)
def migrated_database(test_settings: Settings, request: pytest.FixtureRequest) -> None:
    """Create the test database (if needed) and migrate it, which also tests the migration."""
    try:
        asyncio.run(_ensure_database(test_settings))
    except (OSError, asyncpg.PostgresError) as exc:
        database_unavailable(
            f"PostgreSQL is not reachable (docker compose up db): {exc}",
            required=request.config.getoption("--require-db"),
        )
    config = Config("alembic.ini")
    config.attributes["database_url"] = test_settings.database_url
    command.upgrade(config, "head")


@pytest_asyncio.fixture(autouse=True)
async def clean_tables(test_settings: Settings) -> AsyncIterator[None]:
    yield
    engine = create_async_engine(test_settings.database_url, poolclass=NullPool)
    async with engine.begin() as connection:
        await connection.execute(
            text("TRUNCATE verifications, face_templates, subjects, api_clients CASCADE")
        )
    await engine.dispose()


@pytest_asyncio.fixture
async def app(test_settings: Settings) -> AsyncIterator[FastAPI]:
    application = create_app(test_settings, InlineRunner())
    async with application.router.lifespan_context(application):
        yield application


@pytest_asyncio.fixture
async def client(app: FastAPI) -> AsyncIterator[httpx.AsyncClient]:
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as http:
        yield http


async def create_client_key(http: httpx.AsyncClient, name: str = "tester") -> tuple[str, str]:
    """Create an API client through the admin API. Returns (client_id, api_key)."""
    response = await http.post(
        "/v1/admin/clients", json={"name": name}, headers={"X-Admin-Key": ADMIN_KEY}
    )
    assert response.status_code == 201, response.text
    body = response.json()
    return body["id"], body["api_key"]


@pytest_asyncio.fixture
async def api_key(client: httpx.AsyncClient) -> str:
    _, key = await create_client_key(client)
    return key
