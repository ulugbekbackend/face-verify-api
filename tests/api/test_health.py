from __future__ import annotations

from typing import TYPE_CHECKING

import httpx

from app.main import create_app
from tests.api.conftest import InlineRunner

if TYPE_CHECKING:
    from app.core.config import Settings


async def test_live_needs_no_key(client: httpx.AsyncClient) -> None:
    response = await client.get("/health/live")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


async def test_ready_reports_database_and_model(client: httpx.AsyncClient) -> None:
    response = await client.get("/health/ready")
    assert response.status_code == 200
    assert response.json()["model_name"] == "fake"


class DeadRunner(InlineRunner):
    async def ping(self) -> tuple[str, str]:
        raise ConnectionRefusedError("model host secret-internal-name refused")


async def test_ready_failure_does_not_leak_the_cause(test_settings: Settings) -> None:
    app = create_app(test_settings, DeadRunner())
    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as http:
            response = await http.get("/health/ready")
    assert response.status_code == 503
    assert response.json()["error"]["details"] == {}
    assert "ConnectionRefused" not in response.text
    assert "secret-internal-name" not in response.text


async def test_docs_can_be_switched_off(test_settings: Settings) -> None:
    settings = test_settings.model_copy(update={"docs_enabled": False})
    app = create_app(settings, InlineRunner())
    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as http:
            for path in ("/docs", "/redoc", "/openapi.json"):
                assert (await http.get(path)).status_code == 404


async def test_docs_are_served_by_default(client: httpx.AsyncClient) -> None:
    assert (await client.get("/openapi.json")).status_code == 200
    assert (await client.get("/docs")).status_code == 200
