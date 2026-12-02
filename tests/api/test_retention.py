from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING

import httpx
from sqlalchemy import select, update
from sqlalchemy.ext.asyncio import create_async_engine
from sqlalchemy.pool import NullPool

from app import cli
from app.main import create_app
from app.models import Verification
from tests.api.conftest import InlineRunner, create_client_key
from tests.helpers import PERSON_A, encode, person_image

if TYPE_CHECKING:
    from pathlib import Path

    import pytest

    from app.core.config import Settings


def _file_names(directory: Path) -> list[str]:
    return sorted(path.name for path in directory.iterdir())


async def _verify_pair(http: httpx.AsyncClient, key: str, seed: int) -> str:
    files = [
        ("image1", ("a.png", encode(person_image(PERSON_A, seed=seed)), "image/png")),
        ("image2", ("b.png", encode(person_image(PERSON_A, seed=seed + 100)), "image/png")),
    ]
    response = await http.post("/v1/verify", files=files, headers={"X-API-Key": key})
    assert response.status_code == 200, response.text
    verification_id: str = response.json()["id"]
    return verification_id


async def _age(settings: Settings, verification_id: str, days: int) -> None:
    engine = create_async_engine(settings.database_url, poolclass=NullPool)
    async with engine.begin() as connection:
        await connection.execute(
            update(Verification)
            .where(Verification.id == verification_id)
            .values(created_at=datetime.now(UTC) - timedelta(days=days))
        )
    await engine.dispose()


async def _keys(settings: Settings) -> dict[str, tuple[str | None, str | None]]:
    engine = create_async_engine(settings.database_url, poolclass=NullPool)
    async with engine.connect() as connection:
        rows = await connection.execute(
            select(Verification.id, Verification.image1_key, Verification.image2_key)
        )
        keys = {str(row.id): (row.image1_key, row.image2_key) for row in rows}
    await engine.dispose()
    return keys


async def test_purge_removes_only_old_verification_photos(
    test_settings: Settings, tmp_path: Path
) -> None:
    settings = test_settings.model_copy(
        update={"store_images": True, "storage_dir": str(tmp_path), "retention_days": 30}
    )
    app = create_app(settings, InlineRunner())
    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as http:
            _, key = await create_client_key(http)
            old = await _verify_pair(http, key, seed=1)
            recent = await _verify_pair(http, key, seed=2)
    await _age(settings, old, days=31)
    await _age(settings, recent, days=29)
    assert len(_file_names(tmp_path)) == 4

    assert await cli.purge_images(settings) == 1

    keys = await _keys(settings)
    assert keys[old] == (None, None)
    recent_keys = keys[recent]
    assert all(recent_keys)
    assert _file_names(tmp_path) == sorted(k for k in recent_keys if k)
    assert await cli.purge_images(settings) == 0  # nothing left to purge


def test_purge_command_reports_the_count(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], test_settings: Settings
) -> None:
    monkeypatch.setattr(cli, "get_settings", lambda: test_settings)
    cli.main(["purge-images"])
    assert "Purged photos of 0 verifications older than" in capsys.readouterr().out
