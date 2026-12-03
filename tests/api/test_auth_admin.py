from __future__ import annotations

import httpx
import pytest
from pydantic import ValidationError

from app.core.config import Settings
from tests.api.conftest import ADMIN_KEY, create_client_key
from tests.helpers import encode, person_image

ADMIN = {"X-Admin-Key": ADMIN_KEY}


def _detect(http: httpx.AsyncClient, key: str | None) -> object:
    headers = {"X-API-Key": key} if key else {}
    files = {"image": ("a.png", encode(person_image()), "image/png")}
    return http.post("/v1/detect", files=files, headers=headers)


async def test_missing_key_is_unauthorized_with_uniform_error(client: httpx.AsyncClient) -> None:
    response = await _detect(client, None)  # type: ignore[misc]
    assert response.status_code == 401
    assert response.json()["error"]["code"] == "unauthorized"
    assert set(response.json()["error"]) == {"code", "message", "details"}


async def test_unknown_key_is_unauthorized(client: httpx.AsyncClient) -> None:
    response = await _detect(client, "fva_not-a-real-key")  # type: ignore[misc]
    assert response.status_code == 401


async def test_valid_key_works(client: httpx.AsyncClient, api_key: str) -> None:
    response = await _detect(client, api_key)  # type: ignore[misc]
    assert response.status_code == 200


async def test_admin_endpoints_need_admin_key(client: httpx.AsyncClient) -> None:
    assert (await client.get("/v1/admin/clients")).status_code == 401
    bad = await client.get("/v1/admin/clients", headers={"X-Admin-Key": "wrong"})
    assert bad.status_code == 401


async def test_client_key_does_not_open_admin(client: httpx.AsyncClient, api_key: str) -> None:
    response = await client.get("/v1/admin/clients", headers={"X-Admin-Key": api_key})
    assert response.status_code == 401


async def test_created_key_is_returned_once_and_stored_hashed(client: httpx.AsyncClient) -> None:
    client_id, key = await create_client_key(client)
    listing = await client.get("/v1/admin/clients", headers=ADMIN)
    assert listing.status_code == 200
    row = next(c for c in listing.json() if c["id"] == client_id)
    assert "api_key" not in row
    assert key.startswith("fva_")


async def test_disabled_client_is_rejected_and_can_be_re_enabled(
    client: httpx.AsyncClient,
) -> None:
    client_id, key = await create_client_key(client)
    off = await client.patch(
        f"/v1/admin/clients/{client_id}", json={"is_active": False}, headers=ADMIN
    )
    assert off.status_code == 200
    assert (await _detect(client, key)).status_code == 401  # type: ignore[misc]
    await client.patch(f"/v1/admin/clients/{client_id}", json={"is_active": True}, headers=ADMIN)
    assert (await _detect(client, key)).status_code == 200  # type: ignore[misc]


async def test_rotate_key_invalidates_the_old_one(client: httpx.AsyncClient) -> None:
    client_id, old_key = await create_client_key(client)
    rotated = await client.post(f"/v1/admin/clients/{client_id}/rotate-key", headers=ADMIN)
    assert rotated.status_code == 200
    new_key = rotated.json()["api_key"]
    assert new_key != old_key
    assert (await _detect(client, old_key)).status_code == 401  # type: ignore[misc]
    assert (await _detect(client, new_key)).status_code == 200  # type: ignore[misc]


async def test_unknown_client_id_is_not_found(client: httpx.AsyncClient) -> None:
    response = await client.post(
        "/v1/admin/clients/00000000-0000-0000-0000-000000000000/rotate-key", headers=ADMIN
    )
    assert response.status_code == 404
    assert response.json()["error"]["code"] == "not_found"


def test_a_short_admin_key_is_refused_at_startup() -> None:
    with pytest.raises(ValidationError, match="at least 32 characters"):
        Settings(admin_api_key="admin123")


def test_a_long_admin_key_or_none_is_accepted() -> None:
    key = "k" * 32
    settings = Settings(admin_api_key=key)
    assert settings.admin_api_key is not None
    assert settings.admin_api_key.get_secret_value() == key
    assert Settings(admin_api_key=None).admin_api_key is None
