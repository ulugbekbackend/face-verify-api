"""Stored photos must never outlive the database row that points to them."""

from __future__ import annotations

from typing import TYPE_CHECKING

import httpx
import pytest

from app.main import create_app
from app.repositories.subjects import SubjectRepository
from app.repositories.verifications import VerificationRepository
from tests.api.conftest import InlineRunner, create_client_key
from tests.helpers import PERSON_A, encode, person_image

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Sequence
    from pathlib import Path

    from app.core.config import Settings
    from app.models import FaceTemplate, Verification


def _names(directory: Path) -> list[str]:
    return sorted(path.name for path in directory.iterdir())


def _count_files(directory: Path) -> int:
    return len(_names(directory))


def _a(seed: int) -> bytes:
    return encode(person_image(PERSON_A, seed=seed))


def _pair() -> list[tuple[str, tuple[str, bytes, str]]]:
    return [("image1", ("a.png", _a(1), "image/png")), ("image2", ("b.png", _a(2), "image/png"))]


@pytest.fixture
async def storing_client(
    test_settings: Settings, tmp_path: Path
) -> AsyncIterator[httpx.AsyncClient]:
    settings = test_settings.model_copy(update={"store_images": True, "storage_dir": str(tmp_path)})
    app = create_app(settings, InlineRunner())
    async with app.router.lifespan_context(app):
        # Unhandled errors become a 500 response instead of being raised into the test.
        transport = httpx.ASGITransport(app=app, raise_app_exceptions=False)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as http:
            yield http


def _lose_the_first_lookup(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make the next request miss the stored key, as if a concurrent request with the same
    Idempotency-Key committed between its lookup and its insert."""
    original = VerificationRepository.get_by_idempotency_key
    calls = 0

    async def racing(
        self: VerificationRepository, client_id: object, key: str
    ) -> Verification | None:
        nonlocal calls
        calls += 1
        if calls == 1:
            return None
        return await original(self, client_id, key)  # type: ignore[arg-type]

    monkeypatch.setattr(VerificationRepository, "get_by_idempotency_key", racing)


async def test_pair_photos_of_a_losing_concurrent_request_are_removed(
    storing_client: httpx.AsyncClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, key = await create_client_key(storing_client)
    headers = {"X-API-Key": key, "Idempotency-Key": "same-key"}
    first = await storing_client.post("/v1/verify", files=_pair(), headers=headers)
    assert first.status_code == 200
    assert _count_files(tmp_path) == 2

    _lose_the_first_lookup(monkeypatch)
    second = await storing_client.post("/v1/verify", files=_pair(), headers=headers)
    assert second.status_code == 200
    assert second.headers["Idempotent-Replayed"] == "true"
    assert second.json()["id"] == first.json()["id"]
    assert _count_files(tmp_path) == 2


async def test_subject_probe_photo_of_a_losing_concurrent_request_is_removed(
    storing_client: httpx.AsyncClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, key = await create_client_key(storing_client)
    enroll = await storing_client.post(
        "/v1/subjects/emp-1/enroll",
        files=[("images", ("a.png", _a(1), "image/png"))],
        headers={"X-API-Key": key},
    )
    assert enroll.status_code == 200
    headers = {"X-API-Key": key, "Idempotency-Key": "probe-key"}
    probe = [("image", ("p.png", _a(3), "image/png"))]
    first = await storing_client.post("/v1/subjects/emp-1/verify", files=probe, headers=headers)
    assert first.status_code == 200
    assert _count_files(tmp_path) == 2

    _lose_the_first_lookup(monkeypatch)
    second = await storing_client.post("/v1/subjects/emp-1/verify", files=probe, headers=headers)
    assert second.status_code == 200
    assert second.headers["Idempotent-Replayed"] == "true"
    assert _count_files(tmp_path) == 2


async def test_photos_are_removed_when_the_row_cannot_be_saved(
    storing_client: httpx.AsyncClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, key = await create_client_key(storing_client)

    async def broken_save(self: VerificationRepository, verification: Verification) -> None:
        raise RuntimeError("database went away")

    monkeypatch.setattr(VerificationRepository, "save", broken_save)
    response = await storing_client.post("/v1/verify", files=_pair(), headers={"X-API-Key": key})
    assert response.status_code == 500
    assert _count_files(tmp_path) == 0


async def test_failed_enroll_keeps_the_old_photos_and_drops_the_new_ones(
    storing_client: httpx.AsyncClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, key = await create_client_key(storing_client)
    headers = {"X-API-Key": key}
    one = [("images", ("a.png", _a(1), "image/png"))]
    assert (
        await storing_client.post("/v1/subjects/emp-2/enroll", files=one, headers=headers)
    ).status_code == 200
    assert _count_files(tmp_path) == 1
    before = _names(tmp_path)

    async def broken_add(self: SubjectRepository, templates: Sequence[FaceTemplate]) -> None:
        raise RuntimeError("database went away")

    monkeypatch.setattr(SubjectRepository, "add_templates", broken_add)
    two = [("images", (f"{i}.png", _a(i + 5), "image/png")) for i in range(2)]
    response = await storing_client.post("/v1/subjects/emp-2/enroll", files=two, headers=headers)
    assert response.status_code == 500
    assert _names(tmp_path) == before
