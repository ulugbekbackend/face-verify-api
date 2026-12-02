from __future__ import annotations

import asyncio
from pathlib import Path
from typing import TYPE_CHECKING

import httpx
import numpy as np
import pytest
from sqlalchemy import update

from app.api.uploads import read_image
from app.api.v1 import subjects as subjects_router
from app.main import create_app
from app.models import FaceTemplate
from tests.api.conftest import InlineRunner, create_client_key
from tests.helpers import PERSON_A, PERSON_B, encode, person_image

if TYPE_CHECKING:
    from fastapi import FastAPI, UploadFile

    from app.core.config import Settings

ImageFile = tuple[str, tuple[str, bytes, str]]


def _files(*images: bytes, field: str = "images") -> list[ImageFile]:
    return [(field, (f"{i}.png", data, "image/png")) for i, data in enumerate(images)]


def _count_files(directory: Path) -> int:
    return sum(1 for _ in directory.iterdir())


def _a(seed: int = 1) -> bytes:
    return encode(person_image(PERSON_A, seed=seed))


def _b(seed: int = 1) -> bytes:
    return encode(person_image(PERSON_B, seed=seed))


async def _enroll(
    http: httpx.AsyncClient, key: str, subject: str, *images: bytes
) -> httpx.Response:
    return await http.post(
        f"/v1/subjects/{subject}/enroll", files=_files(*images), headers={"X-API-Key": key}
    )


async def _verify(http: httpx.AsyncClient, key: str, subject: str, image: bytes) -> httpx.Response:
    return await http.post(
        f"/v1/subjects/{subject}/verify",
        files=_files(image, field="image"),
        headers={"X-API-Key": key},
    )


async def test_enroll_verify_delete_flow(client: httpx.AsyncClient, api_key: str) -> None:
    enrolled = await _enroll(client, api_key, "emp-1", _a(1), _a(2))
    assert enrolled.status_code == 200
    body = enrolled.json()
    assert body["created"] is True
    assert body["external_id"] == "emp-1"
    assert len(body["templates"]) == 2
    assert body["templates"][0]["model_name"] == "fake"

    match = await _verify(client, api_key, "emp-1", _a(3))
    assert match.status_code == 200
    assert match.json()["decision"] == "match"
    assert match.json()["templates_compared"] == 2
    assert match.json()["subject_id"] == body["subject_id"]

    other = await _verify(client, api_key, "emp-1", _b())
    assert other.json()["decision"] == "no_match"

    deleted = await client.delete("/v1/subjects/emp-1", headers={"X-API-Key": api_key})
    assert deleted.status_code == 204
    gone = await _verify(client, api_key, "emp-1", _a(3))
    assert gone.status_code == 404
    assert gone.json()["error"]["code"] == "subject_not_found"


async def test_best_score_over_several_templates_is_used(
    client: httpx.AsyncClient, api_key: str
) -> None:
    await _enroll(client, api_key, "emp-2", _b(), _a())
    response = await _verify(client, api_key, "emp-2", _a(5))
    assert response.json()["decision"] == "match"


async def test_enrolling_again_replaces_the_references(
    client: httpx.AsyncClient, api_key: str
) -> None:
    await _enroll(client, api_key, "emp-3", _a(), _a(2))
    again = await _enroll(client, api_key, "emp-3", _b())
    assert again.json()["created"] is False
    assert len(again.json()["templates"]) == 1
    assert (await _verify(client, api_key, "emp-3", _a(3))).json()["decision"] == "no_match"
    assert (await _verify(client, api_key, "emp-3", _b(4))).json()["decision"] == "match"


async def test_enroll_needs_between_one_and_five_images(
    client: httpx.AsyncClient, api_key: str
) -> None:
    none = await client.post("/v1/subjects/emp-4/enroll", headers={"X-API-Key": api_key})
    assert none.status_code == 422
    six = await _enroll(client, api_key, "emp-4", *[_a(i) for i in range(6)])
    assert six.status_code == 422
    assert six.json()["error"]["code"] == "validation_error"


async def test_too_many_enroll_images_are_refused_before_reading(
    client: httpx.AsyncClient, api_key: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    reads = 0
    original = read_image

    async def counting_read(upload: UploadFile, max_bytes: int) -> bytes:
        nonlocal reads
        reads += 1
        return await original(upload, max_bytes)

    monkeypatch.setattr(subjects_router, "read_image", counting_read)
    response = await _enroll(client, api_key, "emp-4b", *[_a(i) for i in range(6)])
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "validation_error"
    assert reads == 0


async def test_enroll_is_all_or_nothing(client: httpx.AsyncClient, api_key: str) -> None:
    black = encode(np.zeros((300, 300, 3), dtype=np.uint8))
    response = await _enroll(client, api_key, "emp-5", _a(), black)
    assert response.status_code == 422
    error = response.json()["error"]
    assert error["code"] == "no_face"
    assert error["details"]["image"] == 2
    assert (await _verify(client, api_key, "emp-5", _a())).status_code == 404


async def test_unknown_subject_attempt_is_recorded(client: httpx.AsyncClient, api_key: str) -> None:
    response = await _verify(client, api_key, "nobody", _a())
    assert response.status_code == 404
    items = (await client.get("/v1/verifications", headers={"X-API-Key": api_key})).json()["items"]
    assert items[0]["status"] == "error"
    assert items[0]["error_code"] == "subject_not_found"
    assert items[0]["type"] == "subject"


async def test_bad_probe_photo_is_recorded_against_the_subject(
    client: httpx.AsyncClient, api_key: str
) -> None:
    await _enroll(client, api_key, "emp-6", _a())
    black = encode(np.zeros((300, 300, 3), dtype=np.uint8))
    response = await _verify(client, api_key, "emp-6", black)
    assert response.status_code == 422
    history = await client.get(
        "/v1/verifications", params={"subject": "emp-6"}, headers={"X-API-Key": api_key}
    )
    items = history.json()["items"]
    assert [i["status"] for i in items] == ["no_face"]
    assert items[0]["subject_id"] is not None


async def test_history_can_be_filtered_by_subject(client: httpx.AsyncClient, api_key: str) -> None:
    await _enroll(client, api_key, "emp-7", _a())
    await _enroll(client, api_key, "emp-8", _b())
    await _verify(client, api_key, "emp-7", _a(2))
    await _verify(client, api_key, "emp-8", _b(2))
    only = await client.get(
        "/v1/verifications", params={"subject": "emp-7"}, headers={"X-API-Key": api_key}
    )
    assert len(only.json()["items"]) == 1


async def test_model_mismatch_is_reported_and_recorded(
    client: httpx.AsyncClient, api_key: str, app: FastAPI
) -> None:
    await _enroll(client, api_key, "emp-9", _a())
    async with app.state.sessionmaker() as session:
        await session.execute(update(FaceTemplate).values(model_version="old-model"))
        await session.commit()
    response = await _verify(client, api_key, "emp-9", _a(2))
    assert response.status_code == 409
    error = response.json()["error"]
    assert error["code"] == "model_mismatch"
    assert error["details"]["current_model"] == "fake"
    items = (await client.get("/v1/verifications", headers={"X-API-Key": api_key})).json()["items"]
    assert items[0]["error_code"] == "model_mismatch"


async def test_subjects_are_private_to_their_client(client: httpx.AsyncClient) -> None:
    _, key_one = await create_client_key(client, "one")
    _, key_two = await create_client_key(client, "two")
    await _enroll(client, key_one, "shared-id", _a())
    assert (await _verify(client, key_two, "shared-id", _a())).status_code == 404
    assert (
        await client.delete("/v1/subjects/shared-id", headers={"X-API-Key": key_two})
    ).status_code == 404
    # the same external_id can belong to both clients
    assert (await _enroll(client, key_two, "shared-id", _b())).json()["created"] is True
    assert (await _verify(client, key_one, "shared-id", _a(2))).json()["decision"] == "match"


async def test_delete_unknown_subject_and_re_enroll_after_delete(
    client: httpx.AsyncClient, api_key: str
) -> None:
    headers = {"X-API-Key": api_key}
    assert (await client.delete("/v1/subjects/ghost", headers=headers)).status_code == 404
    await _enroll(client, api_key, "emp-10", _a())
    assert (await client.delete("/v1/subjects/emp-10", headers=headers)).status_code == 204
    assert (await client.delete("/v1/subjects/emp-10", headers=headers)).status_code == 404
    again = await _enroll(client, api_key, "emp-10", _b())
    assert again.status_code == 200
    assert again.json()["created"] is True


async def test_stored_images_are_removed_with_the_subject(
    test_settings: Settings, tmp_path: Path
) -> None:
    settings = test_settings.model_copy(update={"store_images": True, "storage_dir": str(tmp_path)})
    application = create_app(settings, InlineRunner())
    async with application.router.lifespan_context(application):
        transport = httpx.ASGITransport(app=application)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as http:
            _, key = await create_client_key(http)
            await _enroll(http, key, "emp-11", _a(1), _a(2))
            assert _count_files(tmp_path) == 2
            await _verify(http, key, "emp-11", _a(3))
            assert _count_files(tmp_path) == 3
            await http.delete("/v1/subjects/emp-11", headers={"X-API-Key": key})
            assert _count_files(tmp_path) == 0  # verification photos are biometric data too
            history = await http.get(
                "/v1/verifications", params={"subject": "emp-11"}, headers={"X-API-Key": key}
            )
            assert len(history.json()["items"]) == 1  # the record itself stays


@pytest.mark.parametrize("path", ["/v1/subjects/x/enroll", "/v1/subjects/x/verify"])
async def test_subject_endpoints_require_a_key(client: httpx.AsyncClient, path: str) -> None:
    response = await client.post(path, files=_files(_a(), field="image"))
    assert response.status_code == 401


async def test_too_long_external_id_is_a_validation_error(
    client: httpx.AsyncClient, api_key: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    longest = await _enroll(client, api_key, "x" * 255, _a())
    assert longest.status_code == 200

    async def no_embedding(self: InlineRunner, data: bytes) -> None:
        raise AssertionError("the photo must not be processed")

    monkeypatch.setattr(InlineRunner, "embed", no_embedding)
    long_id = "x" * 256
    enroll = await _enroll(client, api_key, long_id, _a())
    assert enroll.status_code == 422
    assert enroll.json()["error"]["code"] == "validation_error"
    assert (await _verify(client, api_key, long_id, _a())).status_code == 422
    history = await client.get(
        "/v1/verifications", params={"subject": long_id}, headers={"X-API-Key": api_key}
    )
    assert history.status_code == 422


async def test_concurrent_enrolls_replace_instead_of_adding(
    client: httpx.AsyncClient, api_key: str
) -> None:
    assert (await _enroll(client, api_key, "emp-race", _a(1))).status_code == 200
    for _ in range(5):
        two, three = await asyncio.gather(
            _enroll(client, api_key, "emp-race", _a(2), _a(3)),
            _enroll(client, api_key, "emp-race", _a(4), _a(5), _a(6)),
        )
        assert two.status_code == three.status_code == 200
        probe = await _verify(client, api_key, "emp-race", _a(7))
        # One enroll wins completely: never a mix of both (5 templates).
        assert probe.json()["templates_compared"] in (2, 3)
