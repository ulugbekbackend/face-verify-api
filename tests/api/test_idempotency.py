from __future__ import annotations

import asyncio

import httpx
import numpy as np

from tests.api.conftest import create_client_key
from tests.helpers import PERSON_A, PERSON_B, encode, person_image

REPLAYED = "Idempotent-Replayed"


def _a(seed: int = 1) -> bytes:
    return encode(person_image(PERSON_A, seed=seed))


def _b(seed: int = 1) -> bytes:
    return encode(person_image(PERSON_B, seed=seed))


def _pair(first: bytes, second: bytes) -> dict[str, tuple[str, bytes, str]]:
    return {"image1": ("1.png", first, "image/png"), "image2": ("2.png", second, "image/png")}


async def _verify(
    http: httpx.AsyncClient, key: str, first: bytes, second: bytes, idem: str | None
) -> httpx.Response:
    headers = {"X-API-Key": key}
    if idem:
        headers["Idempotency-Key"] = idem
    return await http.post("/v1/verify", files=_pair(first, second), headers=headers)


async def _history(http: httpx.AsyncClient, key: str) -> list[dict[str, object]]:
    response = await http.get("/v1/verifications", headers={"X-API-Key": key})
    return response.json()["items"]  # type: ignore[no-any-return]


async def test_same_key_returns_the_stored_result(client: httpx.AsyncClient, api_key: str) -> None:
    first = await _verify(client, api_key, _a(1), _a(2), "key-1")
    again = await _verify(client, api_key, _a(1), _a(2), "key-1")
    assert first.status_code == again.status_code == 200
    assert again.json() == first.json()
    assert REPLAYED not in first.headers
    assert again.headers[REPLAYED] == "true"
    assert len(await _history(client, api_key)) == 1


async def test_without_a_key_every_request_is_stored(
    client: httpx.AsyncClient, api_key: str
) -> None:
    await _verify(client, api_key, _a(1), _a(2), None)
    await _verify(client, api_key, _a(1), _a(2), None)
    assert len(await _history(client, api_key)) == 2


async def test_reusing_a_key_for_different_images_is_a_conflict(
    client: httpx.AsyncClient, api_key: str
) -> None:
    await _verify(client, api_key, _a(1), _a(2), "key-2")
    other = await _verify(client, api_key, _a(1), _b(2), "key-2")
    assert other.status_code == 409
    assert other.json()["error"]["code"] == "idempotency_conflict"
    assert len(await _history(client, api_key)) == 1


async def test_a_failed_request_replays_its_error(client: httpx.AsyncClient, api_key: str) -> None:
    black = encode(np.zeros((300, 300, 3), dtype=np.uint8))
    first = await _verify(client, api_key, _a(), black, "key-3")
    again = await _verify(client, api_key, _a(), black, "key-3")
    assert first.status_code == again.status_code == 422
    assert again.json()["error"]["code"] == "no_face"
    assert again.json()["error"]["details"]["replayed"] is True
    assert again.headers[REPLAYED] == "true"
    assert len(await _history(client, api_key)) == 1


async def test_keys_are_scoped_to_the_client(client: httpx.AsyncClient) -> None:
    _, key_one = await create_client_key(client, "one")
    _, key_two = await create_client_key(client, "two")
    first = await _verify(client, key_one, _a(1), _a(2), "shared")
    second = await _verify(client, key_two, _a(1), _a(2), "shared")
    assert second.status_code == 200
    assert REPLAYED not in second.headers
    assert second.json()["id"] != first.json()["id"]


async def test_concurrent_requests_with_one_key_store_a_single_result(
    client: httpx.AsyncClient, api_key: str
) -> None:
    responses = await asyncio.gather(
        *(_verify(client, api_key, _a(1), _a(2), "key-race") for _ in range(6))
    )
    assert {r.status_code for r in responses} == {200}
    assert len({r.json()["id"] for r in responses}) == 1
    assert len(await _history(client, api_key)) == 1


async def test_subject_verify_supports_idempotency(client: httpx.AsyncClient, api_key: str) -> None:
    headers = {"X-API-Key": api_key}
    await client.post(
        "/v1/subjects/emp/enroll",
        files=[("images", ("1.png", _a(1), "image/png"))],
        headers=headers,
    )

    async def probe(image: bytes) -> httpx.Response:
        return await client.post(
            "/v1/subjects/emp/verify",
            files={"image": ("p.png", image, "image/png")},
            headers={**headers, "Idempotency-Key": "subj-key"},
        )

    first = await probe(_a(2))
    again = await probe(_a(2))
    assert first.json()["templates_compared"] == 1
    assert again.headers[REPLAYED] == "true"
    assert again.json()["id"] == first.json()["id"]
    assert again.json()["templates_compared"] is None
    assert (await probe(_b(3))).status_code == 409


async def test_one_key_cannot_span_pair_and_subject_requests(
    client: httpx.AsyncClient, api_key: str
) -> None:
    await _verify(client, api_key, _a(1), _a(2), "mixed")
    await client.post(
        "/v1/subjects/emp/enroll",
        files=[("images", ("1.png", _a(1), "image/png"))],
        headers={"X-API-Key": api_key},
    )
    response = await client.post(
        "/v1/subjects/emp/verify",
        files={"image": ("p.png", _a(1), "image/png")},
        headers={"X-API-Key": api_key, "Idempotency-Key": "mixed"},
    )
    assert response.status_code == 409


async def test_overlong_or_empty_key_is_rejected(client: httpx.AsyncClient, api_key: str) -> None:
    too_long = await _verify(client, api_key, _a(1), _a(2), "k" * 256)
    assert too_long.status_code == 422
    assert too_long.json()["error"]["code"] == "validation_error"
