from __future__ import annotations

import httpx
import numpy as np

from tests.helpers import PERSON_A, PERSON_B, encode, person_image


async def _verify(http: httpx.AsyncClient, key: str, first: bytes, second: bytes) -> httpx.Response:
    return await http.post(
        "/v1/verify",
        files={
            "image1": ("1.png", first, "image/png"),
            "image2": ("2.png", second, "image/png"),
        },
        headers={"X-API-Key": key},
    )


async def _history(http: httpx.AsyncClient, key: str, **params: str) -> list[dict[str, object]]:
    response = await http.get("/v1/verifications", params=params, headers={"X-API-Key": key})
    assert response.status_code == 200
    return response.json()["items"]  # type: ignore[no-any-return]


async def test_same_person_matches(client: httpx.AsyncClient, api_key: str) -> None:
    first = encode(person_image(PERSON_A, seed=1))
    second = encode(person_image(PERSON_A, seed=2))
    response = await _verify(client, api_key, first, second)
    assert response.status_code == 200
    body = response.json()
    assert body["is_match"] is True
    assert body["decision"] == "match"
    assert body["threshold"] == 0.5
    assert body["model_name"] == "fake"


async def test_different_people_do_not_match(client: httpx.AsyncClient, api_key: str) -> None:
    first = encode(person_image(PERSON_A))
    second = encode(person_image(PERSON_B))
    body = (await _verify(client, api_key, first, second)).json()
    assert body["is_match"] is False
    assert body["decision"] == "no_match"


async def test_successful_verification_is_stored(client: httpx.AsyncClient, api_key: str) -> None:
    response = await _verify(
        client,
        api_key,
        encode(person_image(PERSON_A, seed=1)),
        encode(person_image(PERSON_A, seed=2)),
    )
    stored = await client.get(
        f"/v1/verifications/{response.json()['id']}", headers={"X-API-Key": api_key}
    )
    assert stored.status_code == 200
    row = stored.json()
    assert row["status"] == "success"
    assert row["type"] == "pair"
    assert row["score"] == response.json()["score"]


async def test_failed_verification_is_stored_too(client: httpx.AsyncClient, api_key: str) -> None:
    black = encode(np.zeros((300, 300, 3), dtype=np.uint8))
    response = await _verify(client, api_key, encode(person_image()), black)
    assert response.status_code == 422
    error = response.json()["error"]
    assert error["code"] == "no_face"
    assert error["details"]["image"] == 2
    rows = await _history(client, api_key)
    assert len(rows) == 1
    assert rows[0]["status"] == "no_face"
    assert rows[0]["error_code"] == "no_face"
    assert rows[0]["score"] is None


async def test_multiple_faces_and_low_quality_are_recorded(
    client: httpx.AsyncClient, api_key: str
) -> None:
    good = encode(person_image())
    two_faces = await _verify(client, api_key, good, encode(person_image(width=640)))
    assert two_faces.json()["error"]["code"] == "multiple_faces"
    blurry = await _verify(client, api_key, encode(np.full((300, 300, 3), 128, np.uint8)), good)
    assert blurry.status_code == 422
    assert blurry.json()["error"]["code"] == "low_quality"
    assert "blurry" in blurry.json()["error"]["details"]["reasons"]
    statuses = {row["status"] for row in await _history(client, api_key)}
    assert statuses == {"multiple_faces", "low_quality"}


async def test_corrupt_image_is_recorded_as_error(client: httpx.AsyncClient, api_key: str) -> None:
    corrupt = b"\x89PNG\r\n\x1a\n" + b"garbage"
    response = await _verify(client, api_key, encode(person_image()), corrupt)
    assert response.status_code == 400
    rows = await _history(client, api_key)
    assert rows[0]["status"] == "error"
    assert rows[0]["error_code"] == "invalid_image"


async def test_non_image_upload_is_rejected_before_processing(
    client: httpx.AsyncClient, api_key: str
) -> None:
    response = await _verify(client, api_key, b"hello", encode(person_image()))
    assert response.status_code == 400
    assert await _history(client, api_key) == []


async def test_oversized_image_is_rejected(client: httpx.AsyncClient, api_key: str) -> None:
    too_big = b"\x89PNG\r\n\x1a\n" + b"0" * (5 * 1024 * 1024 + 1)
    response = await _verify(client, api_key, too_big, encode(person_image()))
    assert response.status_code == 413
    assert response.json()["error"]["code"] == "payload_too_large"
