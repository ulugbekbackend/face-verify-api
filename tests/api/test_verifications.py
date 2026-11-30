from __future__ import annotations

import uuid

import httpx

from tests.api.conftest import create_client_key
from tests.helpers import PERSON_A, PERSON_B, encode, person_image


async def _make_verification(http: httpx.AsyncClient, key: str, other: bool = False) -> str:
    second = person_image(PERSON_B if other else PERSON_A, seed=2)
    response = await http.post(
        "/v1/verify",
        files={
            "image1": ("1.png", encode(person_image(PERSON_A, seed=1)), "image/png"),
            "image2": ("2.png", encode(second), "image/png"),
        },
        headers={"X-API-Key": key},
    )
    assert response.status_code == 200
    return str(response.json()["id"])


async def test_unknown_id_is_not_found(client: httpx.AsyncClient, api_key: str) -> None:
    response = await client.get(f"/v1/verifications/{uuid.uuid4()}", headers={"X-API-Key": api_key})
    assert response.status_code == 404
    assert response.json()["error"]["code"] == "not_found"


async def test_a_client_cannot_see_another_clients_results(client: httpx.AsyncClient) -> None:
    _, key_one = await create_client_key(client, "one")
    _, key_two = await create_client_key(client, "two")
    verification_id = await _make_verification(client, key_one)
    other = await client.get(f"/v1/verifications/{verification_id}", headers={"X-API-Key": key_two})
    assert other.status_code == 404
    listing = await client.get("/v1/verifications", headers={"X-API-Key": key_two})
    assert listing.json()["items"] == []


async def test_list_is_newest_first_and_filters_by_status(
    client: httpx.AsyncClient, api_key: str
) -> None:
    first = await _make_verification(client, api_key)
    second = await _make_verification(client, api_key, other=True)
    headers = {"X-API-Key": api_key}
    items = (await client.get("/v1/verifications", headers=headers)).json()["items"]
    assert [i["id"] for i in items] == [second, first]
    only_success = await client.get(
        "/v1/verifications", params={"status": "success"}, headers=headers
    )
    assert len(only_success.json()["items"]) == 2
    none = await client.get("/v1/verifications", params={"status": "no_face"}, headers=headers)
    assert none.json()["items"] == []


async def test_cursor_pagination_walks_all_items_once(
    client: httpx.AsyncClient, api_key: str
) -> None:
    created = [await _make_verification(client, api_key) for _ in range(5)]
    headers = {"X-API-Key": api_key}
    seen: list[str] = []
    cursor: str | None = None
    for _ in range(10):
        params: dict[str, str | int] = {"limit": 2}
        if cursor:
            params["cursor"] = cursor
        page = (await client.get("/v1/verifications", params=params, headers=headers)).json()
        seen += [item["id"] for item in page["items"]]
        cursor = page["next_cursor"]
        if cursor is None:
            break
    assert seen == list(reversed(created))


async def test_invalid_cursor_and_limit_are_validation_errors(
    client: httpx.AsyncClient, api_key: str
) -> None:
    headers = {"X-API-Key": api_key}
    bad_cursor = await client.get("/v1/verifications", params={"cursor": "###"}, headers=headers)
    assert bad_cursor.status_code == 422
    too_many = await client.get("/v1/verifications", params={"limit": 1000}, headers=headers)
    assert too_many.status_code == 422
