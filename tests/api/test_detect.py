from __future__ import annotations

import httpx
import numpy as np

from tests.helpers import encode, person_image


async def _post(
    http: httpx.AsyncClient, key: str, data: bytes, name: str = "a.png"
) -> httpx.Response:
    return await http.post(
        "/v1/detect", files={"image": (name, data, "image/png")}, headers={"X-API-Key": key}
    )


async def test_detects_one_good_face(client: httpx.AsyncClient, api_key: str) -> None:
    response = await _post(client, api_key, encode(person_image()))
    assert response.status_code == 200
    body = response.json()
    assert len(body["faces"]) == 1
    assert body["faces"][0]["quality"]["ok"] is True
    assert body["model_name"] == "fake"


async def test_image_without_faces_returns_empty_list(
    client: httpx.AsyncClient, api_key: str
) -> None:
    black = np.zeros((300, 300, 3), dtype=np.uint8)
    response = await _post(client, api_key, encode(black))
    assert response.status_code == 200
    assert response.json()["faces"] == []


async def test_reports_every_face_in_the_image(client: httpx.AsyncClient, api_key: str) -> None:
    response = await _post(client, api_key, encode(person_image(width=640)))
    assert len(response.json()["faces"]) == 2


async def test_blurry_face_has_quality_reasons(client: httpx.AsyncClient, api_key: str) -> None:
    flat = np.full((300, 300, 3), 128, dtype=np.uint8)
    face = (await _post(client, api_key, encode(flat))).json()["faces"][0]
    assert face["quality"]["ok"] is False
    assert "blurry" in face["quality"]["reasons"]


async def test_non_image_bytes_are_rejected(client: httpx.AsyncClient, api_key: str) -> None:
    response = await _post(client, api_key, b"this is not an image", "a.txt")
    assert response.status_code == 400
    assert response.json()["error"]["code"] == "invalid_image"


async def test_corrupt_png_is_rejected(client: httpx.AsyncClient, api_key: str) -> None:
    corrupt = b"\x89PNG\r\n\x1a\n" + b"garbage"
    response = await _post(client, api_key, corrupt)
    assert response.status_code == 400
    assert response.json()["error"]["code"] == "invalid_image"


async def test_missing_file_is_a_validation_error(client: httpx.AsyncClient, api_key: str) -> None:
    response = await client.post("/v1/detect", headers={"X-API-Key": api_key})
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "validation_error"


async def test_boxes_of_a_large_photo_are_in_original_pixels(
    client: httpx.AsyncClient, api_key: str
) -> None:
    # The 3000 px wide JPEG is analysed at half size, the client still gets its own pixels.
    data = encode(person_image(width=3000), ".jpg")
    response = await client.post(
        "/v1/detect", files={"image": ("a.jpg", data, "image/jpeg")}, headers={"X-API-Key": api_key}
    )
    assert response.status_code == 200
    box = response.json()["faces"][0]["bbox"]
    assert box == {"x": 100, "y": 100, "width": 240, "height": 240}
