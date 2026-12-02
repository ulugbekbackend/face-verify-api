from __future__ import annotations

from typing import TYPE_CHECKING

import httpx

from app.main import create_app
from tests.api.conftest import InlineRunner

if TYPE_CHECKING:
    from collections.abc import AsyncIterator

    from app.core.config import Settings

MB = 1024 * 1024


async def _post_without_key(settings: Settings, **kwargs: object) -> httpx.Response:
    app = create_app(settings, InlineRunner())
    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as http:
            return await http.post("/v1/verify", **kwargs)  # type: ignore[arg-type]


async def test_declared_oversized_body_is_refused_before_auth(test_settings: Settings) -> None:
    settings = test_settings.model_copy(update={"max_image_mb": 1})
    big = b"\xff\xd8\xff" + b"0" * (settings.max_request_bytes + 1)
    response = await _post_without_key(settings, files={"image1": ("a.jpg", big, "image/jpeg")})
    assert response.status_code == 413
    error = response.json()["error"]
    assert error["code"] == "payload_too_large"
    assert error["details"]["limit_bytes"] == settings.max_request_bytes
    assert response.headers["X-Request-ID"]


async def test_streamed_oversized_body_is_cut_off(test_settings: Settings) -> None:
    settings = test_settings.model_copy(update={"max_image_mb": 1})
    boundary = "xyz"
    total = settings.max_request_bytes + MB

    async def chunks() -> AsyncIterator[bytes]:
        yield (
            f'--{boundary}\r\nContent-Disposition: form-data; name="image1"; '
            'filename="a.jpg"\r\nContent-Type: image/jpeg\r\n\r\n'
        ).encode()
        for _ in range(total // (64 * 1024)):
            yield b"0" * (64 * 1024)

    response = await _post_without_key(
        settings,
        content=chunks(),
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
    )
    assert response.status_code == 413
    assert response.json()["error"]["code"] == "payload_too_large"
