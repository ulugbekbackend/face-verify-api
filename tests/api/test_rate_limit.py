from __future__ import annotations

from typing import TYPE_CHECKING

import httpx

from app.core.rate_limit import RateLimiter, retry_after_header
from app.main import create_app
from tests.api.conftest import InlineRunner, create_client_key
from tests.helpers import encode, person_image

if TYPE_CHECKING:
    from app.core.config import Settings


class FakeClock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


def test_bucket_allows_a_burst_then_refills_over_time() -> None:
    clock = FakeClock()
    limiter = RateLimiter(per_minute=3, clock=clock)
    assert [limiter.acquire("a") for _ in range(3)] == [None, None, None]
    wait = limiter.acquire("a")
    assert wait is not None
    assert 19 < wait <= 20  # one token every 20 s
    assert limiter.acquire("b") is None  # other keys have their own bucket
    clock.now = 20
    assert limiter.acquire("a") is None
    assert limiter.acquire("a") is not None


def test_retry_after_is_a_whole_number_of_seconds() -> None:
    assert retry_after_header(0.2) == {"Retry-After": "1"}
    assert retry_after_header(19.5) == {"Retry-After": "20"}


async def test_client_over_its_rate_gets_429(test_settings: Settings) -> None:
    settings = test_settings.model_copy(update={"rate_limit_per_minute": 2})
    app = create_app(settings, InlineRunner())
    files = {"image": ("a.png", encode(person_image()), "image/png")}
    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as http:
            _, first = await create_client_key(http, "first")
            _, second = await create_client_key(http, "second")
            for _ in range(2):
                ok = await http.post("/v1/detect", files=files, headers={"X-API-Key": first})
                assert ok.status_code == 200
            limited = await http.post("/v1/detect", files=files, headers={"X-API-Key": first})
            assert limited.status_code == 429
            assert limited.json()["error"]["code"] == "rate_limited"
            assert int(limited.headers["Retry-After"]) >= 1
            other = await http.post("/v1/detect", files=files, headers={"X-API-Key": second})
            assert other.status_code == 200


async def test_rate_limit_can_be_turned_off(test_settings: Settings) -> None:
    settings = test_settings.model_copy(update={"rate_limit_per_minute": 0})
    app = create_app(settings, InlineRunner())
    async with app.router.lifespan_context(app):
        assert app.state.rate_limiter is None
