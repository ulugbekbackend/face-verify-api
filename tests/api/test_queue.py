from __future__ import annotations

import asyncio
from pathlib import Path
from typing import TYPE_CHECKING

import httpx
import pytest
import pytest_asyncio

from app.core.errors import AppError
from app.main import create_app
from app.workers.runner import ProcessPoolRunner
from tests.api.conftest import InlineRunner, create_client_key
from tests.helpers import crash_worker, encode, person_image

if TYPE_CHECKING:
    from collections.abc import AsyncIterator

    from app.core.config import Settings
    from app.workers.results import DetectOutcome


class BusyRunner(InlineRunner):
    """A runner whose queue is always full."""

    async def detect(self, data: bytes) -> DetectOutcome:
        raise AppError("server_busy", "The server is busy, retry shortly", {"queue_limit": 1})


@pytest_asyncio.fixture
async def busy_client(test_settings: Settings) -> AsyncIterator[httpx.AsyncClient]:
    application = create_app(test_settings, BusyRunner())
    async with application.router.lifespan_context(application):
        transport = httpx.ASGITransport(app=application)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as http:
            yield http


async def test_full_queue_answers_503_with_retry_after(busy_client: httpx.AsyncClient) -> None:
    _, key = await create_client_key(busy_client)
    files = {"image": ("a.png", encode(person_image()), "image/png")}
    response = await busy_client.post("/v1/detect", files=files, headers={"X-API-Key": key})
    assert response.status_code == 503
    assert response.headers["Retry-After"] == "1"
    assert response.json()["error"]["code"] == "server_busy"


@pytest.mark.skipif(not Path("models").is_dir(), reason="models are not downloaded")
async def test_real_worker_pool_rejects_requests_beyond_the_queue(test_settings: Settings) -> None:
    settings = test_settings.model_copy(
        update={"workers": 1, "max_queue": 1, "models_dir": "models"}
    )
    runner = ProcessPoolRunner(settings)
    await runner.start()
    try:
        data = encode(person_image())
        results = await asyncio.gather(
            *(runner.detect(data) for _ in range(8)), return_exceptions=True
        )
        rejected = [r for r in results if isinstance(r, AppError)]
        served = [r for r in results if not isinstance(r, BaseException)]
        assert len(served) == 2  # one running + one waiting
        assert len(rejected) == 6
        assert all(r.code == "server_busy" for r in rejected)
        assert runner.waiting == 0
        assert (await runner.detect(data)).error is None  # recovers once the queue drains
        assert (await runner.ping())[0] == "sface"
    finally:
        await runner.shutdown()


@pytest.mark.skipif(not Path("models").is_dir(), reason="models are not downloaded")
async def test_ping_is_not_rejected_when_the_queue_is_full(test_settings: Settings) -> None:
    settings = test_settings.model_copy(
        update={"workers": 1, "max_queue": 1, "models_dir": "models"}
    )
    runner = ProcessPoolRunner(settings)
    await runner.start()
    try:
        data = encode(person_image())
        jobs = [asyncio.ensure_future(runner.detect(data)) for _ in range(2)]
        await asyncio.sleep(0)
        assert (await runner.ping())[0] == "sface"
        await asyncio.gather(*jobs, return_exceptions=True)
    finally:
        await runner.shutdown()


@pytest.mark.skipif(not Path("models").is_dir(), reason="models are not downloaded")
async def test_pool_is_restarted_after_a_worker_dies(test_settings: Settings) -> None:
    settings = test_settings.model_copy(update={"workers": 1, "models_dir": "models"})
    runner = ProcessPoolRunner(settings)
    await runner.start()
    try:
        with pytest.raises(AppError) as crashed:
            await runner._run(crash_worker)
        assert crashed.value.code == "internal_error"
        assert crashed.value.status_code == 500
        # Without the restart every later request would fail with BrokenProcessPool.
        assert (await runner.detect(encode(person_image()))).error is None
        assert (await runner.ping())[0] == "sface"
    finally:
        await runner.shutdown()


@pytest.mark.skipif(not Path("models").is_dir(), reason="models are not downloaded")
async def test_queue_is_limited_by_the_image_bytes_it_holds(test_settings: Settings) -> None:
    settings = test_settings.model_copy(
        update={"workers": 1, "max_queue": 100, "max_queue_mb": 1, "models_dir": "models"}
    )
    runner = ProcessPoolRunner(settings)
    await runner.start()
    try:
        data = encode(person_image())
        assert 200_000 < len(data) < 512 * 1024
        per_mb = (1024 * 1024) // len(data)
        results = await asyncio.gather(
            *(runner.detect(data) for _ in range(per_mb + 4)), return_exceptions=True
        )
        rejected = [r for r in results if isinstance(r, AppError)]
        served = [r for r in results if not isinstance(r, BaseException)]
        assert len(served) == per_mb
        assert len(rejected) == 4
        assert all(r.details == {"queue_limit_mb": 1} for r in rejected)
        # A task bigger than the limit still runs when nothing else is in flight.
        oversized = data + b"\0" * (1024 * 1024)
        assert (await runner.detect(oversized)).model_name == "sface"
    finally:
        await runner.shutdown()
