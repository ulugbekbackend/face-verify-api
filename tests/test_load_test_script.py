from __future__ import annotations

import asyncio
import importlib.util
import sys
from pathlib import Path

import httpx
import pytest

_spec = importlib.util.spec_from_file_location(
    "load_test", Path(__file__).resolve().parent.parent / "scripts" / "load_test.py"
)
assert _spec is not None
assert _spec.loader is not None
load_test = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = load_test  # dataclasses look the module up here
_spec.loader.exec_module(load_test)


def test_percentile_picks_the_expected_value() -> None:
    values = [float(v) for v in range(1, 101)]
    assert load_test.percentile(values, 50) in (50.0, 51.0)
    assert load_test.percentile(values, 95) == 95.0
    assert load_test.percentile([7.0], 95) == 7.0


def test_summary_counts_statuses_and_busy_responses() -> None:
    results = [
        load_test.Result("200", 100.0, 0),
        load_test.Result("200", 300.0, 2),
        load_test.Result("500", 200.0, 0),
    ]
    summary = load_test.summarize(results, wall_seconds=1.5)
    assert summary["requests"] == 3
    assert summary["requests_per_second"] == 2.0
    assert summary["status_codes"] == {"200": 2, "500": 1}
    assert summary["busy_503_seen"] == 2
    assert summary["network_retries"] == 0
    assert summary["max_ms"] == 300.0
    assert not load_test.all_succeeded(results)
    assert load_test.all_succeeded(results[:2])
    assert not load_test.all_succeeded([])


async def _no_sleep(seconds: float) -> None:
    return None


async def _send(handler: object, retries: int = 5) -> object:
    transport = httpx.MockTransport(handler)  # type: ignore[arg-type]
    async with httpx.AsyncClient(transport=transport) as http:
        return await load_test._one(
            http, "http://test/v1/verify", {}, (b"a", b"b"), asyncio.Semaphore(1), retries
        )


async def test_a_503_is_retried_after_the_advertised_delay() -> None:
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if calls["n"] <= 2:
            return httpx.Response(503, headers={"Retry-After": "0"})
        return httpx.Response(200, json={})

    result = await _send(handler)
    assert result.status == "200"  # type: ignore[attr-defined]
    assert result.busy_responses == 2  # type: ignore[attr-defined]


async def test_gives_up_after_the_retry_limit() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(503, headers={"Retry-After": "0"})

    result = await _send(handler, retries=2)
    assert result.status == "503"  # type: ignore[attr-defined]
    assert result.busy_responses == 2  # type: ignore[attr-defined]


async def test_persistent_network_errors_are_reported_not_raised(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(load_test.asyncio, "sleep", _no_sleep)

    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused")

    result = await _send(handler, retries=2)
    assert result.status == "error:ConnectError"  # type: ignore[attr-defined]
    assert result.network_retries == 2  # type: ignore[attr-defined]


async def test_a_dropped_connection_is_retried_with_the_same_idempotency_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(load_test.asyncio, "sleep", _no_sleep)
    keys: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        keys.append(request.headers["Idempotency-Key"])
        if len(keys) == 1:
            raise httpx.ReadError("reset by peer")
        return httpx.Response(200, json={})

    result = await _send(handler)
    assert result.status == "200"  # type: ignore[attr-defined]
    assert result.network_retries == 1  # type: ignore[attr-defined]
    assert len(keys) == 2
    assert keys[0] == keys[1]


async def test_each_logical_request_gets_its_own_key() -> None:
    keys: set[str] = set()

    def handler(request: httpx.Request) -> httpx.Response:
        keys.add(request.headers["Idempotency-Key"])
        return httpx.Response(200, json={})

    await _send(handler)
    await _send(handler)
    assert len(keys) == 2


@pytest.mark.parametrize("header", ["abc", ""])
async def test_a_bad_retry_after_falls_back_to_a_default(
    header: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    slept: list[float] = []

    async def fake_sleep(seconds: float) -> None:
        slept.append(seconds)

    monkeypatch.setattr(load_test.asyncio, "sleep", fake_sleep)
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if calls["n"] == 1:
            return httpx.Response(503, headers={"Retry-After": header})
        return httpx.Response(200, json={})

    await _send(handler)
    assert slept == [1.0]
