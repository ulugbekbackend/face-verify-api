from __future__ import annotations

import json
import logging
from typing import TYPE_CHECKING

import httpx
import pytest

from app.core.log import JsonFormatter, configure_logging, request_id_var
from tests.helpers import encode, person_image

if TYPE_CHECKING:
    from fastapi import FastAPI


async def test_a_request_id_is_generated_and_returned(client: httpx.AsyncClient) -> None:
    response = await client.get("/health/live")
    assert len(response.headers["X-Request-ID"]) == 32


async def test_a_valid_incoming_request_id_is_kept(client: httpx.AsyncClient) -> None:
    response = await client.get("/health/live", headers={"X-Request-ID": "trace-abc.123"})
    assert response.headers["X-Request-ID"] == "trace-abc.123"


@pytest.mark.parametrize("bad", ["has space", "semi;colon", "x" * 200])
async def test_an_invalid_incoming_request_id_is_replaced(
    client: httpx.AsyncClient, bad: str
) -> None:
    response = await client.get("/health/live", headers={"X-Request-ID": bad})
    assert response.headers["X-Request-ID"] != bad
    assert len(response.headers["X-Request-ID"]) == 32


async def test_error_responses_carry_the_request_id(client: httpx.AsyncClient) -> None:
    response = await client.get("/v1/verifications")
    assert response.status_code == 401
    assert response.headers["X-Request-ID"]


async def test_unhandled_errors_return_the_uniform_500(app: FastAPI) -> None:
    async def boom() -> None:
        raise RuntimeError("secret internal detail")

    app.add_api_route("/boom", boom)
    transport = httpx.ASGITransport(app=app, raise_app_exceptions=False)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as http:
        response = await http.get("/boom", headers={"X-Request-ID": "trace-500"})
    assert response.status_code == 500
    assert response.json()["error"]["code"] == "internal_error"
    assert "secret" not in response.text
    assert response.headers["X-Request-ID"] == "trace-500"


async def test_access_log_has_request_details_and_client_id(
    client: httpx.AsyncClient, api_key: str, caplog: pytest.LogCaptureFixture
) -> None:
    files = {"image": ("a.png", encode(person_image()), "image/png")}
    with caplog.at_level(logging.INFO, logger="app.access"):
        await client.post("/v1/detect", files=files, headers={"X-API-Key": api_key})
    record = next(r for r in caplog.records if r.name == "app.access")
    fields = record.fields  # type: ignore[attr-defined]
    assert fields["method"] == "POST"
    assert fields["path"] == "/v1/detect"
    assert fields["status"] == 200
    assert fields["client_id"] is not None
    assert fields["duration_ms"] >= 0


async def test_access_log_has_the_route_template_not_the_subject_id(
    client: httpx.AsyncClient, api_key: str, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level(logging.INFO, logger="app.access"):
        await client.delete("/v1/subjects/employee-4711", headers={"X-API-Key": api_key})
    record = next(r for r in caplog.records if r.name == "app.access")
    assert record.fields["path"] == "/v1/subjects/{external_id}"  # type: ignore[attr-defined]
    app_records = [r for r in caplog.records if r.name.startswith("app")]
    assert all("employee-4711" not in JsonFormatter().format(r) for r in app_records)


@pytest.mark.parametrize(
    ("method", "path", "template"),
    [
        ("POST", "/v1/subjects/emp-1/enroll", "/v1/subjects/{external_id}/enroll"),
        ("GET", "/v1/verifications/0d4f", "/v1/verifications/{verification_id}"),
        ("GET", "/v1/verifications", "/v1/verifications"),
        ("GET", "/health/live", "/health/live"),
    ],
)
async def test_access_log_templates_of_nested_routes(
    client: httpx.AsyncClient,
    caplog: pytest.LogCaptureFixture,
    method: str,
    path: str,
    template: str,
) -> None:
    with caplog.at_level(logging.DEBUG, logger="app.access"):
        await client.request(method, path)
    record = next(r for r in caplog.records if r.name == "app.access")
    assert record.fields["path"] == template  # type: ignore[attr-defined]


async def test_access_log_keeps_the_path_of_unknown_routes(
    client: httpx.AsyncClient, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level(logging.INFO, logger="app.access"):
        await client.get("/no/such/page")
    record = next(r for r in caplog.records if r.name == "app.access")
    assert record.fields["path"] == "/no/such/page"  # type: ignore[attr-defined]


async def test_access_log_never_contains_the_api_key(
    client: httpx.AsyncClient, api_key: str, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level(logging.DEBUG):
        await client.get("/v1/verifications", headers={"X-API-Key": api_key})
    formatter = JsonFormatter()
    assert all(api_key not in formatter.format(r) for r in caplog.records)


def test_json_formatter_outputs_one_json_object_with_context() -> None:
    token = request_id_var.set("req-1")
    try:
        record = logging.LogRecord("x", logging.WARNING, __file__, 1, "hello %s", ("there",), None)
        record.fields = {"status": 200}
        data = json.loads(JsonFormatter().format(record))
    finally:
        request_id_var.reset(token)
    assert data["message"] == "hello there"
    assert data["level"] == "WARNING"
    assert data["request_id"] == "req-1"
    assert data["status"] == 200
    assert "ts" in data


def test_json_formatter_includes_exceptions() -> None:
    try:
        raise ValueError("bad")
    except ValueError:
        import sys

        record = logging.LogRecord("x", logging.ERROR, __file__, 1, "failed", (), sys.exc_info())
    assert "ValueError: bad" in json.loads(JsonFormatter().format(record))["exception"]


def test_configure_logging_is_idempotent() -> None:
    configure_logging("INFO")
    configure_logging("DEBUG")
    ours = [
        h for h in logging.getLogger().handlers if getattr(h, "_face_verify_json_handler", False)
    ]
    assert len(ours) == 1
    assert logging.getLogger().level == logging.DEBUG
    configure_logging("INFO")
