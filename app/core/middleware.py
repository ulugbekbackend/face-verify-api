"""Request id propagation and access logging, as a plain ASGI middleware."""

from __future__ import annotations

import logging
import re
import time
import uuid
from typing import TYPE_CHECKING, Any

from starlette.datastructures import MutableHeaders
from starlette.exceptions import HTTPException

from app.core.errors import error_response
from app.core.log import REQUEST_ID_HEADER, request_id_var, request_state_var

if TYPE_CHECKING:
    from starlette.types import ASGIApp, Message, Receive, Scope, Send

logger = logging.getLogger("app.access")

_VALID_ID = re.compile(r"^[A-Za-z0-9._-]{1,128}$")


def _route_template(scope: Scope) -> str | None:
    """The matched route as a template ("/v1/subjects/{external_id}/verify") instead of the
    real path: an ``external_id`` is often personal data, such as an employee number.

    The route in the scope is the one of the innermost router, so its template is only the
    tail of the path; the router prefixes in front of it have no parameters here.
    """
    template = getattr(scope.get("route"), "path", None)
    if not isinstance(template, str):
        return None
    tail = template.count("/")
    head = scope["path"].split("/")[: -tail or None]
    return "/".join(head) + template


class RequestContextMiddleware:
    """Accept or create ``X-Request-ID``, echo it back and log one line per request."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        incoming = dict(scope["headers"]).get(REQUEST_ID_HEADER.lower().encode(), b"").decode()
        request_id = incoming if _VALID_ID.match(incoming) else uuid.uuid4().hex
        state: dict[str, Any] = {"client_id": None}
        request_id_var.set(request_id)
        request_state_var.set(state)
        started = time.perf_counter()
        status = 500

        async def send_with_id(message: Message) -> None:
            nonlocal status
            if message["type"] == "http.response.start":
                status = message["status"]
                MutableHeaders(scope=message)[REQUEST_ID_HEADER] = request_id
            await send(message)

        try:
            await self.app(scope, receive, send_with_id)
        finally:
            path = scope["path"]
            level = logging.DEBUG if path.startswith("/health/") else logging.INFO
            route = _route_template(scope)
            logger.log(
                level,
                "request",
                extra={
                    "fields": {
                        "method": scope["method"],
                        "path": route or path,
                        "status": status,
                        "duration_ms": int((time.perf_counter() - started) * 1000),
                        "client_id": state["client_id"],
                    }
                },
            )


class BodyTooLargeError(HTTPException):
    """Raised while the body is read; the app's error handler turns it into a 413."""

    def __init__(self) -> None:
        super().__init__(status_code=413, detail="Request body is too large")


class BodySizeLimitMiddleware:
    """Refuse request bodies above ``max_bytes`` before they are parsed or spooled to disk.

    FastAPI reads a multipart body before the route's dependencies (the API key check) run,
    so without this limit anyone could upload an unlimited amount of data.
    """

    def __init__(self, app: ASGIApp, max_bytes: int) -> None:
        self.app = app
        self.max_bytes = max_bytes

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        declared = dict(scope["headers"]).get(b"content-length")
        if declared is not None and declared.isdigit() and int(declared) > self.max_bytes:
            response = error_response(
                413,
                "payload_too_large",
                "Request body is too large",
                {"limit_bytes": self.max_bytes},
            )
            await response(scope, receive, send)
            return

        received = 0

        async def limited_receive() -> Message:
            nonlocal received
            message = await receive()
            if message["type"] == "http.request":
                received += len(message.get("body", b""))
                if received > self.max_bytes:
                    raise BodyTooLargeError
            return message

        await self.app(scope, limited_receive, send)
