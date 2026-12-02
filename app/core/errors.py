"""Uniform error responses: ``{"error": {"code", "message", "details"}}``."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any

from fastapi import Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from app.core.log import REQUEST_ID_HEADER, request_id_var

if TYPE_CHECKING:
    from fastapi import FastAPI

logger = logging.getLogger(__name__)

STATUS_BY_CODE: dict[str, int] = {
    "no_face": 422,
    "multiple_faces": 422,
    "low_quality": 422,
    "invalid_image": 400,
    "payload_too_large": 413,
    "validation_error": 422,
    "subject_not_found": 404,
    "not_found": 404,
    "model_mismatch": 409,
    "idempotency_conflict": 409,
    "unauthorized": 401,
    "rate_limited": 429,
    "server_busy": 503,
    "internal_error": 500,
}


class AppError(Exception):
    """An error that is returned to the client in the uniform format."""

    def __init__(
        self,
        code: str,
        message: str,
        details: dict[str, Any] | None = None,
        status_code: int | None = None,
        headers: dict[str, str] | None = None,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.details = details or {}
        self.status_code = status_code or STATUS_BY_CODE.get(code, 400)
        self.headers = headers or {}


def error_response(
    status_code: int,
    code: str,
    message: str,
    details: dict[str, Any] | None = None,
    headers: dict[str, str] | None = None,
) -> JSONResponse:
    body = {"error": {"code": code, "message": message, "details": details or {}}}
    all_headers = {REQUEST_ID_HEADER: request_id_var.get(), **(headers or {})}
    return JSONResponse(status_code=status_code, content=body, headers=all_headers)


def register_error_handlers(app: FastAPI) -> None:
    @app.exception_handler(AppError)
    async def _app_error(_: Request, exc: AppError) -> JSONResponse:
        headers = dict(exc.headers)
        if exc.code == "server_busy":
            headers.setdefault("Retry-After", "1")
        return error_response(exc.status_code, exc.code, exc.message, exc.details, headers)

    @app.exception_handler(RequestValidationError)
    async def _validation_error(_: Request, exc: RequestValidationError) -> JSONResponse:
        errors = [
            {"field": ".".join(str(p) for p in err["loc"]), "message": err["msg"]}
            for err in exc.errors()
        ]
        return error_response(
            422, "validation_error", "Request validation failed", {"errors": errors}
        )

    @app.exception_handler(StarletteHTTPException)
    async def _http_error(_: Request, exc: StarletteHTTPException) -> JSONResponse:
        code = {404: "not_found", 413: "payload_too_large"}.get(exc.status_code, "http_error")
        return error_response(exc.status_code, code, str(exc.detail))

    @app.exception_handler(Exception)
    async def _unhandled(_: Request, exc: Exception) -> JSONResponse:
        logger.exception("Unhandled error", exc_info=exc)
        return error_response(500, "internal_error", "Internal server error")
