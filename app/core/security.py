"""API key generation, hashing and the authentication dependencies."""

from __future__ import annotations

import hashlib
import hmac
import secrets
from typing import Annotated

from fastapi import Header, Request

from app.api.deps import SessionDep
from app.core.errors import AppError
from app.core.log import set_request_client
from app.core.rate_limit import RateLimiter, retry_after_header
from app.models import ApiClient
from app.repositories.clients import ClientRepository

KEY_PREFIX = "fva_"


def generate_api_key() -> str:
    return KEY_PREFIX + secrets.token_urlsafe(32)


def hash_api_key(key: str) -> str:
    return hashlib.sha256(key.encode()).hexdigest()


async def get_current_client(
    request: Request,
    session: SessionDep,
    x_api_key: Annotated[str | None, Header()] = None,
) -> ApiClient:
    """Resolve the calling client from ``X-API-Key``; reject unknown or disabled keys and
    clients over their request rate."""
    if not x_api_key:
        raise AppError("unauthorized", "Missing X-API-Key header")
    client = await ClientRepository(session).get_by_key_hash(hash_api_key(x_api_key))
    if client is None or not client.is_active:
        raise AppError("unauthorized", "Invalid or inactive API key")
    # End the read transaction now so the DB connection is not held while images are processed.
    await session.commit()
    set_request_client(str(client.id))
    limiter: RateLimiter | None = request.app.state.rate_limiter
    if limiter is not None and (wait := limiter.acquire(str(client.id))) is not None:
        raise AppError(
            "rate_limited",
            "Too many requests for this API key, slow down",
            {"limit_per_minute": request.app.state.settings.rate_limit_per_minute},
            headers=retry_after_header(wait),
        )
    return client


async def require_admin(
    request: Request,
    x_admin_key: Annotated[str | None, Header()] = None,
) -> None:
    """Allow only requests carrying the ``ADMIN_API_KEY``; disabled when it is unset."""
    expected = request.app.state.settings.admin_api_key
    if expected is None:
        raise AppError("not_found", "Not found")
    if not x_admin_key or not hmac.compare_digest(
        x_admin_key.encode(), expected.get_secret_value().encode()
    ):
        raise AppError("unauthorized", "Invalid admin key")
