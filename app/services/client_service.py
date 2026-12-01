from __future__ import annotations

import uuid
from typing import TYPE_CHECKING

from app.core.errors import AppError
from app.core.security import generate_api_key, hash_api_key
from app.repositories.clients import ClientRepository

if TYPE_CHECKING:
    from collections.abc import Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

    from app.models import ApiClient


class ClientService:
    """Creating clients and managing their API keys. Plain keys are never stored."""

    def __init__(self, session: AsyncSession) -> None:
        self._session = session
        self._repo = ClientRepository(session)

    async def create(self, name: str) -> tuple[ApiClient, str]:
        key = generate_api_key()
        client = await self._repo.create(name, hash_api_key(key))
        await self._session.commit()
        return client, key

    async def list_all(self) -> Sequence[ApiClient]:
        return await self._repo.list_all()

    async def set_active(self, client_id: uuid.UUID, *, is_active: bool) -> ApiClient:
        client = await self._get(client_id)
        client.is_active = is_active
        await self._session.commit()
        return client

    async def rotate_key(self, client_id: uuid.UUID) -> tuple[ApiClient, str]:
        client = await self._get(client_id)
        key = generate_api_key()
        client.api_key_hash = hash_api_key(key)
        await self._session.commit()
        return client, key

    async def _get(self, client_id: uuid.UUID) -> ApiClient:
        client = await self._repo.get(client_id)
        if client is None:
            raise AppError("not_found", "Client not found")
        return client
