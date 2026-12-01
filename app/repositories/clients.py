from __future__ import annotations

import uuid
from typing import TYPE_CHECKING

from sqlalchemy import select

from app.models import ApiClient

if TYPE_CHECKING:
    from collections.abc import Sequence

    from sqlalchemy.ext.asyncio import AsyncSession


class ClientRepository:
    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    async def create(self, name: str, key_hash: str) -> ApiClient:
        client = ApiClient(name=name, api_key_hash=key_hash)
        self._session.add(client)
        await self._session.flush()
        return client

    async def get(self, client_id: uuid.UUID) -> ApiClient | None:
        return await self._session.get(ApiClient, client_id)

    async def get_by_key_hash(self, key_hash: str) -> ApiClient | None:
        result = await self._session.execute(
            select(ApiClient).where(ApiClient.api_key_hash == key_hash)
        )
        return result.scalar_one_or_none()

    async def list_all(self) -> Sequence[ApiClient]:
        result = await self._session.execute(select(ApiClient).order_by(ApiClient.created_at))
        return result.scalars().all()
