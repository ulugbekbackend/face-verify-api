from __future__ import annotations

from typing import Protocol


class Storage(Protocol):
    """Image storage. ``LocalStorage`` today; an object store (MinIO) later."""

    async def save(self, data: bytes, suffix: str = ".jpg") -> str:
        """Store bytes and return the key they can be fetched or deleted by."""
        ...

    async def delete(self, key: str) -> None: ...
