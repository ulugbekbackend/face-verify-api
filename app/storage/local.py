from __future__ import annotations

import asyncio
import uuid
from pathlib import Path


class LocalStorage:
    """Stores files under a base directory. Blocking I/O runs in a thread."""

    def __init__(self, base_dir: str | Path) -> None:
        self._base = Path(base_dir)

    async def save(self, data: bytes, suffix: str = ".jpg") -> str:
        key = f"{uuid.uuid4().hex}{suffix}"
        await asyncio.to_thread(self._write, key, data)
        return key

    async def delete(self, key: str) -> None:
        await asyncio.to_thread(self._remove, key)

    def _write(self, key: str, data: bytes) -> None:
        self._base.mkdir(parents=True, exist_ok=True)
        (self._base / key).write_bytes(data)

    def _remove(self, key: str) -> None:
        (self._base / key).unlink(missing_ok=True)
