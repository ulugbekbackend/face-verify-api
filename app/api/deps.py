"""Shared FastAPI dependencies."""

from __future__ import annotations

from collections.abc import AsyncIterator
from typing import Annotated

from fastapi import Depends, Request
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import Settings
from app.storage.base import Storage
from app.workers.runner import EngineRunner


async def get_session(request: Request) -> AsyncIterator[AsyncSession]:
    async with request.app.state.sessionmaker() as session:
        yield session


def get_settings(request: Request) -> Settings:
    settings: Settings = request.app.state.settings
    return settings


def get_runner(request: Request) -> EngineRunner:
    runner: EngineRunner = request.app.state.runner
    return runner


def get_storage(request: Request) -> Storage | None:
    storage: Storage | None = request.app.state.storage
    return storage


SessionDep = Annotated[AsyncSession, Depends(get_session)]
SettingsDep = Annotated[Settings, Depends(get_settings)]
RunnerDep = Annotated[EngineRunner, Depends(get_runner)]
StorageDep = Annotated[Storage | None, Depends(get_storage)]
