"""Runs engine tasks outside the event loop, in a pool of worker processes."""

from __future__ import annotations

import asyncio
import logging
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from multiprocessing import get_context
from typing import TYPE_CHECKING, Protocol

from app.core.errors import AppError
from app.workers import tasks

if TYPE_CHECKING:
    from app.core.config import Settings
    from app.workers.results import DetectOutcome, EmbedOutcome, PairOutcome

logger = logging.getLogger(__name__)


class EngineRunner(Protocol):
    """What the services need from the engine layer."""

    async def start(self) -> None: ...

    async def shutdown(self) -> None: ...

    async def ping(self) -> tuple[str, str]: ...

    async def detect(self, data: bytes) -> DetectOutcome: ...

    async def verify_pair(self, first: bytes, second: bytes) -> PairOutcome: ...

    async def embed(self, data: bytes) -> EmbedOutcome: ...


class ProcessPoolRunner:
    """``ProcessPoolExecutor`` whose workers each load the engine once."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._pool: ProcessPoolExecutor | None = None
        self._in_flight = 0
        self._in_flight_bytes = 0

    @property
    def waiting(self) -> int:
        """Tasks submitted but not yet running (everything beyond the busy workers)."""
        return max(0, self._in_flight - self._settings.workers)

    def _create_pool(self) -> ProcessPoolExecutor:
        settings = self._settings
        return ProcessPoolExecutor(
            max_workers=settings.workers,
            mp_context=get_context("spawn"),
            initializer=tasks.init_worker,
            initargs=(
                settings.face_engine,
                settings.models_dir,
                {"largest_face_only": settings.largest_face_only},
            ),
        )

    async def start(self) -> None:
        self._pool = self._create_pool()
        # Fail fast if the models cannot be loaded, and warm up the workers.
        await asyncio.gather(*(self.ping() for _ in range(self._settings.workers)))

    def _replace_broken_pool(self, broken: ProcessPoolExecutor) -> None:
        """A worker died (out of memory, a crash in native code): the whole executor is
        unusable from then on, so start a fresh one. Only the first caller replaces it."""
        if self._pool is not broken:
            return
        logger.error("A worker process died; restarting the worker pool")
        self._pool = self._create_pool()
        broken.shutdown(wait=False, cancel_futures=True)

    async def shutdown(self) -> None:
        if self._pool is not None:
            pool, self._pool = self._pool, None
            await asyncio.to_thread(pool.shutdown, wait=True, cancel_futures=True)

    async def _run[T](self, function: object, *args: object, admit: bool = True) -> T:
        pool = self._pool
        if pool is None:
            raise RuntimeError("Worker pool is not started")
        size = sum(len(arg) for arg in args if isinstance(arg, bytes))
        if admit:
            self._admit(size)
        self._in_flight += 1
        self._in_flight_bytes += size
        try:
            loop = asyncio.get_running_loop()
            return await loop.run_in_executor(pool, function, *args)  # type: ignore[arg-type]
        except BrokenProcessPool as exc:
            self._replace_broken_pool(pool)
            raise AppError(
                "internal_error",
                "A worker process stopped while handling the request, retry it",
                status_code=500,
            ) from exc
        finally:
            self._in_flight -= 1
            self._in_flight_bytes -= size

    def _admit(self, size: int) -> None:
        """Refuse work beyond the queue: too many tasks, or too many image bytes in memory
        (each waiting task keeps its images until a worker takes it)."""
        settings = self._settings
        if self.waiting >= settings.max_queue:
            raise AppError(
                "server_busy",
                "The server is busy, retry shortly",
                {"queue_limit": settings.max_queue},
            )
        limit = settings.max_queue_mb * 1024 * 1024
        if self._in_flight and self._in_flight_bytes + size > limit:
            raise AppError(
                "server_busy",
                "The server is busy, retry shortly",
                {"queue_limit_mb": settings.max_queue_mb},
            )

    async def ping(self) -> tuple[str, str]:
        return await self._run(tasks.ping_task, admit=False)

    async def detect(self, data: bytes) -> DetectOutcome:
        return await self._run(tasks.detect_task, data)

    async def verify_pair(self, first: bytes, second: bytes) -> PairOutcome:
        return await self._run(tasks.verify_pair_task, first, second)

    async def embed(self, data: bytes) -> EmbedOutcome:
        return await self._run(tasks.embed_task, data)
