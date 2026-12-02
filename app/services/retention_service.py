"""Removing stored verification photos that are older than ``RETENTION_DAYS``."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING

from app.repositories.verifications import VerificationRepository

if TYPE_CHECKING:
    from sqlalchemy.ext.asyncio import AsyncSession

    from app.storage.base import Storage

BATCH_SIZE = 500


class RetentionService:
    """Deletes old verification photos and forgets their keys; the check records stay.

    Reference photos of enrolled subjects are not touched: they live as long as the subject
    and are removed when the subject is re-enrolled or deleted.
    """

    def __init__(self, session: AsyncSession, storage: Storage) -> None:
        self._session = session
        self._storage = storage
        self._repo = VerificationRepository(session)

    async def purge_images(self, retention_days: int, now: datetime | None = None) -> int:
        """Return how many verifications had their photos removed."""
        cutoff = (now or datetime.now(UTC)) - timedelta(days=retention_days)
        purged = 0
        while batch := await self._repo.with_images_before(cutoff, BATCH_SIZE):
            for verification in batch:
                # Files first: a crash before the commit leaves keys whose files are
                # already gone, and the next run simply deletes them again.
                for key in (verification.image1_key, verification.image2_key):
                    if key:
                        await self._storage.delete(key)
                verification.image1_key = None
                verification.image2_key = None
            await self._session.commit()
            purged += len(batch)
        return purged
