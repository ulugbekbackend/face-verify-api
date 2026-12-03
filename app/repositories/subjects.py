from __future__ import annotations

import uuid
from datetime import UTC, datetime
from typing import TYPE_CHECKING

from sqlalchemy import delete, select
from sqlalchemy.exc import IntegrityError

from app.models import FaceTemplate, Subject

if TYPE_CHECKING:
    from collections.abc import Sequence

    from sqlalchemy.ext.asyncio import AsyncSession


class SubjectRepository:
    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    async def get_active(
        self, client_id: uuid.UUID, external_id: str, *, lock: bool = False
    ) -> Subject | None:
        """The subject that is not deleted. ``lock`` holds its row until the transaction ends."""
        query = select(Subject).where(
            Subject.client_id == client_id,
            Subject.external_id == external_id,
            Subject.deleted_at.is_(None),
        )
        if lock:
            query = query.with_for_update()
        result = await self._session.execute(query)
        return result.scalar_one_or_none()

    async def get_or_create(self, client_id: uuid.UUID, external_id: str) -> tuple[Subject, bool]:
        """Return the active subject, creating it if needed, locked for this transaction.

        The lock makes concurrent enrolls of one subject run one after another, so the later
        one replaces the earlier one's templates instead of adding to them.
        """
        existing = await self.get_active(client_id, external_id, lock=True)
        if existing is not None:
            return existing, False
        try:
            async with self._session.begin_nested():
                subject = Subject(client_id=client_id, external_id=external_id)
                self._session.add(subject)
                await self._session.flush()
            return subject, True
        except IntegrityError:
            winner = await self.get_active(client_id, external_id, lock=True)
            if winner is None:
                raise
            return winner, False

    async def soft_delete(self, subject: Subject) -> None:
        subject.deleted_at = datetime.now(UTC)
        await self._session.flush()

    async def templates(self, subject_id: uuid.UUID) -> Sequence[FaceTemplate]:
        result = await self._session.execute(
            select(FaceTemplate)
            .where(FaceTemplate.subject_id == subject_id)
            .order_by(FaceTemplate.created_at, FaceTemplate.id)
        )
        return result.scalars().all()

    async def delete_templates(self, subject_id: uuid.UUID) -> list[str]:
        """Delete all templates of a subject. Returns the stored image keys to clean up."""
        keys = [t.image_key for t in await self.templates(subject_id) if t.image_key]
        await self._session.execute(
            delete(FaceTemplate).where(FaceTemplate.subject_id == subject_id)
        )
        return keys

    async def add_templates(self, templates: Sequence[FaceTemplate]) -> None:
        self._session.add_all(templates)
        await self._session.flush()
