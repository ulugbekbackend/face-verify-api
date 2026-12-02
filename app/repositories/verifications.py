from __future__ import annotations

import base64
import binascii
import json
import uuid
from dataclasses import dataclass
from datetime import datetime
from typing import TYPE_CHECKING

from sqlalchemy import or_, select, tuple_
from sqlalchemy.exc import IntegrityError

from app.core.errors import AppError
from app.models import Subject, Verification

if TYPE_CHECKING:
    from collections.abc import Sequence

    from sqlalchemy.ext.asyncio import AsyncSession


@dataclass(frozen=True)
class VerificationFilters:
    subject_external_id: str | None = None
    status: str | None = None
    type: str | None = None
    created_from: datetime | None = None
    created_to: datetime | None = None


@dataclass(frozen=True)
class Page:
    items: Sequence[Verification]
    next_cursor: str | None


def encode_cursor(created_at: datetime, item_id: uuid.UUID) -> str:
    raw = json.dumps({"t": created_at.isoformat(), "i": str(item_id)}).encode()
    return base64.urlsafe_b64encode(raw).decode()


def decode_cursor(cursor: str) -> tuple[datetime, uuid.UUID]:
    try:
        data = json.loads(base64.urlsafe_b64decode(cursor.encode()))
        return datetime.fromisoformat(data["t"]), uuid.UUID(data["i"])
    except (ValueError, KeyError, TypeError, binascii.Error) as exc:
        raise AppError("validation_error", "Invalid cursor") from exc


class VerificationRepository:
    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    async def add(self, verification: Verification) -> Verification:
        self._session.add(verification)
        await self._session.flush()
        return verification

    async def get_by_idempotency_key(self, client_id: uuid.UUID, key: str) -> Verification | None:
        result = await self._session.execute(
            select(Verification).where(
                Verification.client_id == client_id, Verification.idempotency_key == key
            )
        )
        return result.scalar_one_or_none()

    async def save(self, verification: Verification) -> Verification | None:
        """Store and commit. If the idempotency key was taken in the meantime (a concurrent
        request with the same key), nothing is stored and the winning row is returned."""
        self._session.add(verification)
        try:
            await self._session.commit()
        except IntegrityError:
            await self._session.rollback()
            if verification.idempotency_key is None:
                raise
            return await self.get_by_idempotency_key(
                verification.client_id, verification.idempotency_key
            )
        return None

    async def with_images_before(self, cutoff: datetime, limit: int) -> Sequence[Verification]:
        """Verifications made before ``cutoff`` that still reference stored photos."""
        result = await self._session.execute(
            select(Verification)
            .where(
                Verification.created_at < cutoff,
                or_(Verification.image1_key.is_not(None), Verification.image2_key.is_not(None)),
            )
            .order_by(Verification.created_at)
            .limit(limit)
        )
        return result.scalars().all()

    async def forget_subject_images(self, subject_id: uuid.UUID) -> list[str]:
        """Drop the photo keys of a subject's verifications. Returns the keys to delete."""
        result = await self._session.execute(
            select(Verification).where(
                Verification.subject_id == subject_id,
                or_(Verification.image1_key.is_not(None), Verification.image2_key.is_not(None)),
            )
        )
        keys: list[str] = []
        for verification in result.scalars():
            keys.extend(k for k in (verification.image1_key, verification.image2_key) if k)
            verification.image1_key = None
            verification.image2_key = None
        await self._session.flush()
        return keys

    async def get(self, client_id: uuid.UUID, verification_id: uuid.UUID) -> Verification | None:
        result = await self._session.execute(
            select(Verification).where(
                Verification.id == verification_id, Verification.client_id == client_id
            )
        )
        return result.scalar_one_or_none()

    async def list(
        self,
        client_id: uuid.UUID,
        filters: VerificationFilters,
        limit: int,
        cursor: str | None = None,
    ) -> Page:
        query = select(Verification).where(Verification.client_id == client_id)
        if filters.subject_external_id is not None:
            query = query.join(Subject, Verification.subject_id == Subject.id).where(
                Subject.external_id == filters.subject_external_id
            )
        if filters.status:
            query = query.where(Verification.status == filters.status)
        if filters.type:
            query = query.where(Verification.type == filters.type)
        if filters.created_from:
            query = query.where(Verification.created_at >= filters.created_from)
        if filters.created_to:
            query = query.where(Verification.created_at <= filters.created_to)
        if cursor:
            created_at, item_id = decode_cursor(cursor)
            query = query.where(
                tuple_(Verification.created_at, Verification.id) < tuple_(created_at, item_id)
            )
        query = query.order_by(Verification.created_at.desc(), Verification.id.desc()).limit(
            limit + 1
        )
        rows = (await self._session.execute(query)).scalars().all()
        items = rows[:limit]
        next_cursor = None
        if len(rows) > limit:
            last = items[-1]
            next_cursor = encode_cursor(last.created_at, last.id)
        return Page(items=items, next_cursor=next_cursor)
