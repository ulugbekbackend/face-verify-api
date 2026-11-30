from __future__ import annotations

import hashlib
import time
from typing import TYPE_CHECKING

from app.core.errors import AppError
from app.models import Verification
from app.repositories.verifications import VerificationRepository
from app.schemas.verify import VerifyResponse
from app.services.decision import decide

if TYPE_CHECKING:
    import uuid

    from sqlalchemy.ext.asyncio import AsyncSession

    from app.core.config import Settings
    from app.storage.base import Storage
    from app.workers.runner import EngineRunner

FACE_STATUSES = {"no_face", "multiple_faces", "low_quality"}


class VerifyService:
    """1:1 verification of two images. Every attempt, failed ones too, is stored."""

    def __init__(
        self,
        session: AsyncSession,
        runner: EngineRunner,
        settings: Settings,
        storage: Storage | None,
    ) -> None:
        self._session = session
        self._runner = runner
        self._settings = settings
        self._storage = storage
        self._repo = VerificationRepository(session)

    async def verify_pair(
        self, client_id: uuid.UUID, first: bytes, second: bytes
    ) -> VerifyResponse:
        started = time.perf_counter()
        outcome = await self._runner.verify_pair(first, second)
        duration_ms = int((time.perf_counter() - started) * 1000)

        verification = Verification(
            client_id=client_id,
            type="pair",
            model_name=outcome.model_name,
            model_version=outcome.model_version,
            image1_sha256=hashlib.sha256(first).hexdigest(),
            image2_sha256=hashlib.sha256(second).hexdigest(),
            duration_ms=duration_ms,
        )
        if self._storage is not None and self._settings.store_images:
            verification.image1_key = await self._storage.save(first)
            verification.image2_key = await self._storage.save(second)

        if outcome.error is not None or outcome.score is None:
            error = outcome.error
            code = error.code if error else "internal_error"
            verification.status = code if code in FACE_STATUSES else "error"
            verification.error_code = code
            await self._repo.add(verification)
            await self._session.commit()
            raise AppError(
                code,
                error.message if error else "Verification failed",
                error.details if error else {},
            )

        threshold = (
            self._settings.threshold
            if self._settings.threshold is not None
            else outcome.default_threshold
        )
        decision = decide(outcome.score, threshold, self._settings.review_margin)
        verification.status = "success"
        verification.score = outcome.score
        verification.threshold = threshold
        verification.decision = decision
        verification.is_match = decision == "match"
        await self._repo.add(verification)
        await self._session.commit()

        return VerifyResponse(
            id=verification.id,
            is_match=decision == "match",
            score=outcome.score,
            threshold=threshold,
            decision=decision,
            model_name=outcome.model_name,
            model_version=outcome.model_version,
            duration_ms=duration_ms,
        )
