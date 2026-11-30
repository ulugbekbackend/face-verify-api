from __future__ import annotations

import hashlib
import time
from typing import TYPE_CHECKING

from app.core.errors import AppError
from app.models import Verification
from app.repositories.verifications import VerificationRepository
from app.schemas.verify import VerifyResponse
from app.services.decision import decide
from app.services.idempotency import check_same_request, replayed_error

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
        self,
        client_id: uuid.UUID,
        first: bytes,
        second: bytes,
        idempotency_key: str | None = None,
    ) -> tuple[VerifyResponse, bool]:
        """Returns the result and whether it is a replay of an earlier request."""
        hash1 = hashlib.sha256(first).hexdigest()
        hash2 = hashlib.sha256(second).hexdigest()

        if idempotency_key:
            existing = await self._repo.get_by_idempotency_key(client_id, idempotency_key)
            if existing is not None:
                return self._replay(existing, hash1, hash2), True

        started = time.perf_counter()
        outcome = await self._runner.verify_pair(first, second)
        duration_ms = int((time.perf_counter() - started) * 1000)

        verification = Verification(
            client_id=client_id,
            type="pair",
            model_name=outcome.model_name,
            model_version=outcome.model_version,
            image1_sha256=hash1,
            image2_sha256=hash2,
            idempotency_key=idempotency_key or None,
            duration_ms=duration_ms,
        )
        if self._storage is not None and self._settings.store_images:
            verification.image1_key = await self._storage.save(first)
            verification.image2_key = await self._storage.save(second)

        failure: AppError | None = None
        if outcome.error is not None or outcome.score is None:
            error = outcome.error
            code = error.code if error else "internal_error"
            verification.status = code if code in FACE_STATUSES else "error"
            verification.error_code = code
            failure = AppError(
                code,
                error.message if error else "Verification failed",
                error.details if error else {},
            )
            threshold = None
        else:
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

        winner = await self._repo.save(verification)
        if winner is not None:  # a concurrent request with the same key finished first
            return self._replay(winner, hash1, hash2), True
        if failure is not None:
            raise failure
        return self._response(verification), False

    def _replay(self, existing: Verification, hash1: str, hash2: str) -> VerifyResponse:
        check_same_request(existing, type="pair", image1_sha256=hash1, image2_sha256=hash2)
        if existing.status != "success":
            raise replayed_error(existing)
        return self._response(existing)

    @staticmethod
    def _response(verification: Verification) -> VerifyResponse:
        return VerifyResponse(
            id=verification.id,
            is_match=bool(verification.is_match),
            score=verification.score or 0.0,
            threshold=verification.threshold or 0.0,
            decision=verification.decision,
            model_name=verification.model_name or "",
            model_version=verification.model_version or "",
            duration_ms=verification.duration_ms,
        )
