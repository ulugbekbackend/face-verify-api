from __future__ import annotations

import asyncio
import hashlib
import time
from typing import TYPE_CHECKING, NoReturn

import numpy as np

from app.core.config import MAX_ENROLL_IMAGES
from app.core.errors import AppError
from app.models import FaceTemplate, Verification
from app.repositories.subjects import SubjectRepository
from app.repositories.verifications import VerificationRepository
from app.schemas.subject import EnrollResponse, SubjectVerifyResponse, TemplateOut
from app.services.decision import decide
from app.services.idempotency import check_same_request, replayed_error
from app.services.verify_service import FACE_STATUSES

if TYPE_CHECKING:
    import uuid

    from sqlalchemy.ext.asyncio import AsyncSession

    from app.core.config import Settings
    from app.storage.base import Storage
    from app.workers.runner import EngineRunner


class SubjectService:
    """Enrolling reference faces for a subject and verifying a photo against them."""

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
        self._subjects = SubjectRepository(session)
        self._verifications = VerificationRepository(session)

    @property
    def _store_images(self) -> bool:
        return self._storage is not None and self._settings.store_images

    async def enroll(
        self, client_id: uuid.UUID, external_id: str, images: list[bytes]
    ) -> EnrollResponse:
        """Create or replace the subject's reference faces (all images pass, or none are saved)."""
        if not 1 <= len(images) <= MAX_ENROLL_IMAGES:
            raise AppError("validation_error", f"Send between 1 and {MAX_ENROLL_IMAGES} images")
        outcomes = await asyncio.gather(*(self._runner.embed(data) for data in images))
        for index, outcome in enumerate(outcomes, start=1):
            if outcome.error is not None:
                raise AppError(
                    outcome.error.code,
                    outcome.error.message,
                    {**outcome.error.details, "image": index},
                )

        subject, created = await self._subjects.get_or_create(client_id, external_id)
        old_keys = [] if created else await self._subjects.delete_templates(subject.id)
        templates = []
        new_keys: list[str] = []
        try:
            for data, outcome in zip(images, outcomes, strict=True):
                if outcome.embedding is None:
                    raise AppError("internal_error", "Embedding is missing")
                key = None
                if self._store_images and self._storage:
                    key = await self._storage.save(data)
                    new_keys.append(key)
                templates.append(
                    FaceTemplate(
                        subject_id=subject.id,
                        embedding=outcome.embedding,
                        model_name=outcome.model_name,
                        model_version=outcome.model_version,
                        quality_score=outcome.quality_score,
                        image_key=key,
                    )
                )
            await self._subjects.add_templates(templates)
            await self._session.commit()
        except BaseException:
            await self._delete_files(new_keys)  # nothing was saved, so drop the new files
            raise
        await self._delete_files(old_keys)
        return EnrollResponse(
            subject_id=subject.id,
            external_id=external_id,
            created=created,
            templates=[TemplateOut.model_validate(t) for t in templates],
        )

    async def verify(
        self,
        client_id: uuid.UUID,
        external_id: str,
        data: bytes,
        idempotency_key: str | None = None,
    ) -> tuple[SubjectVerifyResponse, bool]:
        """Compare one photo with the subject's references; the best score wins.

        Returns the result and whether it is a replay of an earlier request.
        """
        image_hash = hashlib.sha256(data).hexdigest()
        if idempotency_key:
            existing = await self._verifications.get_by_idempotency_key(client_id, idempotency_key)
            if existing is not None:
                return self._replay(existing, image_hash), True

        started = time.perf_counter()
        verification = Verification(
            client_id=client_id,
            type="subject",
            image1_sha256=image_hash,
            idempotency_key=idempotency_key or None,
        )

        subject = await self._subjects.get_active(client_id, external_id)
        if subject is None:
            await self._fail(verification, started, "subject_not_found", "Subject not found")
        verification.subject_id = subject.id
        subject_id = subject.id
        await self._session.commit()  # do not hold a DB connection while the image is processed

        outcome = await self._runner.embed(data)
        verification.model_name = outcome.model_name
        verification.model_version = outcome.model_version
        if outcome.error is not None or outcome.embedding is None:
            error = outcome.error
            await self._fail(
                verification,
                started,
                error.code if error else "internal_error",
                error.message if error else "Embedding failed",
                error.details if error else None,
            )

        templates = await self._subjects.templates(subject_id)
        compatible = [
            t
            for t in templates
            if (t.model_name, t.model_version) == (outcome.model_name, outcome.model_version)
        ]
        if not compatible:
            await self._fail(
                verification,
                started,
                "model_mismatch",
                "The subject was enrolled with a different model; enroll again",
                {
                    "current_model": outcome.model_name,
                    "enrolled_models": sorted(
                        {f"{t.model_name}:{t.model_version}" for t in templates}
                    ),
                },
            )

        probe = np.frombuffer(outcome.embedding, dtype=np.float32)
        score = max(
            float(np.dot(probe, np.frombuffer(t.embedding, dtype=np.float32))) for t in compatible
        )
        threshold = (
            self._settings.threshold
            if self._settings.threshold is not None
            else outcome.default_threshold
        )
        decision = decide(score, threshold, self._settings.review_margin)
        verification.status = "success"
        verification.score = score
        verification.threshold = threshold
        verification.decision = decision
        verification.is_match = decision == "match"
        verification.duration_ms = int((time.perf_counter() - started) * 1000)
        stored: list[str] = []
        try:
            if self._store_images and self._storage:
                verification.image1_key = await self._storage.save(data)
                stored.append(verification.image1_key)
            winner = await self._verifications.save(verification)
        except BaseException:
            await self._delete_files(stored)  # the row was not stored, so neither is the file
            raise
        if winner is not None:  # a concurrent request with the same key finished first
            await self._delete_files(stored)
            return self._replay(winner, image_hash), True
        return self._response(verification, templates_compared=len(compatible)), False

    async def delete(self, client_id: uuid.UUID, external_id: str) -> None:
        """Remove the subject's reference faces and every stored photo of them (references
        and verification photos), and mark the subject deleted. Check records stay."""
        subject = await self._subjects.get_active(client_id, external_id)
        if subject is None:
            raise AppError("subject_not_found", "Subject not found")
        keys = await self._subjects.delete_templates(subject.id)
        keys += await self._verifications.forget_subject_images(subject.id)
        await self._subjects.soft_delete(subject)
        await self._session.commit()
        await self._delete_files(keys)

    def _replay(self, existing: Verification, image_hash: str) -> SubjectVerifyResponse:
        check_same_request(existing, type="subject", image1_sha256=image_hash, image2_sha256=None)
        if existing.status != "success":
            raise replayed_error(existing)
        return self._response(existing)

    @staticmethod
    def _response(
        verification: Verification, templates_compared: int | None = None
    ) -> SubjectVerifyResponse:
        if verification.subject_id is None:
            raise AppError("internal_error", "Verification has no subject")
        return SubjectVerifyResponse(
            id=verification.id,
            subject_id=verification.subject_id,
            is_match=bool(verification.is_match),
            score=verification.score or 0.0,
            threshold=verification.threshold or 0.0,
            decision=verification.decision,
            model_name=verification.model_name or "",
            model_version=verification.model_version or "",
            duration_ms=verification.duration_ms,
            templates_compared=templates_compared,
        )

    async def _fail(
        self,
        verification: Verification,
        started: float,
        code: str,
        message: str,
        details: dict[str, object] | None = None,
    ) -> NoReturn:
        """Record the failed attempt, then raise it to the client."""
        verification.status = code if code in FACE_STATUSES else "error"
        verification.error_code = code
        verification.duration_ms = int((time.perf_counter() - started) * 1000)
        winner = await self._verifications.save(verification)
        if winner is not None:
            raise replayed_error(winner)
        raise AppError(code, message, details)

    async def _delete_files(self, keys: list[str]) -> None:
        if self._storage is not None:
            for key in keys:
                await self._storage.delete(key)
