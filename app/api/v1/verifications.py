from __future__ import annotations

import uuid
from datetime import datetime
from typing import Annotated

from fastapi import APIRouter, Depends, Query

from app.api.deps import SessionDep
from app.core.errors import AppError
from app.core.security import get_current_client
from app.models import ApiClient
from app.repositories.verifications import VerificationFilters, VerificationRepository
from app.schemas.verify import VerificationOut, VerificationPage

router = APIRouter(tags=["verifications"])

ClientDep = Annotated[ApiClient, Depends(get_current_client)]


@router.get("/verifications/{verification_id}", response_model=VerificationOut)
async def get_verification(
    verification_id: uuid.UUID, client: ClientDep, session: SessionDep
) -> VerificationOut:
    verification = await VerificationRepository(session).get(client.id, verification_id)
    if verification is None:
        raise AppError("not_found", "Verification not found")
    return VerificationOut.model_validate(verification)


@router.get("/verifications", response_model=VerificationPage)
async def list_verifications(
    client: ClientDep,
    session: SessionDep,
    subject: str | None = None,
    status: str | None = None,
    type: Annotated[str | None, Query(pattern="^(pair|subject)$")] = None,
    created_from: datetime | None = None,
    created_to: datetime | None = None,
    limit: Annotated[int, Query(ge=1, le=200)] = 50,
    cursor: str | None = None,
) -> VerificationPage:
    """History of this client's verifications, newest first, with cursor pagination."""
    filters = VerificationFilters(
        subject_external_id=subject,
        status=status,
        type=type,
        created_from=created_from,
        created_to=created_to,
    )
    page = await VerificationRepository(session).list(client.id, filters, limit, cursor)
    return VerificationPage(
        items=[VerificationOut.model_validate(item) for item in page.items],
        next_cursor=page.next_cursor,
    )
