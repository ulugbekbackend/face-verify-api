from __future__ import annotations

import uuid
from datetime import datetime
from typing import Annotated

from fastapi import APIRouter, Depends, Query

from app.api.deps import SessionDep
from app.api.docs import AUTH_ERRORS, EXTERNAL_ID_MAX_LENGTH
from app.core.errors import AppError
from app.core.security import get_current_client
from app.models import ApiClient
from app.repositories.verifications import VerificationFilters, VerificationRepository
from app.schemas.verify import VerificationOut, VerificationPage

router = APIRouter(tags=["verifications"])

ClientDep = Annotated[ApiClient, Depends(get_current_client)]


@router.get(
    "/verifications/{verification_id}",
    response_model=VerificationOut,
    summary="Get one check",
    responses={
        **AUTH_ERRORS,
        404: {"description": "`not_found`: no such check for this client."},
    },
)
async def get_verification(
    verification_id: uuid.UUID, client: ClientDep, session: SessionDep
) -> VerificationOut:
    """Return the saved record of one check by its `id` (the `id` from the verify response).

    You only see your own client's checks.
    """
    verification = await VerificationRepository(session).get(client.id, verification_id)
    if verification is None:
        raise AppError("not_found", "Verification not found")
    return VerificationOut.model_validate(verification)


@router.get(
    "/verifications",
    response_model=VerificationPage,
    summary="List past checks",
    responses={**AUTH_ERRORS},
)
async def list_verifications(
    client: ClientDep,
    session: SessionDep,
    subject: Annotated[
        str | None,
        Query(
            max_length=EXTERNAL_ID_MAX_LENGTH,
            description="Only checks of this person (their `external_id`).",
        ),
    ] = None,
    status: Annotated[
        str | None,
        Query(description="`success`, `no_face`, `multiple_faces`, `low_quality` or `error`."),
    ] = None,
    type: Annotated[
        str | None,
        Query(pattern="^(pair|subject)$", description="`pair` (two photos) or `subject`."),
    ] = None,
    created_from: Annotated[
        datetime | None, Query(description="Only checks made at or after this time (ISO 8601).")
    ] = None,
    created_to: Annotated[
        datetime | None, Query(description="Only checks made at or before this time (ISO 8601).")
    ] = None,
    limit: Annotated[int, Query(ge=1, le=200, description="Checks per page.")] = 50,
    cursor: Annotated[
        str | None, Query(description="`next_cursor` of the previous page. Empty for page one.")
    ] = None,
) -> VerificationPage:
    """List this client's checks, newest first. All filters are optional and can be combined.

    The result is split into pages. If `next_cursor` is not null, send it back as `cursor`
    to get the next page. The photos themselves are not returned.
    """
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
