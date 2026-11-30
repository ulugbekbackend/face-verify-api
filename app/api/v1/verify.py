from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, Header, Response, UploadFile

from app.api.deps import RunnerDep, SessionDep, SettingsDep, StorageDep
from app.api.uploads import read_image
from app.core.security import get_current_client
from app.models import ApiClient
from app.schemas.verify import VerifyResponse
from app.services.idempotency import REPLAY_HEADER
from app.services.verify_service import VerifyService

router = APIRouter(tags=["verify"])

IdempotencyKey = Annotated[str | None, Header(min_length=1, max_length=255)]


@router.post("/verify", response_model=VerifyResponse)
async def verify(
    image1: UploadFile,
    image2: UploadFile,
    response: Response,
    client: Annotated[ApiClient, Depends(get_current_client)],
    session: SessionDep,
    runner: RunnerDep,
    settings: SettingsDep,
    storage: StorageDep,
    idempotency_key: IdempotencyKey = None,
) -> VerifyResponse:
    """Compare two images: are they the same person?

    With an ``Idempotency-Key`` header, a repeated request returns the stored result.
    """
    first = await read_image(image1, settings.max_image_bytes)
    second = await read_image(image2, settings.max_image_bytes)
    service = VerifyService(session, runner, settings, storage)
    result, replayed = await service.verify_pair(client.id, first, second, idempotency_key)
    if replayed:
        response.headers[REPLAY_HEADER] = "true"
    return result
