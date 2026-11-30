from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, UploadFile

from app.api.deps import RunnerDep, SessionDep, SettingsDep, StorageDep
from app.api.uploads import read_image
from app.core.security import get_current_client
from app.models import ApiClient
from app.schemas.verify import VerifyResponse
from app.services.verify_service import VerifyService

router = APIRouter(tags=["verify"])


@router.post("/verify", response_model=VerifyResponse)
async def verify(
    image1: UploadFile,
    image2: UploadFile,
    client: Annotated[ApiClient, Depends(get_current_client)],
    session: SessionDep,
    runner: RunnerDep,
    settings: SettingsDep,
    storage: StorageDep,
) -> VerifyResponse:
    """Compare two images: are they the same person?"""
    first = await read_image(image1, settings.max_image_bytes)
    second = await read_image(image2, settings.max_image_bytes)
    service = VerifyService(session, runner, settings, storage)
    return await service.verify_pair(client.id, first, second)
