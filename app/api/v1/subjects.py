from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, Header, Response, UploadFile

from app.api.deps import RunnerDep, SessionDep, SettingsDep, StorageDep
from app.api.uploads import read_image
from app.core.security import get_current_client
from app.models import ApiClient
from app.schemas.subject import EnrollResponse, SubjectVerifyResponse
from app.services.idempotency import REPLAY_HEADER
from app.services.subject_service import SubjectService

router = APIRouter(prefix="/subjects", tags=["subjects"])

ClientDep = Annotated[ApiClient, Depends(get_current_client)]


@router.post("/{external_id}/enroll", response_model=EnrollResponse)
async def enroll(
    external_id: str,
    images: list[UploadFile],
    client: ClientDep,
    session: SessionDep,
    runner: RunnerDep,
    settings: SettingsDep,
    storage: StorageDep,
) -> EnrollResponse:
    """Create (or replace) a subject's reference faces from 1 to 5 photos."""
    data = [await read_image(image, settings.max_image_bytes) for image in images]
    service = SubjectService(session, runner, settings, storage)
    return await service.enroll(client.id, external_id, data)


@router.post("/{external_id}/verify", response_model=SubjectVerifyResponse)
async def verify_subject(
    external_id: str,
    image: UploadFile,
    client: ClientDep,
    session: SessionDep,
    runner: RunnerDep,
    settings: SettingsDep,
    storage: StorageDep,
    response: Response,
    idempotency_key: Annotated[str | None, Header(min_length=1, max_length=255)] = None,
) -> SubjectVerifyResponse:
    """Compare one photo with a subject's enrolled faces.

    With an ``Idempotency-Key`` header, a repeated request returns the stored result.
    """
    data = await read_image(image, settings.max_image_bytes)
    service = SubjectService(session, runner, settings, storage)
    result, replayed = await service.verify(client.id, external_id, data, idempotency_key)
    if replayed:
        response.headers[REPLAY_HEADER] = "true"
    return result


@router.delete("/{external_id}", status_code=204)
async def delete_subject(
    external_id: str,
    client: ClientDep,
    session: SessionDep,
    runner: RunnerDep,
    settings: SettingsDep,
    storage: StorageDep,
) -> Response:
    """Delete a subject's reference faces and stored images."""
    await SubjectService(session, runner, settings, storage).delete(client.id, external_id)
    return Response(status_code=204)
