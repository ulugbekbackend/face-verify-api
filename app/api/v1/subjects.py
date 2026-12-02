from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, Response, UploadFile

from app.api.deps import RunnerDep, SessionDep, SettingsDep, StorageDep
from app.api.docs import AUTH_ERRORS, FACE_ERRORS, IMAGE_ERRORS, ExternalId, IdempotencyKey
from app.api.uploads import read_image
from app.core.config import MAX_ENROLL_IMAGES
from app.core.errors import AppError
from app.core.security import get_current_client
from app.models import ApiClient
from app.schemas.subject import EnrollResponse, SubjectVerifyResponse
from app.services.idempotency import REPLAY_HEADER
from app.services.subject_service import SubjectService

router = APIRouter(prefix="/subjects", tags=["subjects"])

ClientDep = Annotated[ApiClient, Depends(get_current_client)]


@router.post(
    "/{external_id}/enroll",
    response_model=EnrollResponse,
    summary="Save a person's reference faces",
    responses={**AUTH_ERRORS, **IMAGE_ERRORS, **FACE_ERRORS},
)
async def enroll(
    external_id: ExternalId,
    images: list[UploadFile],
    client: ClientDep,
    session: SessionDep,
    runner: RunnerDep,
    settings: SettingsDep,
    storage: StorageDep,
) -> EnrollResponse:
    """Register a person (subject) with 1 to 5 reference photos.

    `external_id` is your own id for the person (an employee number, a user id). Every
    photo must contain exactly one clear face. If the person is already registered, their
    old reference faces are replaced (`created: false`). Only the face vectors are stored,
    not the photos (unless `STORE_IMAGES` is on). More photos from different angles make
    later checks more reliable.
    """
    # Check the count before reading, so a request with many files cannot fill the memory.
    if len(images) > MAX_ENROLL_IMAGES:
        raise AppError("validation_error", f"Send between 1 and {MAX_ENROLL_IMAGES} images")
    data = [await read_image(image, settings.max_image_bytes) for image in images]
    service = SubjectService(session, runner, settings, storage)
    return await service.enroll(client.id, external_id, data)


@router.post(
    "/{external_id}/verify",
    response_model=SubjectVerifyResponse,
    summary="Compare a photo with a registered person",
    responses={
        **AUTH_ERRORS,
        **IMAGE_ERRORS,
        **FACE_ERRORS,
        404: {"description": "`subject_not_found`: this person is not registered."},
        409: {
            "description": (
                "`idempotency_conflict`: this key was used with another image. Or "
                "`model_mismatch`: the person was enrolled with a different model, enroll again."
            )
        },
    },
)
async def verify_subject(
    external_id: ExternalId,
    image: UploadFile,
    client: ClientDep,
    session: SessionDep,
    runner: RunnerDep,
    settings: SettingsDep,
    storage: StorageDep,
    response: Response,
    idempotency_key: IdempotencyKey = None,
) -> SubjectVerifyResponse:
    """Check whether the photo shows the registered person `external_id`.

    The photo is compared with each of the person's reference faces and the best score
    counts. `score`, `threshold` and `decision` mean the same as in `POST /v1/verify`.
    `templates_compared` is how many reference faces were used. The check is saved in the
    history under this person.
    """
    data = await read_image(image, settings.max_image_bytes)
    service = SubjectService(session, runner, settings, storage)
    result, replayed = await service.verify(client.id, external_id, data, idempotency_key)
    if replayed:
        response.headers[REPLAY_HEADER] = "true"
    return result


@router.delete(
    "/{external_id}",
    status_code=204,
    summary="Delete a person and their reference faces",
    responses={
        **AUTH_ERRORS,
        404: {"description": "`subject_not_found`: this person is not registered."},
    },
)
async def delete_subject(
    external_id: ExternalId,
    client: ClientDep,
    session: SessionDep,
    runner: RunnerDep,
    settings: SettingsDep,
    storage: StorageDep,
) -> Response:
    """Remove the person's face vectors and every stored photo of them (reference photos and
    photos of past checks). It cannot be undone.

    Use it when someone asks to delete their biometric data. The person is marked as
    deleted, so the same `external_id` can be enrolled again later. The history of past
    checks (scores and decisions, without photos) stays. Returns no body (`204`).
    """
    await SubjectService(session, runner, settings, storage).delete(client.id, external_id)
    return Response(status_code=204)
