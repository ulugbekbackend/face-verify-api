from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, Response, UploadFile

from app.api.deps import RunnerDep, SessionDep, SettingsDep, StorageDep
from app.api.docs import AUTH_ERRORS, FACE_ERRORS, IMAGE_ERRORS, IdempotencyKey
from app.api.uploads import read_image
from app.core.security import get_current_client
from app.models import ApiClient
from app.schemas.verify import VerifyResponse
from app.services.idempotency import REPLAY_HEADER
from app.services.verify_service import VerifyService

router = APIRouter(tags=["verify"])


@router.post(
    "/verify",
    response_model=VerifyResponse,
    summary="Compare two photos: same person?",
    responses={
        **AUTH_ERRORS,
        **IMAGE_ERRORS,
        **FACE_ERRORS,
        409: {"description": "`idempotency_conflict`: this key was used with other images."},
    },
)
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
    """Compare the face in `image1` with the face in `image2` (1:1).

    Each photo must contain exactly one clear face. The `score` is the similarity of the
    two faces (cosine similarity: higher is more alike, 1 is identical). It is not a
    percentage. Compare it with the `threshold` of the model:

    - `decision: match`: the score reaches the threshold. Same person.
    - `decision: review`: the score is just below the threshold. Unsure, let a person look.
    - `decision: no_match`: clearly a different person.

    `is_match` is true only for `match`. The check is saved in the history
    (`GET /v1/verifications`). The service does not detect live people: a photo of a photo
    can match too.
    """
    first = await read_image(image1, settings.max_image_bytes)
    second = await read_image(image2, settings.max_image_bytes)
    service = VerifyService(session, runner, settings, storage)
    result, replayed = await service.verify_pair(client.id, first, second, idempotency_key)
    if replayed:
        response.headers[REPLAY_HEADER] = "true"
    return result
