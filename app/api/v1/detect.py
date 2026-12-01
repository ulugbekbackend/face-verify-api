from __future__ import annotations

from fastapi import APIRouter, Depends, UploadFile

from app.api.deps import RunnerDep, SettingsDep
from app.api.docs import AUTH_ERRORS, IMAGE_ERRORS
from app.api.uploads import read_image
from app.core.security import get_current_client
from app.schemas.detect import DetectResponse
from app.services.detect_service import DetectService

router = APIRouter(tags=["detect"], dependencies=[Depends(get_current_client)])


@router.post(
    "/detect",
    response_model=DetectResponse,
    summary="Find faces and rate their quality",
    responses={**AUTH_ERRORS, **IMAGE_ERRORS},
)
async def detect(image: UploadFile, runner: RunnerDep, settings: SettingsDep) -> DetectResponse:
    """Find every face in one photo and say whether each is good enough to compare.

    Use it to check a photo before you enroll or verify. Nothing is stored.

    For each face you get its box (`bbox`, in pixels of the photo you sent), the detector
    confidence and a `quality` report. `quality.ok` is false when `quality.reasons` lists
    problems: `face_too_small`, `low_detector_confidence`, `blurry`, `too_dark`,
    `too_bright`, `head_turned`, `head_tilted` or `face_out_of_frame`. A photo without
    faces is not an error: `faces` is an empty list.
    """
    data = await read_image(image, settings.max_image_bytes)
    return await DetectService(runner).detect(data)
