from __future__ import annotations

import uuid

from pydantic import BaseModel, ConfigDict

from app.schemas.verify import VerifyResponse


class TemplateOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    quality_score: float
    model_name: str
    model_version: str


class EnrollResponse(BaseModel):
    subject_id: uuid.UUID
    external_id: str
    created: bool
    templates: list[TemplateOut]


class SubjectVerifyResponse(VerifyResponse):
    subject_id: uuid.UUID
    templates_compared: int | None = None  # unknown when an earlier result is replayed
