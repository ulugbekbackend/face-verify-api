from __future__ import annotations

import uuid
from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict

Decision = Literal["match", "review", "no_match"]


class VerifyResponse(BaseModel):
    id: uuid.UUID
    is_match: bool
    score: float
    threshold: float
    decision: Decision
    model_name: str
    model_version: str
    duration_ms: int


class VerificationOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    subject_id: uuid.UUID | None
    type: str
    status: str
    decision: str | None
    is_match: bool | None
    score: float | None
    threshold: float | None
    model_name: str | None
    model_version: str | None
    error_code: str | None
    duration_ms: int
    created_at: datetime


class VerificationPage(BaseModel):
    items: list[VerificationOut]
    next_cursor: str | None
