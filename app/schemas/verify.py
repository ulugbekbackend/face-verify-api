from __future__ import annotations

import uuid
from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

Decision = Literal["match", "review", "no_match"]


class VerifyResponse(BaseModel):
    id: uuid.UUID = Field(description="Id of this check. Use it in `GET /v1/verifications/{id}`.")
    is_match: bool = Field(description="True only when `decision` is `match`.")
    score: float = Field(
        description="Similarity of the two faces (cosine, from -1 to 1). Higher is more alike. "
        "Not a percentage."
    )
    threshold: float = Field(description="The score needed for a match with this model.")
    decision: Decision = Field(
        description="`match`: same person. `review`: just below the threshold, a person should "
        "look. `no_match`: different person."
    )
    model_name: str = Field(description="Face model that made the comparison.")
    model_version: str
    duration_ms: int = Field(description="Time the server spent on the comparison.")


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
