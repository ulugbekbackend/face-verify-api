from __future__ import annotations

import uuid
from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field


class ClientCreate(BaseModel):
    name: str = Field(min_length=1, max_length=120)


class ClientUpdate(BaseModel):
    is_active: bool


class ClientOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    name: str
    is_active: bool
    created_at: datetime


class ClientWithKey(ClientOut):
    """Returned only on create and rotate: the one time the key is visible."""

    api_key: str
