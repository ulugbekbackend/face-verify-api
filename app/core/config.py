"""Application settings, read from ``.env`` through pydantic-settings."""

from __future__ import annotations

import os
from functools import lru_cache
from typing import Literal

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict
from sqlalchemy.engine import URL

MAX_ENROLL_IMAGES = 5
MULTIPART_OVERHEAD_BYTES = 1024 * 1024  # form boundaries, part headers and small fields


class Settings(BaseSettings):
    """All configuration. Required values have no default and must be set in ``.env``."""

    model_config = SettingsConfigDict(env_file=".env", env_ignore_empty=True, extra="ignore")

    # Database (separate keys, the URL is assembled in ``database_url``)
    db_name: str
    db_user: str
    db_password: SecretStr
    db_host: str
    db_port: int
    api_port: int

    admin_api_key: SecretStr | None = None

    face_engine: Literal["sface", "buffalo_l"] = "sface"
    models_dir: str = "models"
    threshold: float | None = None
    review_margin: float = 0.07
    largest_face_only: bool = False

    workers: int = Field(default_factory=lambda: os.cpu_count() or 1, ge=1)
    max_queue: int = Field(default=200, ge=1)
    max_queue_mb: int = Field(default=256, ge=1)  # image bytes held by queued + running tasks
    max_image_mb: int = Field(default=5, ge=1)
    rate_limit_per_minute: int = Field(default=600, ge=0)  # per API client, 0 turns it off

    store_images: bool = False
    storage_dir: str = "data/images"
    retention_days: int = Field(default=30, ge=1)

    log_level: str = "INFO"
    docs_enabled: bool = True  # serve /docs, /redoc and /openapi.json

    @property
    def database_url(self) -> URL:
        return URL.create(
            "postgresql+asyncpg",
            username=self.db_user,
            password=self.db_password.get_secret_value(),
            host=self.db_host,
            port=self.db_port,
            database=self.db_name,
        )

    @property
    def max_image_bytes(self) -> int:
        return self.max_image_mb * 1024 * 1024

    @property
    def max_request_bytes(self) -> int:
        """The largest request accepted: a full enroll plus multipart overhead."""
        return self.max_image_bytes * MAX_ENROLL_IMAGES + MULTIPART_OVERHEAD_BYTES


@lru_cache
def get_settings() -> Settings:
    return Settings()
