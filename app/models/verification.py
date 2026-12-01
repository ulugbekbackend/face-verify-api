from __future__ import annotations

import uuid
from datetime import datetime

from sqlalchemy import (
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    UniqueConstraint,
    func,
)
from sqlalchemy.orm import Mapped, mapped_column

from app.models.base import Base


class Verification(Base):
    """One verification attempt. Failed attempts are stored too."""

    __tablename__ = "verifications"
    __table_args__ = (
        UniqueConstraint("client_id", "idempotency_key", name="uq_verifications_client_idem"),
        Index("ix_verifications_client_created", "client_id", "created_at"),
        Index("ix_verifications_subject_created", "subject_id", "created_at"),
    )

    id: Mapped[uuid.UUID] = mapped_column(primary_key=True, default=uuid.uuid4)
    client_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("api_clients.id"))
    subject_id: Mapped[uuid.UUID | None] = mapped_column(ForeignKey("subjects.id"))
    type: Mapped[str] = mapped_column(String(16))  # pair | subject
    status: Mapped[str] = mapped_column(String(32))  # success | no_face | ... | error
    decision: Mapped[str | None] = mapped_column(String(16))  # match | review | no_match
    is_match: Mapped[bool | None] = mapped_column(Boolean)
    score: Mapped[float | None] = mapped_column(Float)
    threshold: Mapped[float | None] = mapped_column(Float)
    model_name: Mapped[str | None] = mapped_column(String(50))
    model_version: Mapped[str | None] = mapped_column(String(100))
    image1_sha256: Mapped[str | None] = mapped_column(String(64))
    image2_sha256: Mapped[str | None] = mapped_column(String(64))
    image1_key: Mapped[str | None] = mapped_column(String(512))
    image2_key: Mapped[str | None] = mapped_column(String(512))
    idempotency_key: Mapped[str | None] = mapped_column(String(255))
    duration_ms: Mapped[int] = mapped_column(Integer)
    error_code: Mapped[str | None] = mapped_column(String(64))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
