"""Engine factory."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from face_core.base import FaceEngine

ENGINE_NAMES = ("sface", "buffalo_l")


def get_engine(name: str, models_dir: str | Path = "models", **options: Any) -> FaceEngine:
    """Create an engine by name. Raises ``ValueError`` for an unknown name."""
    if name == "sface":
        from face_core.sface import SFaceEngine

        return SFaceEngine(models_dir, **options)
    if name == "buffalo_l":
        from face_core.insight import InsightFaceEngine

        return InsightFaceEngine(models_dir, **options)
    raise ValueError(f"Unknown face engine '{name}'. Available: {', '.join(ENGINE_NAMES)}")
