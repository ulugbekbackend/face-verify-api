"""Optional engine: InsightFace ``buffalo_l``.

The ``insightface`` package is an optional dependency
(``pip install -r requirements-insightface.txt``). Its pretrained models are for
non-commercial research use only.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar

import numpy as np

from face_core.base import Face, FaceEngine, l2_normalize
from face_core.errors import EngineNotAvailableError
from face_core.image import ensure_bgr, limit_width
from face_core.quality import QualityConfig

if TYPE_CHECKING:
    from face_core.base import Embedding
    from face_core.image import Image


class InsightFaceEngine(FaceEngine):
    """InsightFace ``buffalo_l`` (RetinaFace + ArcFace). Not thread-safe: one per process."""

    name: ClassVar[str] = "buffalo_l"
    version: ClassVar[str] = "buffalo_l"
    default_threshold: ClassVar[float] = 0.40

    def __init__(
        self,
        models_dir: str | Path = "models",
        *,
        largest_face_only: bool = False,
        quality: QualityConfig | None = None,
    ) -> None:
        super().__init__(largest_face_only=largest_face_only, quality=quality)
        try:
            from insightface.app import FaceAnalysis
        except ImportError as exc:
            raise EngineNotAvailableError(
                "The 'buffalo_l' engine needs the optional 'insightface' package. "
                "Install it with: pip install -r requirements-insightface.txt"
            ) from exc
        self._app: Any = FaceAnalysis(
            name="buffalo_l",
            root=str(Path(models_dir)),
            providers=["CPUExecutionProvider"],
            allowed_modules=["detection", "recognition"],
        )
        self._app.prepare(ctx_id=-1, det_size=(640, 640))

    def detect(self, image: Image) -> list[Face]:
        image = ensure_bgr(image)
        small, scale = limit_width(image)
        faces: list[Face] = []
        for item in self._app.get(small):
            x1, y1, x2, y2 = (float(v) / scale for v in item.bbox)
            faces.append(
                Face(
                    bbox=(x1, y1, x2 - x1, y2 - y1),
                    score=float(item.det_score),
                    landmarks=(np.asarray(item.kps) / scale).astype(np.float32),
                    raw=item,
                )
            )
        return faces

    def embed(self, image: Image, face: Face) -> Embedding:
        return l2_normalize(face.raw.normed_embedding)
