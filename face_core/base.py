"""Engine interface and shared data types. Depends only on NumPy and OpenCV."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, ClassVar

import numpy as np

from face_core.errors import LowQualityError, MultipleFacesError, NoFaceError
from face_core.quality import QualityConfig, QualityReport, assess_quality

if TYPE_CHECKING:
    import numpy.typing as npt

    from face_core.image import Image

    Embedding = npt.NDArray[np.float32]


@dataclass(frozen=True, eq=False)
class Face:
    """A detected face. Coordinates are in the original (not downscaled) image."""

    bbox: tuple[float, float, float, float]  # x, y, width, height
    score: float
    landmarks: npt.NDArray[np.float32]  # (5, 2): right eye, left eye, nose, right/left mouth
    raw: Any = None  # engine-specific data needed for embedding

    @property
    def area(self) -> float:
        return self.bbox[2] * self.bbox[3]


@dataclass(frozen=True, eq=False)
class EmbedResult:
    """An L2-normalised embedding together with the data it was produced from."""

    embedding: Embedding
    face: Face
    quality: QualityReport
    model_name: str
    model_version: str


class FaceEngine(ABC):
    """Common interface for face engines."""

    name: ClassVar[str]
    version: ClassVar[str]
    default_threshold: ClassVar[float]

    def __init__(
        self, *, largest_face_only: bool = False, quality: QualityConfig | None = None
    ) -> None:
        self.largest_face_only = largest_face_only
        self.quality = quality or QualityConfig()

    @abstractmethod
    def detect(self, image: Image) -> list[Face]:
        """Find faces in a BGR image."""

    @abstractmethod
    def embed(self, image: Image, face: Face) -> Embedding:
        """Return an L2-normalised embedding for a detected face."""

    def embed_single(self, image: Image, scale: float = 1.0) -> EmbedResult:
        """Require exactly one good-quality face and embed it.

        ``scale`` is the image size relative to the original photo (see ``assess_quality``).
        """
        faces = self.detect(image)
        if not faces:
            raise NoFaceError("No face found in the image")
        if len(faces) > 1:
            if not self.largest_face_only:
                raise MultipleFacesError(len(faces))
            faces = [max(faces, key=lambda f: f.area)]
        face = faces[0]
        report = assess_quality(image, face, self.quality, scale)
        if not report.ok:
            raise LowQualityError(report.reasons, report.metrics)
        return EmbedResult(
            embedding=self.embed(image, face),
            face=face,
            quality=report,
            model_name=self.name,
            model_version=self.version,
        )

    @staticmethod
    def similarity(a: Embedding, b: Embedding) -> float:
        """Cosine similarity of two L2-normalised embeddings."""
        return float(np.dot(a, b))


def l2_normalize(vector: npt.NDArray[Any]) -> Embedding:
    """Flatten and L2-normalise a vector as float32."""
    flat = np.asarray(vector, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(flat))
    if norm == 0.0:
        return flat
    return (flat / norm).astype(np.float32)
