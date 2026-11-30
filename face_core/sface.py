"""Default engine: YuNet face detector + SFace recognizer (OpenCV Zoo)."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, ClassVar

import cv2
import numpy as np

from face_core.base import Face, FaceEngine, l2_normalize
from face_core.errors import EngineNotAvailableError
from face_core.image import ensure_bgr, limit_width
from face_core.quality import QualityConfig

if TYPE_CHECKING:
    from face_core.base import Embedding
    from face_core.image import Image

DETECTOR_FILE = "face_detection_yunet_2023mar.onnx"
RECOGNIZER_FILE = "face_recognition_sface_2021dec.onnx"


class SFaceEngine(FaceEngine):
    """YuNet (detection) + SFace (128-d embeddings). Not thread-safe: one per process."""

    name: ClassVar[str] = "sface"
    version: ClassVar[str] = "yunet-2023mar+sface-2021dec"
    default_threshold: ClassVar[float] = 0.363

    def __init__(
        self,
        models_dir: str | Path = "models",
        *,
        detection_threshold: float = 0.7,
        nms_threshold: float = 0.3,
        top_k: int = 50,
        largest_face_only: bool = False,
        quality: QualityConfig | None = None,
    ) -> None:
        super().__init__(largest_face_only=largest_face_only, quality=quality)
        directory = Path(models_dir)
        detector_path = directory / DETECTOR_FILE
        recognizer_path = directory / RECOGNIZER_FILE
        for path in (detector_path, recognizer_path):
            if not path.is_file():
                raise EngineNotAvailableError(
                    f"Model file not found: {path}. Run scripts/download_models.sh"
                )
        self._detector = cv2.FaceDetectorYN.create(
            str(detector_path), "", (320, 320), detection_threshold, nms_threshold, top_k
        )
        self._recognizer = cv2.FaceRecognizerSF.create(str(recognizer_path), "")

    def detect(self, image: Image) -> list[Face]:
        image = ensure_bgr(image)
        small, scale = limit_width(image)
        height, width = small.shape[:2]
        self._detector.setInputSize((width, height))
        _, rows = self._detector.detect(small)
        if rows is None:
            return []
        faces: list[Face] = []
        for row in rows:
            original = np.asarray(row, dtype=np.float32).copy()
            original[:14] /= scale  # bbox and landmarks back to original coordinates
            faces.append(
                Face(
                    bbox=(
                        float(original[0]),
                        float(original[1]),
                        float(original[2]),
                        float(original[3]),
                    ),
                    score=float(original[14]),
                    landmarks=original[4:14].reshape(5, 2),
                    raw=original,
                )
            )
        return faces

    def embed(self, image: Image, face: Face) -> Embedding:
        image = ensure_bgr(image)
        aligned = self._recognizer.alignCrop(image, face.raw)
        return l2_normalize(self._recognizer.feature(aligned))
