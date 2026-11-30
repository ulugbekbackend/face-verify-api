from __future__ import annotations

from typing import TYPE_CHECKING, ClassVar

import numpy as np
import pytest

from face_core.base import Face, FaceEngine, l2_normalize

if TYPE_CHECKING:
    from face_core.base import Embedding
    from face_core.image import Image


def make_face(
    x: float = 50, y: float = 50, w: float = 120, h: float = 120, score: float = 0.95
) -> Face:
    """A frontal, level face whose landmarks sit inside the bbox."""
    landmarks = np.array(
        [
            [x + 0.3 * w, y + 0.35 * h],  # right eye
            [x + 0.7 * w, y + 0.35 * h],  # left eye
            [x + 0.5 * w, y + 0.55 * h],  # nose
            [x + 0.35 * w, y + 0.75 * h],
            [x + 0.65 * w, y + 0.75 * h],
        ],
        dtype=np.float32,
    )
    return Face(bbox=(x, y, w, h), score=score, landmarks=landmarks)


def textured_image(width: int = 300, height: int = 300, seed: int = 0) -> Image:
    """A sharp, mid-brightness noise image (passes sharpness and brightness checks)."""
    rng = np.random.default_rng(seed)
    return rng.integers(90, 170, size=(height, width, 3), dtype=np.uint8)


class FakeEngine(FaceEngine):
    """Engine returning preset faces, so base-class logic is tested without models."""

    name: ClassVar[str] = "fake"
    version: ClassVar[str] = "1"
    default_threshold: ClassVar[float] = 0.5

    def __init__(self, faces: list[Face], *, largest_face_only: bool = False) -> None:
        super().__init__(largest_face_only=largest_face_only)
        self._faces = faces

    def detect(self, image: Image) -> list[Face]:
        return self._faces

    def embed(self, image: Image, face: Face) -> Embedding:
        return l2_normalize(np.array([3.0, 4.0, 0.0]))


@pytest.fixture
def image() -> Image:
    return textured_image()
