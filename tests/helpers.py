"""Shared test helpers: synthetic person images and an engine that understands them."""

from __future__ import annotations

import os
from typing import TYPE_CHECKING, ClassVar

import cv2
import numpy as np

from face_core.base import Face, FaceEngine, l2_normalize

if TYPE_CHECKING:
    from face_core.base import Embedding
    from face_core.image import Image

PERSON_A = (150, 110, 70)  # BGR base colours; they decide the fake "identity"
PERSON_B = (60, 110, 160)


def make_face(
    x: float = 50, y: float = 50, w: float = 120, h: float = 120, score: float = 0.95
) -> Face:
    """A frontal, level face whose landmarks sit inside the bbox."""
    landmarks = np.array(
        [
            [x + 0.3 * w, y + 0.35 * h],
            [x + 0.7 * w, y + 0.35 * h],
            [x + 0.5 * w, y + 0.55 * h],
            [x + 0.35 * w, y + 0.75 * h],
            [x + 0.65 * w, y + 0.75 * h],
        ],
        dtype=np.float32,
    )
    return Face(bbox=(x, y, w, h), score=score, landmarks=landmarks)


def person_image(
    colour: tuple[int, int, int] = PERSON_A, *, width: int = 300, seed: int = 0, noise: int = 30
) -> Image:
    """A noisy image of one solid colour: sharp enough to pass the quality checks."""
    rng = np.random.default_rng(seed)
    base = np.full((300, width, 3), colour, dtype=np.int16)
    jitter = rng.integers(-noise, noise + 1, size=base.shape, dtype=np.int16)
    image: Image = np.clip(base + jitter, 0, 255).astype(np.uint8)
    return image


def encode(image: Image, extension: str = ".png") -> bytes:
    ok, buffer = cv2.imencode(extension, image)
    assert ok
    return buffer.tobytes()


class ColourEngine(FaceEngine):
    """Fake engine: black image = no face, wide image = two faces, else one face.

    The embedding comes from the image's colour, so equal colours match.
    """

    name: ClassVar[str] = "fake"
    version: ClassVar[str] = "1"
    default_threshold: ClassVar[float] = 0.5

    def detect(self, image: Image) -> list[Face]:
        if float(image.mean()) < 20:
            return []
        if image.shape[1] >= 600:
            return [make_face(), make_face(x=350)]
        return [make_face()]

    def embed(self, image: Image, face: Face) -> Embedding:
        channels = image.reshape(-1, 3).mean(axis=0)
        return l2_normalize(channels - channels.mean())


def crash_worker() -> None:
    """Runs in a worker process and kills it, like an out-of-memory kill would."""
    os._exit(1)
