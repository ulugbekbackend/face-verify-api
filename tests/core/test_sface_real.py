"""Tests with the real YuNet + SFace models. Skipped when the models are not downloaded.

Face-dependent cases (same person / different person / two faces) use images the
developer places in ``data/test_images`` (git-ignored; real people's photos never
go into the repo):

    same_a.jpg, same_b.jpg   two photos of one person
    other.jpg                a different person
    two_faces.jpg            a photo containing two people
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from face_core import EngineNotAvailableError, MultipleFacesError, NoFaceError
from face_core.base import FaceEngine
from face_core.sface import SFaceEngine

MODELS_DIR = Path("models")
IMAGES_DIR = Path("data/test_images")


@pytest.fixture(scope="module")
def engine() -> SFaceEngine:
    try:
        return SFaceEngine(MODELS_DIR)
    except EngineNotAvailableError:
        pytest.skip("models not downloaded (run scripts/download_models.sh)")


def _load(name: str) -> np.ndarray:
    path = IMAGES_DIR / name
    if not path.is_file():
        pytest.skip(f"{path} not provided")
    image = cv2.imread(str(path))
    assert image is not None
    return image


def test_blank_image_has_no_face(engine: SFaceEngine) -> None:
    blank = np.full((480, 640, 3), 128, dtype=np.uint8)
    assert engine.detect(blank) == []
    with pytest.raises(NoFaceError):
        engine.embed_single(blank)


def test_random_noise_has_no_face(engine: SFaceEngine) -> None:
    noise = np.random.default_rng(1).integers(0, 255, (480, 640, 3), dtype=np.uint8)
    with pytest.raises(NoFaceError):
        engine.embed_single(noise)


def test_same_person_scores_above_threshold(engine: SFaceEngine) -> None:
    a = engine.embed_single(_load("same_a.jpg")).embedding
    b = engine.embed_single(_load("same_b.jpg")).embedding
    assert FaceEngine.similarity(a, b) >= engine.default_threshold


def test_different_person_scores_below_threshold(engine: SFaceEngine) -> None:
    a = engine.embed_single(_load("same_a.jpg")).embedding
    b = engine.embed_single(_load("other.jpg")).embedding
    assert FaceEngine.similarity(a, b) < engine.default_threshold


def test_two_faces_rejected(engine: SFaceEngine) -> None:
    with pytest.raises(MultipleFacesError):
        engine.embed_single(_load("two_faces.jpg"))
