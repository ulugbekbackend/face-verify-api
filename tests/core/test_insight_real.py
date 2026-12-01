"""buffalo_l with real models and photos. Skipped unless insightface, its models and
the test photos (see scripts/fetch_test_images.py) are all present."""

from __future__ import annotations

from pathlib import Path

import cv2
import pytest

from face_core import FaceEngine, MultipleFacesError, get_engine

pytest.importorskip("insightface")

MODELS_DIR = Path("models")
IMAGES_DIR = Path("data/test_images")

pytestmark = pytest.mark.skipif(
    not (MODELS_DIR / "models" / "buffalo_l").is_dir() or not IMAGES_DIR.is_dir(),
    reason="buffalo_l models or test images are not available",
)


@pytest.fixture(scope="module")
def engine() -> FaceEngine:
    return get_engine("buffalo_l", MODELS_DIR)


def _load(name: str) -> object:
    image = cv2.imread(str(IMAGES_DIR / name))
    if image is None:
        pytest.skip(f"{name} not provided")
    return image


def test_same_person_is_above_and_other_person_below_the_threshold(engine: FaceEngine) -> None:
    a = engine.embed_single(_load("same_a.jpg")).embedding  # type: ignore[arg-type]
    b = engine.embed_single(_load("same_b.jpg")).embedding  # type: ignore[arg-type]
    other = engine.embed_single(_load("other.jpg")).embedding  # type: ignore[arg-type]
    assert FaceEngine.similarity(a, b) >= engine.default_threshold
    assert FaceEngine.similarity(a, other) < engine.default_threshold


def test_embedding_is_normalised_and_tagged_with_the_model(engine: FaceEngine) -> None:
    result = engine.embed_single(_load("same_a.jpg"))  # type: ignore[arg-type]
    assert float((result.embedding**2).sum()) == pytest.approx(1.0, abs=1e-4)
    assert result.model_name == "buffalo_l"


def test_two_faces_are_rejected(engine: FaceEngine) -> None:
    with pytest.raises(MultipleFacesError):
        engine.embed_single(_load("two_faces.jpg"))  # type: ignore[arg-type]
