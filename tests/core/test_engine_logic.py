from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pytest

from face_core import FaceEngine, LowQualityError, MultipleFacesError, NoFaceError
from tests.core.conftest import FakeEngine, make_face

if TYPE_CHECKING:
    from face_core.image import Image


def test_no_face_raises(image: Image) -> None:
    with pytest.raises(NoFaceError) as info:
        FakeEngine([]).embed_single(image)
    assert info.value.code == "no_face"


def test_multiple_faces_raises(image: Image) -> None:
    engine = FakeEngine([make_face(), make_face(x=170)])
    with pytest.raises(MultipleFacesError) as info:
        engine.embed_single(image)
    assert info.value.details["count"] == 2


def test_largest_face_only_picks_biggest(image: Image) -> None:
    small = make_face(x=10, y=10, w=90, h=90)
    big = make_face(x=100, y=60, w=150, h=150)
    result = FakeEngine([small, big], largest_face_only=True).embed_single(image)
    assert result.face is big


def test_low_quality_lists_all_reasons(image: Image) -> None:
    tiny = make_face(w=40, h=40, score=0.3)
    with pytest.raises(LowQualityError) as info:
        FakeEngine([tiny]).embed_single(image)
    assert "face_too_small" in info.value.reasons
    assert "low_detector_confidence" in info.value.reasons
    assert info.value.code == "low_quality"


def test_success_returns_model_info_and_normalised_embedding(image: Image) -> None:
    result = FakeEngine([make_face()]).embed_single(image)
    assert result.model_name == "fake"
    assert result.model_version == "1"
    assert result.quality.ok
    assert float(np.linalg.norm(result.embedding)) == pytest.approx(1.0)


def test_similarity_of_identical_and_orthogonal_vectors() -> None:
    a = np.array([1.0, 0.0], dtype=np.float32)
    b = np.array([0.0, 1.0], dtype=np.float32)
    assert FaceEngine.similarity(a, a) == pytest.approx(1.0)
    assert FaceEngine.similarity(a, b) == pytest.approx(0.0)
