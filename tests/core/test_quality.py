from __future__ import annotations

import numpy as np

from face_core import assess_quality
from tests.core.conftest import make_face, textured_image


def test_good_face_passes() -> None:
    report = assess_quality(textured_image(), make_face())
    assert report.ok
    assert report.reasons == ()
    assert 0.0 < report.score <= 1.0


def test_blurry_face_is_rejected() -> None:
    flat = np.full((300, 300, 3), 128, dtype=np.uint8)
    assert "blurry" in assess_quality(flat, make_face()).reasons


def test_dark_and_bright_faces_are_rejected() -> None:
    dark = np.full((300, 300, 3), 5, dtype=np.uint8)
    bright = np.full((300, 300, 3), 250, dtype=np.uint8)
    assert "too_dark" in assess_quality(dark, make_face()).reasons
    assert "too_bright" in assess_quality(bright, make_face()).reasons


def test_small_face_and_low_confidence() -> None:
    report = assess_quality(textured_image(), make_face(w=50, h=50, score=0.4))
    assert "face_too_small" in report.reasons
    assert "low_detector_confidence" in report.reasons
    assert report.score < 0.5


def test_face_outside_frame() -> None:
    report = assess_quality(textured_image(100, 100), make_face(x=500, y=500))
    assert "face_out_of_frame" in report.reasons


def test_turned_head_is_rejected() -> None:
    face = make_face()
    face.landmarks[2][0] += 0.3 * face.bbox[2]  # nose far off the eye midpoint
    assert "head_turned" in assess_quality(textured_image(), face).reasons


def test_tilted_head_is_rejected() -> None:
    face = make_face()
    face.landmarks[1][1] += 0.4 * face.bbox[3]  # one eye much lower than the other
    assert "head_tilted" in assess_quality(textured_image(), face).reasons


def test_face_width_is_judged_in_original_pixels() -> None:
    face = make_face(w=50, h=50)
    assert "face_too_small" in assess_quality(textured_image(), face).reasons
    report = assess_quality(textured_image(), face, scale=0.5)  # 100 px in the original photo
    assert "face_too_small" not in report.reasons
    assert report.metrics["face_width"] == 100
