from __future__ import annotations

import importlib.util

import cv2
import numpy as np
import pytest

from face_core import EngineNotAvailableError, InvalidImageError, get_engine
from face_core.image import decode_image, ensure_bgr, limit_width


def test_decode_valid_png() -> None:
    ok, buffer = cv2.imencode(".png", np.zeros((10, 20, 3), dtype=np.uint8))
    assert ok
    assert decode_image(buffer.tobytes()).shape == (10, 20, 3)


@pytest.mark.parametrize("data", [b"", b"not an image"])
def test_decode_invalid_raises(data: bytes) -> None:
    with pytest.raises(InvalidImageError):
        decode_image(data)


def test_ensure_bgr_converts_gray_and_bgra() -> None:
    assert ensure_bgr(np.zeros((8, 8), dtype=np.uint8)).shape == (8, 8, 3)
    assert ensure_bgr(np.zeros((8, 8, 4), dtype=np.uint8)).shape == (8, 8, 3)


def test_ensure_bgr_rejects_bad_dtype() -> None:
    with pytest.raises(InvalidImageError):
        ensure_bgr(np.zeros((8, 8, 3), dtype=np.float32))


def test_limit_width_downscales_large_images_only() -> None:
    small, scale = limit_width(np.zeros((100, 400, 3), dtype=np.uint8))
    assert scale == 1.0
    assert small.shape[1] == 400
    big, scale = limit_width(np.zeros((1000, 1280, 3), dtype=np.uint8))
    assert big.shape[1] == 640
    assert scale == pytest.approx(0.5)


def test_unknown_engine_name() -> None:
    with pytest.raises(ValueError, match="Unknown face engine"):
        get_engine("nope")


def test_missing_model_files_give_clear_error(tmp_path: object) -> None:
    with pytest.raises(EngineNotAvailableError, match="download_models"):
        get_engine("sface", str(tmp_path))


def test_buffalo_without_package_gives_clear_error() -> None:
    if importlib.util.find_spec("insightface") is not None:
        pytest.skip("insightface is installed")
    with pytest.raises(EngineNotAvailableError, match="insightface"):
        get_engine("buffalo_l")
