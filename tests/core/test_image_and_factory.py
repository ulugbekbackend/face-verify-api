from __future__ import annotations

import importlib.util

import cv2
import numpy as np
import pytest

from face_core import EngineNotAvailableError, InvalidImageError, get_engine
from face_core.image import (
    decode_for_analysis,
    decode_image,
    ensure_bgr,
    limit_width,
    read_image_size,
)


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


def _encode(extension: str, width: int = 30, height: int = 20) -> bytes:
    ok, buffer = cv2.imencode(extension, np.zeros((height, width, 3), dtype=np.uint8))
    assert ok
    return buffer.tobytes()


@pytest.mark.parametrize("extension", [".png", ".jpg"])
def test_read_image_size_from_header(extension: str) -> None:
    assert read_image_size(_encode(extension)) == (30, 20)


@pytest.mark.parametrize("data", [b"", b"GIF89a....", b"\xff\xd8", b"\x89PNG\r\n\x1a\n"])
def test_read_image_size_unknown(data: bytes) -> None:
    assert read_image_size(data) is None


def test_decode_refuses_huge_png_before_decoding() -> None:
    data = bytearray(_encode(".png"))
    data[16:24] = (30000).to_bytes(4, "big") + (30000).to_bytes(4, "big")  # IHDR width, height
    with pytest.raises(InvalidImageError, match="too large"):
        decode_image(bytes(data))


def test_decode_refuses_huge_jpeg_before_decoding() -> None:
    data = bytearray(_encode(".jpg"))
    sof = data.index(b"\xff\xc0")
    data[sof + 5 : sof + 9] = (30000).to_bytes(2, "big") + (30000).to_bytes(2, "big")
    with pytest.raises(InvalidImageError, match="too large"):
        decode_image(bytes(data))


@pytest.mark.parametrize(
    "data",
    [
        b"\xff\xd8\xff\xe0\x00\x04ab\xff\xd9",  # a JPEG without a frame header (SOF)
        b"BM" + b"\x00" * 60,  # BMP: OpenCV can decode it, but its size is never checked
    ],
)
def test_decode_refuses_images_of_unknown_size_without_decoding(
    data: bytes, monkeypatch: pytest.MonkeyPatch
) -> None:
    def no_decode(*args: object) -> None:
        raise AssertionError("must not be decoded")

    monkeypatch.setattr(cv2, "imdecode", no_decode)
    with pytest.raises(InvalidImageError, match="Cannot read the image size"):
        decode_image(data)
    with pytest.raises(InvalidImageError, match="Cannot read the image size"):
        decode_for_analysis(data)


def test_decode_pixel_limit_is_adjustable() -> None:
    data = _encode(".png")  # 600 pixels
    assert decode_image(data, max_pixels=600).shape == (20, 30, 3)
    with pytest.raises(InvalidImageError):
        decode_image(data, max_pixels=599)


def _blank(extension: str, width: int, height: int = 100) -> bytes:
    return _encode(extension, width, height)


@pytest.mark.parametrize(("width", "scale"), [(3000, 0.5), (6000, 0.25), (12000, 0.125)])
def test_large_jpeg_is_decoded_reduced(width: int, scale: float) -> None:
    image, actual = decode_for_analysis(_blank(".jpg", width))
    assert actual == pytest.approx(scale, abs=0.001)
    assert image.shape[1] == pytest.approx(width * scale, abs=1)


@pytest.mark.parametrize("width", [800, 2559])
def test_small_jpeg_is_decoded_fully(width: int) -> None:
    image, scale = decode_for_analysis(_blank(".jpg", width))
    assert scale == 1.0
    assert image.shape[1] == width


def test_large_png_is_decoded_fully() -> None:
    image, scale = decode_for_analysis(_blank(".png", 4000))
    assert scale == 1.0
    assert image.shape[1] == 4000


def test_decode_for_analysis_refuses_huge_jpeg() -> None:
    data = bytearray(_blank(".jpg", 3000))
    sof = data.index(b"\xff\xc0")
    data[sof + 5 : sof + 9] = (30000).to_bytes(2, "big") + (30000).to_bytes(2, "big")
    with pytest.raises(InvalidImageError, match="too large"):
        decode_for_analysis(bytes(data))
