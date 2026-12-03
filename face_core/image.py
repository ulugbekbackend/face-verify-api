"""Image helpers: decoding, colour normalisation and downscaling."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import cv2
import numpy as np

from face_core.errors import InvalidImageError

if TYPE_CHECKING:
    import numpy.typing as npt

    Image = npt.NDArray[Any]

MAX_INPUT_WIDTH = 640
MAX_PIXELS = 50_000_000  # a small file can still hold a huge picture, so the size is checked first

MIN_ANALYSIS_WIDTH = 2 * MAX_INPUT_WIDTH  # a reduced decode keeps at least this width

_REDUCED_FLAGS = {
    2: cv2.IMREAD_REDUCED_COLOR_2,
    4: cv2.IMREAD_REDUCED_COLOR_4,
    8: cv2.IMREAD_REDUCED_COLOR_8,
}
_PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
_JPEG_SOF_MARKERS = frozenset(range(0xC0, 0xD0)) - {0xC4, 0xC8, 0xCC}


def read_image_size(data: bytes) -> tuple[int, int] | None:
    """Return (width, height) from a JPEG or PNG header without decoding, or None."""
    if data.startswith(_PNG_SIGNATURE):
        if len(data) < 24:
            return None
        return int.from_bytes(data[16:20], "big"), int.from_bytes(data[20:24], "big")
    if not data.startswith(b"\xff\xd8"):
        return None
    position = 2
    while position + 4 <= len(data):
        if data[position] != 0xFF:
            position += 1
            continue
        marker = data[position + 1]
        if marker == 0xFF:  # fill byte
            position += 1
        elif marker == 0x01 or 0xD0 <= marker <= 0xD8:  # markers without a length
            position += 2
        elif marker in _JPEG_SOF_MARKERS:
            if position + 9 > len(data):
                return None
            height = int.from_bytes(data[position + 5 : position + 7], "big")
            width = int.from_bytes(data[position + 7 : position + 9], "big")
            return width, height
        else:
            position += 2 + int.from_bytes(data[position + 2 : position + 4], "big")
    return None


def _decode(data: bytes, max_pixels: int, flag: int) -> tuple[Image, tuple[int, int]]:
    """Check the header, then decode. Returns the image and the original (width, height)."""
    if not data:
        raise InvalidImageError("Empty image data")
    size = read_image_size(data)
    if size is None:
        # Without a known size the pixel limit cannot be checked: refuse, never decode blind.
        raise InvalidImageError("Cannot read the image size, only JPEG and PNG are supported")
    if size[0] * size[1] > max_pixels:
        raise InvalidImageError(
            f"Image is too large ({size[0]}x{size[1]}), the limit is {max_pixels // 1_000_000} MP"
        )
    image = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), flag)
    if image is None or image.size == 0:
        raise InvalidImageError("Cannot decode image")
    return image, size


def decode_image(data: bytes, max_pixels: int = MAX_PIXELS) -> Image:
    """Decode JPEG/PNG bytes to a BGR image. Pictures above ``max_pixels`` are refused."""
    return _decode(data, max_pixels, cv2.IMREAD_COLOR)[0]


def decode_for_analysis(
    data: bytes, max_pixels: int = MAX_PIXELS, min_width: int = MIN_ANALYSIS_WIDTH
) -> tuple[Image, float]:
    """Decode for face analysis. A large JPEG is decoded at 1/2, 1/4 or 1/8 size (much faster),
    as long as the result is still at least ``min_width`` wide.

    Returns the image and its scale: decoded width / original width (1.0 when decoded fully).
    """
    size = read_image_size(data) if data.startswith(b"\xff\xd8") else None
    if size is not None and size[0] > 0:
        for factor in (8, 4, 2):
            if size[0] / factor >= min_width:
                image, size = _decode(data, max_pixels, _REDUCED_FLAGS[factor])
                return image, image.shape[1] / size[0]
    return decode_image(data, max_pixels), 1.0


def ensure_bgr(image: Image) -> Image:
    """Return a 3-channel uint8 BGR image, converting grayscale/BGRA inputs."""
    if image.dtype != np.uint8 or image.ndim not in (2, 3) or image.size == 0:
        raise InvalidImageError("Unsupported image array")
    if image.ndim == 2:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    channels = image.shape[2]
    if channels == 4:
        return cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
    if channels != 3:
        raise InvalidImageError("Unsupported number of channels")
    return image


def limit_width(image: Image, max_width: int = MAX_INPUT_WIDTH) -> tuple[Image, float]:
    """Downscale so the width is at most ``max_width``. Returns (image, scale)."""
    height, width = image.shape[:2]
    if width <= max_width:
        return image, 1.0
    scale = max_width / width
    resized = cv2.resize(
        image, (max_width, max(1, round(height * scale))), interpolation=cv2.INTER_AREA
    )
    return resized, scale
