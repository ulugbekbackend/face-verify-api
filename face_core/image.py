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


def decode_image(data: bytes) -> Image:
    """Decode JPEG/PNG bytes to a BGR image."""
    if not data:
        raise InvalidImageError("Empty image data")
    buffer = np.frombuffer(data, dtype=np.uint8)
    image = cv2.imdecode(buffer, cv2.IMREAD_COLOR)
    if image is None or image.size == 0:
        raise InvalidImageError("Cannot decode image")
    return image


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
