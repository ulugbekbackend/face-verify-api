"""Functions executed inside worker processes.

Each worker loads the engine once (``init_worker``). Tasks never raise expected
face errors across the process boundary; they return them as ``ErrorInfo``.
"""

from __future__ import annotations

import time
from typing import TYPE_CHECKING, Any

import cv2

from app.workers.results import DetectOutcome, EmbedOutcome, ErrorInfo, FaceInfo, PairOutcome
from face_core import FaceError, assess_quality, get_engine
from face_core.image import decode_for_analysis

if TYPE_CHECKING:
    from face_core import FaceEngine

_ENGINE: FaceEngine | None = None


def init_worker(engine_name: str, models_dir: str, options: dict[str, Any]) -> None:
    """Process initializer: single-threaded OpenCV and one engine per process."""
    global _ENGINE
    cv2.setNumThreads(1)
    _ENGINE = get_engine(engine_name, models_dir, **options)


def _engine() -> FaceEngine:
    if _ENGINE is None:
        raise RuntimeError("Worker engine is not initialised")
    return _ENGINE


def _elapsed_ms(start: float) -> int:
    return int((time.perf_counter() - start) * 1000)


def _original_bbox(
    bbox: tuple[float, float, float, float], scale: float
) -> tuple[float, float, float, float]:
    """Boxes are found on the (possibly reduced) decoded image; clients get original pixels."""
    x, y, w, h = bbox
    return x / scale, y / scale, w / scale, h / scale


def _error(exc: FaceError, **extra: Any) -> ErrorInfo:
    return ErrorInfo(exc.code, exc.message, {**exc.details, **extra})


def ping_task() -> tuple[str, str]:
    engine = _engine()
    return engine.name, engine.version


def detect_task(data: bytes) -> DetectOutcome:
    engine = _engine()
    start = time.perf_counter()
    try:
        image, scale = decode_for_analysis(data)
        faces = []
        for face in engine.detect(image):
            report = assess_quality(image, face, engine.quality, scale)
            faces.append(
                FaceInfo(
                    bbox=_original_bbox(face.bbox, scale),
                    detection_score=face.score,
                    quality_ok=report.ok,
                    quality_score=report.score,
                    quality_reasons=report.reasons,
                    quality_metrics=report.metrics,
                )
            )
    except FaceError as exc:
        return DetectOutcome(engine.name, engine.version, _elapsed_ms(start), error=_error(exc))
    return DetectOutcome(engine.name, engine.version, _elapsed_ms(start), faces=tuple(faces))


def verify_pair_task(first: bytes, second: bytes) -> PairOutcome:
    engine = _engine()
    start = time.perf_counter()
    embeddings = []
    for index, data in enumerate((first, second), start=1):
        try:
            image, scale = decode_for_analysis(data)
            embeddings.append(engine.embed_single(image, scale).embedding)
        except FaceError as exc:
            return PairOutcome(
                engine.name,
                engine.version,
                engine.default_threshold,
                _elapsed_ms(start),
                error=_error(exc, image=index),
            )
    score = engine.similarity(embeddings[0], embeddings[1])
    return PairOutcome(
        engine.name,
        engine.version,
        engine.default_threshold,
        _elapsed_ms(start),
        score=score,
    )


def embed_task(data: bytes) -> EmbedOutcome:
    engine = _engine()
    start = time.perf_counter()
    try:
        image, scale = decode_for_analysis(data)
        result = engine.embed_single(image, scale)
    except FaceError as exc:
        return EmbedOutcome(
            engine.name,
            engine.version,
            engine.default_threshold,
            _elapsed_ms(start),
            error=_error(exc),
        )
    return EmbedOutcome(
        engine.name,
        engine.version,
        engine.default_threshold,
        _elapsed_ms(start),
        embedding=result.embedding.astype("float32").tobytes(),
        quality_score=result.quality.score,
    )
