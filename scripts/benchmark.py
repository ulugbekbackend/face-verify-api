"""Measure per-image latency (detect + quality + embed) for each engine.

Usage:
    python scripts/benchmark.py --image path/to/photo.jpg [--engines sface buffalo_l]
"""

from __future__ import annotations

import argparse
import statistics
import sys
import time
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from face_core import EngineNotAvailableError, FaceError, get_engine
from face_core.factory import ENGINE_NAMES


def percentile(values: list[float], pct: float) -> float:
    ordered = sorted(values)
    index = min(len(ordered) - 1, round(pct / 100 * (len(ordered) - 1)))
    return ordered[index]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", required=True, type=Path, help="photo with one clear face")
    parser.add_argument("--engines", nargs="+", default=list(ENGINE_NAMES))
    parser.add_argument("--models-dir", default="models")
    parser.add_argument("--runs", type=int, default=30)
    parser.add_argument("--warmup", type=int, default=3)
    args = parser.parse_args()

    image = cv2.imread(str(args.image))
    if image is None:
        print(f"Cannot read image: {args.image}")
        return 2

    print(f"{'engine':<12}{'median ms':>12}{'p95 ms':>10}{'runs':>7}")
    for name in args.engines:
        try:
            engine = get_engine(name, args.models_dir, largest_face_only=True)
        except EngineNotAvailableError as exc:
            print(f"{name:<12}skipped: {exc}")
            continue
        try:
            for _ in range(args.warmup):
                engine.embed_single(image)
            timings: list[float] = []
            for _ in range(args.runs):
                start = time.perf_counter()
                engine.embed_single(image)
                timings.append((time.perf_counter() - start) * 1000)
        except FaceError as exc:
            print(f"{name:<12}failed: {exc.code}: {exc.message}")
            continue
        print(
            f"{name:<12}{statistics.median(timings):>12.1f}"
            f"{percentile(timings, 95):>10.1f}{len(timings):>7}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
