"""Fetch test photos from the public LFW dataset into data/test_images.

Downloads LFW through ``sklearn.datasets.fetch_lfw_pairs`` (cached in ``data/lfw``),
then picks photos that the default engine can use and writes:

    same_a.jpg, same_b.jpg   two photos of one person
    other.jpg                a different person
    two_faces.jpg            same_a and other side by side

Everything lands in the git-ignored ``data/`` folder; photos never enter the repo.

Usage:
    python scripts/fetch_test_images.py [--models-dir models] [--out data/test_images]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from sklearn.datasets import fetch_lfw_pairs

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from face_core import FaceError, get_engine


def to_bgr(face: Any) -> Any:
    """LFW arrays are float RGB in 0..1; convert to uint8 BGR."""
    rgb = np.clip(np.asarray(face) * 255.0, 0, 255).astype(np.uint8)
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models-dir", default="models")
    parser.add_argument("--out", type=Path, default=Path("data/test_images"))
    parser.add_argument("--data-home", default="data/lfw")
    args = parser.parse_args()

    engine = get_engine("sface", args.models_dir)

    def usable(image: Any) -> bool:
        try:
            engine.embed_single(image)
        except FaceError:
            return False
        return True

    data = fetch_lfw_pairs(
        subset="test",
        color=True,
        resize=1.0,
        slice_=(slice(0, 250), slice(0, 250)),
        funneled=True,
        data_home=args.data_home,
    )
    pairs, targets = data.pairs, data.target

    same: tuple[Any, Any] | None = None
    for pair, target in zip(pairs, targets, strict=True):
        if target == 1:
            a, b = to_bgr(pair[0]), to_bgr(pair[1])
            if usable(a) and usable(b):
                same = (a, b)
                break
    if same is None:
        print("No usable same-person pair found")
        return 1

    emb_a = engine.embed_single(same[0]).embedding
    other = None
    for pair, target in zip(pairs, targets, strict=True):
        if target == 0:
            candidate = to_bgr(pair[0])
            if not usable(candidate):
                continue
            score = float(np.dot(emb_a, engine.embed_single(candidate).embedding))
            if score < engine.default_threshold - 0.2:
                other = candidate
                break
    if other is None:
        print("No usable different-person photo found")
        return 1

    args.out.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(args.out / "same_a.jpg"), same[0])
    cv2.imwrite(str(args.out / "same_b.jpg"), same[1])
    cv2.imwrite(str(args.out / "other.jpg"), other)
    cv2.imwrite(str(args.out / "two_faces.jpg"), np.hstack([same[0], other]))
    print(f"Saved 4 images to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
