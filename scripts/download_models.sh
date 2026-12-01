#!/usr/bin/env sh
# Downloads the default face models (YuNet detector + SFace embedder) from OpenCV Zoo.
# Usage: scripts/download_models.sh [target_dir]   (default: MODELS_DIR or "models")
set -eu

TARGET_DIR="${1:-${MODELS_DIR:-models}}"
BASE_URL="https://github.com/opencv/opencv_zoo/raw/main/models"

mkdir -p "$TARGET_DIR"

download() {
    name="$1"
    url="$2"
    if [ -s "$TARGET_DIR/$name" ]; then
        echo "skip: $name already exists"
        return
    fi
    echo "download: $name"
    curl -fL --retry 3 -o "$TARGET_DIR/$name.tmp" "$url"
    mv "$TARGET_DIR/$name.tmp" "$TARGET_DIR/$name"
}

download face_detection_yunet_2023mar.onnx \
    "$BASE_URL/face_detection_yunet/face_detection_yunet_2023mar.onnx"
download face_recognition_sface_2021dec.onnx \
    "$BASE_URL/face_recognition_sface/face_recognition_sface_2021dec.onnx"

echo "done: $TARGET_DIR"
