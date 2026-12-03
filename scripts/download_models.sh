#!/usr/bin/env sh
# Downloads the default face models (YuNet detector + SFace embedder) from OpenCV Zoo and
# checks their SHA-256, so a changed or tampered file is never used.
# Usage: scripts/download_models.sh [target_dir]   (default: MODELS_DIR or "models")
set -eu

TARGET_DIR="${1:-${MODELS_DIR:-models}}"
BASE_URL="https://github.com/opencv/opencv_zoo/raw/main/models"

mkdir -p "$TARGET_DIR"

sha256_of() {
    if command -v sha256sum >/dev/null 2>&1; then
        sha256sum < "$1" | cut -d ' ' -f 1
    else
        shasum -a 256 < "$1" | cut -d ' ' -f 1
    fi
}

check() {
    file="$1"
    expected="$2"
    actual="$(sha256_of "$file")"
    if [ "$actual" != "$expected" ]; then
        echo "checksum mismatch: $file (expected $expected, got $actual)" >&2
        return 1
    fi
}

download() {
    name="$1"
    sha256="$2"
    url="$3"
    if [ -s "$TARGET_DIR/$name" ]; then
        check "$TARGET_DIR/$name" "$sha256"
        echo "skip: $name already exists"
        return
    fi
    echo "download: $name"
    curl -fL --retry 3 -o "$TARGET_DIR/$name.tmp" "$url"
    if ! check "$TARGET_DIR/$name.tmp" "$sha256"; then
        rm -f "$TARGET_DIR/$name.tmp"
        return 1
    fi
    mv "$TARGET_DIR/$name.tmp" "$TARGET_DIR/$name"
}

download face_detection_yunet_2023mar.onnx \
    8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4 \
    "$BASE_URL/face_detection_yunet/face_detection_yunet_2023mar.onnx"
download face_recognition_sface_2021dec.onnx \
    0ba9fbfa01b5270c96627c4ef784da859931e02f04419c829e83484087c34e79 \
    "$BASE_URL/face_recognition_sface/face_recognition_sface_2021dec.onnx"

echo "done: $TARGET_DIR"
