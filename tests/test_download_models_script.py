"""The model download script must refuse files whose SHA-256 does not match.

These tests use files that are already in place, so the script never goes to the network.
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

SCRIPT = Path("scripts/download_models.sh")
MODELS = Path("models")
NAMES = ("face_detection_yunet_2023mar.onnx", "face_recognition_sface_2021dec.onnx")

SH = shutil.which("sh")
pytestmark = [
    pytest.mark.skipif(SH is None, reason="no POSIX shell"),
    pytest.mark.skipif(
        shutil.which("sha256sum") is None and shutil.which("shasum") is None,
        reason="no sha256sum or shasum",
    ),
    pytest.mark.skipif(
        not all((MODELS / name).is_file() for name in NAMES), reason="models are not downloaded"
    ),
]


def _run(target: Path) -> subprocess.CompletedProcess[str]:
    assert SH is not None
    return subprocess.run(  # noqa: S603 - fixed script, test-controlled arguments
        [SH, str(SCRIPT), str(target)], capture_output=True, text=True, timeout=60, check=False
    )


def test_genuine_models_pass_the_check(tmp_path: Path) -> None:
    for name in NAMES:
        shutil.copy(MODELS / name, tmp_path / name)
    result = _run(tmp_path)
    assert result.returncode == 0, result.stderr
    assert result.stdout.count("skip:") == 2


def test_a_changed_model_file_is_refused(tmp_path: Path) -> None:
    shutil.copy(MODELS / NAMES[1], tmp_path / NAMES[1])
    (tmp_path / NAMES[0]).write_bytes(b"not the real model")
    result = _run(tmp_path)
    assert result.returncode != 0
    assert "checksum mismatch" in result.stderr
