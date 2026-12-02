"""Checks on the deployment files that are easy to break by accident."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


def _compose() -> dict[str, Any]:
    data: dict[str, Any] = yaml.safe_load(Path("docker-compose.yml").read_text())
    return data


def test_api_is_published_on_localhost_unless_configured() -> None:
    ports = _compose()["services"]["api"]["ports"]
    assert ports == ["${API_BIND:-127.0.0.1}:${API_PORT}:${API_PORT}"]


def test_database_is_never_published_publicly() -> None:
    ports = _compose()["services"]["db"]["ports"]
    assert all(port.startswith("127.0.0.1:") for port in ports)


def test_shell_scripts_keep_lf_line_endings() -> None:
    assert "*.sh text eol=lf" in Path(".gitattributes").read_text()
