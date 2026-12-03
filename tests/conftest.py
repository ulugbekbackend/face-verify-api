from __future__ import annotations

from typing import NoReturn

import pytest


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption(
        "--require-db",
        action="store_true",
        help="fail instead of skipping the database tests when PostgreSQL is not reachable",
    )


def database_unavailable(message: str, *, required: bool) -> NoReturn:
    """Skip the database tests locally; in CI (``--require-db``) a missing database fails."""
    if required:
        pytest.fail(message, pytrace=False)
    pytest.skip(message)
