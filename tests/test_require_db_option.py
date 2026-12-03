from __future__ import annotations

import pytest

from tests.conftest import database_unavailable


def test_missing_database_skips_by_default() -> None:
    with pytest.raises(pytest.skip.Exception):
        database_unavailable("no database", required=False)


def test_missing_database_fails_when_required() -> None:
    with pytest.raises(pytest.fail.Exception):
        database_unavailable("no database", required=True)
