from __future__ import annotations

from typing import TYPE_CHECKING

import httpx
import pytest

from app import cli
from tests.helpers import encode, person_image

if TYPE_CHECKING:
    from app.core.config import Settings


async def test_created_client_key_works_and_is_returned_once(
    client: httpx.AsyncClient, test_settings: Settings
) -> None:
    created, key = await cli.create_client("attendance", test_settings)
    assert created.name == "attendance"
    assert key.startswith("fva_")
    files = {"image": ("a.png", encode(person_image()), "image/png")}
    response = await client.post("/v1/detect", files=files, headers={"X-API-Key": key})
    assert response.status_code == 200


def test_cli_prints_the_key_once(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], test_settings: Settings
) -> None:
    monkeypatch.setattr(cli, "get_settings", lambda: test_settings)
    cli.main(["create-client", "--name", "from-cli"])
    output = capsys.readouterr().out
    assert "Client created: from-cli" in output
    assert "fva_" in output


def test_cli_requires_a_name() -> None:
    with pytest.raises(SystemExit):
        cli.main(["create-client"])
