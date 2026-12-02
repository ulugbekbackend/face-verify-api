"""Command line tools.

``python -m app.cli create-client --name <name>``: create an API client and print its key.
``python -m app.cli purge-images``: delete stored verification photos older than RETENTION_DAYS.
"""

from __future__ import annotations

import argparse
import asyncio
from typing import TYPE_CHECKING

from app.core.config import get_settings
from app.core.database import create_engine, create_sessionmaker
from app.services.client_service import ClientService
from app.services.retention_service import RetentionService
from app.storage.local import LocalStorage

if TYPE_CHECKING:
    from app.core.config import Settings
    from app.models import ApiClient


async def create_client(name: str, settings: Settings) -> tuple[ApiClient, str]:
    """Create a client and return it with its plain API key (the only time it exists)."""
    engine = create_engine(settings)
    try:
        async with create_sessionmaker(engine)() as session:
            return await ClientService(session).create(name)
    finally:
        await engine.dispose()


async def purge_images(settings: Settings) -> int:
    """Delete verification photos older than ``RETENTION_DAYS``. Returns how many were purged."""
    engine = create_engine(settings)
    try:
        async with create_sessionmaker(engine)() as session:
            service = RetentionService(session, LocalStorage(settings.storage_dir))
            return await service.purge_images(settings.retention_days)
    finally:
        await engine.dispose()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="python -m app.cli", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    create = commands.add_parser("create-client", help="create an API client and print its key")
    create.add_argument("--name", required=True, help="client name, e.g. attendance")
    commands.add_parser(
        "purge-images", help="delete stored verification photos older than RETENTION_DAYS"
    )
    args = parser.parse_args(argv)
    if args.command == "create-client":
        client, key = asyncio.run(create_client(args.name, get_settings()))
        print(f"Client created: {client.name} ({client.id})")
        print(f"API key (shown once, store it safely): {key}")
    elif args.command == "purge-images":
        settings = get_settings()
        purged = asyncio.run(purge_images(settings))
        print(f"Purged photos of {purged} verifications older than {settings.retention_days} days")


if __name__ == "__main__":
    main()
