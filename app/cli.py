"""Command line tools. Usage: ``python -m app.cli create-client --name <name>``."""

from __future__ import annotations

import argparse
import asyncio

from app.core.config import get_settings
from app.core.database import create_engine, create_sessionmaker
from app.services.client_service import ClientService


async def _create_client(name: str) -> None:
    engine = create_engine(get_settings())
    try:
        async with create_sessionmaker(engine)() as session:
            client, key = await ClientService(session).create(name)
    finally:
        await engine.dispose()
    print(f"Client created: {client.name} ({client.id})")
    print(f"API key (shown once, store it safely): {key}")


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m app.cli", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    create = commands.add_parser("create-client", help="create an API client and print its key")
    create.add_argument("--name", required=True, help="client name, e.g. attendance")
    args = parser.parse_args()
    if args.command == "create-client":
        asyncio.run(_create_client(args.name))


if __name__ == "__main__":
    main()
