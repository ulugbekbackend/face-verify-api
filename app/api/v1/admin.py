from __future__ import annotations

import uuid

from fastapi import APIRouter, Depends

from app.api.deps import SessionDep
from app.api.docs import ADMIN_ERRORS
from app.core.security import require_admin
from app.schemas.admin import ClientCreate, ClientOut, ClientUpdate, ClientWithKey
from app.services.client_service import ClientService

router = APIRouter(
    prefix="/admin",
    tags=["admin"],
    dependencies=[Depends(require_admin)],
    responses={**ADMIN_ERRORS},
)


@router.post(
    "/clients",
    response_model=ClientWithKey,
    status_code=201,
    summary="Create a client and its API key",
)
async def create_client(body: ClientCreate, session: SessionDep) -> ClientWithKey:
    """Create a client (a service that will call this API) and give it an API key.

    Needs the `X-Admin-Key` header. The new key is in `api_key` and is shown only in
    this response, so save it now. The service stores only its hash. The client sends the
    key in the `X-API-Key` header.
    """
    client, key = await ClientService(session).create(body.name)
    return ClientWithKey(**ClientOut.model_validate(client).model_dump(), api_key=key)


@router.get("/clients", response_model=list[ClientOut], summary="List clients")
async def list_clients(session: SessionDep) -> list[ClientOut]:
    """List all clients with their status. API keys are never shown."""
    clients = await ClientService(session).list_all()
    return [ClientOut.model_validate(c) for c in clients]


@router.patch(
    "/clients/{client_id}", response_model=ClientOut, summary="Enable or disable a client"
)
async def update_client(client_id: uuid.UUID, body: ClientUpdate, session: SessionDep) -> ClientOut:
    """Switch a client on or off with `is_active`.

    A disabled client's key stops working at once (`401`), but its data and history stay.
    """
    client = await ClientService(session).set_active(client_id, is_active=body.is_active)
    return ClientOut.model_validate(client)


@router.post(
    "/clients/{client_id}/rotate-key",
    response_model=ClientWithKey,
    summary="Replace a client's API key",
)
async def rotate_key(client_id: uuid.UUID, session: SessionDep) -> ClientWithKey:
    """Make a new API key for the client. The old key stops working immediately.

    Use it when a key was lost or leaked. The new key is shown only in this response.
    """
    client, key = await ClientService(session).rotate_key(client_id)
    return ClientWithKey(**ClientOut.model_validate(client).model_dump(), api_key=key)
