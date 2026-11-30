from __future__ import annotations

import uuid

from fastapi import APIRouter, Depends

from app.api.deps import SessionDep
from app.core.security import require_admin
from app.schemas.admin import ClientCreate, ClientOut, ClientUpdate, ClientWithKey
from app.services.client_service import ClientService

router = APIRouter(prefix="/admin", tags=["admin"], dependencies=[Depends(require_admin)])


@router.post("/clients", response_model=ClientWithKey, status_code=201)
async def create_client(body: ClientCreate, session: SessionDep) -> ClientWithKey:
    """Create a client. The API key is returned once and cannot be read again."""
    client, key = await ClientService(session).create(body.name)
    return ClientWithKey(**ClientOut.model_validate(client).model_dump(), api_key=key)


@router.get("/clients", response_model=list[ClientOut])
async def list_clients(session: SessionDep) -> list[ClientOut]:
    clients = await ClientService(session).list_all()
    return [ClientOut.model_validate(c) for c in clients]


@router.patch("/clients/{client_id}", response_model=ClientOut)
async def update_client(client_id: uuid.UUID, body: ClientUpdate, session: SessionDep) -> ClientOut:
    """Enable or disable a client (a disabled client's key stops working)."""
    client = await ClientService(session).set_active(client_id, is_active=body.is_active)
    return ClientOut.model_validate(client)


@router.post("/clients/{client_id}/rotate-key", response_model=ClientWithKey)
async def rotate_key(client_id: uuid.UUID, session: SessionDep) -> ClientWithKey:
    """Issue a new key; the old one stops working immediately."""
    client, key = await ClientService(session).rotate_key(client_id)
    return ClientWithKey(**ClientOut.model_validate(client).model_dump(), api_key=key)
