from __future__ import annotations

from fastapi import APIRouter

from app.api.v1 import admin, detect, subjects, verifications, verify

router = APIRouter(prefix="/v1")
router.include_router(detect.router)
router.include_router(verify.router)
router.include_router(subjects.router)
router.include_router(verifications.router)
router.include_router(admin.router)
