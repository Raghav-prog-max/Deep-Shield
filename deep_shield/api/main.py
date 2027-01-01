"""DEEP SHIELD API — Modules 01–04 (Threat, Deepfake, Video Events, Forensics).

    uvicorn deep_shield.api.main:app --host 0.0.0.0 --port 8002
    open http://localhost:8002/docs
"""
from contextlib import asynccontextmanager
import os

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from deep_shield.api.routes_deepfake import get_engine, router as m02_router
from deep_shield.api.routes_forensics import get_engine as get_m04_engine, router as m04_router
from deep_shield.api.routes_intelligence import router as intelligence_router
from deep_shield.api.routes_threat import get_engine as get_m01_engine, router as m01_router
from deep_shield.api.routes_video_events import get_engine as get_m03_engine, router as m03_router
from deep_shield.api.uploads import image_only, max_upload_mb


@asynccontextmanager
async def lifespan(_app: FastAPI):
    if image_only():               # the small public server: only the worker loads models, to save memory
        yield
        return
    try:
        get_m01_engine().health()
        get_engine().warmup()      # load M02 SigLIP2 + trained face head + YuNet
        get_m03_engine().health()  # load M03 PyTorch Temporal GRU weights
        get_m04_engine().health()  # load M04 calibrated forensics parameters
    except Exception as exc:       # noqa: BLE001 — /api/v1/intelligence/models reports details
        print(f"[DEEP SHIELD] warm-up warning: {exc}")
    yield


_cors_origins = [
    o.strip()
    for o in os.getenv(
        "DEEPSHIELD_CORS_ORIGINS",
        "http://localhost:3000,http://127.0.0.1:3000,https://deep-shield-sooty.vercel.app",
    ).split(",")
    if o.strip()
]
app = FastAPI(title="DEEP SHIELD — Modules 01–04 API", version="0.4.0", lifespan=lifespan)


@app.middleware("http")
async def reject_oversized_body(request: Request, call_next):
    """FastAPI stores the whole body before a route runs, so refuse large requests by header first."""
    if request.method == "POST":
        length = request.headers.get("content-length", "")
        if not length.isdigit():
            return JSONResponse({"detail": "Content-Length header required"}, status_code=411)
        if int(length) > (max_upload_mb() + 1) << 20:      # 1 MB spare for the form fields
            return JSONResponse({"detail": f"File exceeds {max_upload_mb()} MB limit"}, status_code=413)
    return await call_next(request)


# Added last so it wraps the check above: browsers must see CORS headers on refusals too.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"] if "*" in _cors_origins else _cors_origins,
    allow_methods=["*"],
    allow_headers=["*"],
    allow_private_network=True,
)


app.include_router(m02_router)
app.include_router(m01_router)
app.include_router(m03_router)
app.include_router(m04_router)
app.include_router(intelligence_router)
