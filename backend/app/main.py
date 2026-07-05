from contextlib import asynccontextmanager
import asyncio
import json
import time
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.config import get_settings, settings
from app.database import init_db
from app.routers import admin, auth, billing, clean, library
from app.services.retention import retention_loop


FRONTEND_DIST = Path(__file__).resolve().parents[2] / "frontend" / "dist"
_DEBUG_LOG = Path(__file__).resolve().parents[2] / "debug-d8083a.log"


def _agent_log(message: str, data: dict, hypothesis_id: str = "H4") -> None:
    # #region agent log
    try:
        payload = {
            "sessionId": "d8083a",
            "timestamp": int(time.time() * 1000),
            "location": "main.py:startup",
            "message": message,
            "data": data,
            "hypothesisId": hypothesis_id,
        }
        with _DEBUG_LOG.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(payload, default=str) + "\n")
    except Exception:
        pass
    # #endregion


@asynccontextmanager
async def lifespan(_app: FastAPI):
    init_db()
    _agent_log(
        "backend_started",
        {
            "frontend_dist": FRONTEND_DIST.exists(),
            "index_html": (FRONTEND_DIST / "index.html").exists(),
        },
    )
    task = asyncio.create_task(retention_loop())
    yield
    task.cancel()
    try:
        await task
    except asyncio.CancelledError:
        pass


app = FastAPI(
    title="ClearSheet API",
    description="Remove handwriting from worksheets using OpenCV with optional OpenRouter AI.",
    version="2.0.0",
    lifespan=lifespan,
)

_origins = [
    settings.frontend_origin,
    settings.frontend_url,
    "http://127.0.0.1:5173",
    "http://localhost:5173",
    "http://127.0.0.1:8000",
    "http://localhost:8000",
]
if settings.frontend_origin not in _origins:
    _origins.append(settings.frontend_origin)

app.add_middleware(
    CORSMiddleware,
    allow_origins=list(dict.fromkeys(_origins)),
    allow_origin_regex=r"https?://(192\.168\.\d{1,3}\.\d{1,3}|10\.\d{1,3}\.\d{1,3}\.\d{1,3}|172\.(1[6-9]|2\d|3[01])\.\d{1,3}\.\d{1,3})(:\d+)?",
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
    expose_headers=[
        "X-Pages-Remaining",
        "X-Daily-Limit",
        "X-Quality-Score",
        "X-Confidence-Percent",
        "X-Confidence-Detail",
        "X-AI-Used",
        "Content-Disposition",
    ],
)

app.include_router(clean.router)
app.include_router(auth.router)
app.include_router(library.router)
app.include_router(billing.router)
app.include_router(admin.router)


@app.get("/")
async def root():
    index = FRONTEND_DIST / "index.html"
    if index.exists():
        return FileResponse(index)
    return {"message": "ClearSheet API — see /docs for endpoints"}


if FRONTEND_DIST.exists():
    assets_dir = FRONTEND_DIST / "assets"
    if assets_dir.is_dir():
        app.mount("/assets", StaticFiles(directory=assets_dir), name="assets")

    @app.get("/{full_path:path}", include_in_schema=False)
    async def spa_fallback(full_path: str):
        reserved = ("api", "docs", "redoc", "openapi.json")
        if full_path.split("/")[0] in reserved:
            return {"detail": "Not Found"}
        file_path = FRONTEND_DIST / full_path
        if file_path.is_file():
            return FileResponse(file_path)
        return FileResponse(FRONTEND_DIST / "index.html")
