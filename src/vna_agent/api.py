from __future__ import annotations

import logging
import re
import time
from pathlib import Path

from fastapi.concurrency import run_in_threadpool
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel
from starlette.requests import Request

from .gemini_client import GeminiRateLimitError
from .service import build_services, find_chunk_by_id

def _resolve_project_dir() -> Path:
    candidates = [
        Path(__file__).resolve().parents[2],
        Path.cwd(),
        Path("/app"),
    ]
    for candidate in candidates:
        if (candidate / "templates").exists() and (candidate / "static").exists():
            return candidate
    raise RuntimeError("Unable to resolve project directory containing templates/static")


BASE_DIR = _resolve_project_dir()
TEMPLATES_DIR = BASE_DIR / "templates"
STATIC_DIR = BASE_DIR / "static"
DATA_DIR = BASE_DIR / "data"
IMAGE_PATTERN = re.compile(r"!\[[^\]]*\]\(([^)]+)\)")

app = FastAPI(title="VNA Multi-Agent POC")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
if DATA_DIR.exists():
    app.mount("/artifacts", StaticFiles(directory=DATA_DIR), name="artifacts")
templates = Jinja2Templates(directory=str(TEMPLATES_DIR))
services = None
logger = logging.getLogger("uvicorn.error")


def get_services():
    global services
    if services is None:
        services = build_services()
    return services


class ChatRequest(BaseModel):
    session_id: str
    message: str


class ImportRequestJob(BaseModel):
    request_id: str
    source_file: str | None = None


@app.middleware("http")
async def ingest_request_logging(request: Request, call_next):
    if request.url.path == "/ingest":
        logger.info(
            "Ingest HTTP request received: method=%s content_length=%s",
            request.method,
            request.headers.get("content-length", "unknown"),
        )
    response = await call_next(request)
    if request.url.path == "/ingest":
        logger.info("Ingest HTTP response sent: status=%s", response.status_code)
    return response


@app.get("/", response_class=HTMLResponse)
async def home(request: Request) -> HTMLResponse:
    return templates.TemplateResponse(
        request=request,
        name="index.html",
        context={},
    )


@app.post("/chat")
async def chat(payload: ChatRequest) -> dict:
    message = payload.message.strip()
    if not message:
        raise HTTPException(status_code=400, detail="Message is empty")
    try:
        return get_services().orchestrator.chat(payload.session_id, message)
    except GeminiRateLimitError as exc:
        raise HTTPException(status_code=429, detail=str(exc)) from exc


@app.post("/ingest")
async def ingest(request: Request) -> dict:
    form = await request.form()
    form_files = form.getlist("files")
    files = [f for f in form_files if hasattr(f, "filename") and hasattr(f, "read")]
    if not files:
        raise HTTPException(status_code=400, detail="No file uploaded with form field 'files'")

    saved_paths: list[Path] = []
    svc = get_services()
    batch_dir = svc.config.uploads_dir / time.strftime("%Y%m%d-%H%M%S")
    batch_dir.mkdir(parents=True, exist_ok=True)
    logger.info("Ingest started: files=%s batch_dir=%s", [f.filename for f in files], str(batch_dir))

    for file in files:
        name = Path(file.filename or "upload.pdf").name
        if not name.lower().endswith(".pdf"):
            raise HTTPException(status_code=400, detail=f"Unsupported file: {name}")
        destination = batch_dir / name
        destination.write_bytes(await file.read())
        saved_paths.append(destination)

    try:
        result = await run_in_threadpool(svc.submit_ingest_jobs, saved_paths)
        jobs = result.get("jobs", [])
        failed_count = sum(1 for j in jobs if str(j.get("status", "")).lower() == "failed")
        submitted_count = int(result.get("submitted", 0))
        logger.info(
            "Ingest jobs submitted: files=%s submitted=%s failed=%s",
            [p.name for p in saved_paths],
            submitted_count,
            failed_count,
        )
        if submitted_count > 0 and failed_count == submitted_count:
            raise HTTPException(status_code=400, detail={"status": "failed", **result})
        if failed_count > 0:
            return {"status": "accepted_with_errors", **result}
        return {"status": "accepted", **result}
    except GeminiRateLimitError as exc:
        logger.warning("Ingest failed due to Gemini rate-limit: %s", str(exc))
        raise HTTPException(status_code=429, detail=str(exc)) from exc
    except ValueError as exc:
        logger.warning("Ingest rejected: %s", str(exc))
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("Ingest failed: %s", str(exc))
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.get("/ingest/jobs")
async def ingest_jobs(refresh: bool = False) -> dict:
    try:
        jobs = await run_in_threadpool(get_services().get_ingest_jobs, refresh)
        return {"jobs": jobs}
    except Exception as exc:
        logger.exception("Ingest jobs query failed: %s", str(exc))
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/ingest/jobs/refresh")
async def ingest_jobs_refresh() -> dict:
    try:
        jobs = await run_in_threadpool(get_services().refresh_and_get_ingest_jobs)
        return {"jobs": jobs}
    except Exception as exc:
        logger.exception("Ingest jobs refresh failed: %s", str(exc))
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/ingest/jobs/import-request")
async def ingest_jobs_import_request(payload: ImportRequestJob) -> dict:
    try:
        result = await run_in_threadpool(
            get_services().import_request_job,
            payload.request_id,
            payload.source_file,
        )
        return {"status": "accepted", **result}
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Ingest job import failed: %s", str(exc))
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.get("/source/{chunk_id}")
async def source(chunk_id: str) -> dict:
    chunk = find_chunk_by_id(get_services().config.index_cache_path, chunk_id)
    if not chunk:
        raise HTTPException(status_code=404, detail="Chunk not found")
    image_ref = None
    image_url = None
    match = IMAGE_PATTERN.search(chunk.text or "")
    if match:
        image_ref = Path(match.group(1)).name
        doc_stem = Path(chunk.source_file).stem
        image_path = get_services().config.data_dir / "marker_output" / doc_stem / image_ref
        if image_path.exists():
            image_url = f"/artifacts/marker_output/{doc_stem}/{image_ref}"
    return {
        "chunk_id": chunk.chunk_id,
        "source_file": chunk.source_file,
        "page": chunk.page,
        "section": chunk.section,
        "anchor": chunk.anchor,
        "block_type": chunk.block_type,
        "text": chunk.text,
        "image_ref": image_ref,
        "image_url": image_url,
    }
