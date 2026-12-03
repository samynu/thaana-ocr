from __future__ import annotations

import secrets
import shutil
import tempfile
import threading
import uuid
from pathlib import Path

from fastapi import FastAPI, File, Form, Header, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from thaana_ocr.preprocessing.images import load_image


DEFAULT_MAX_NEW_TOKENS = 2048
MAX_NEW_TOKENS_LIMIT = 8192
MAX_IMAGE_BYTES = 25 * 1024 * 1024
RETRY_AFTER_SECONDS = "30"
_IMAGE_TYPES = {
    "image/jpeg",
    "image/jpg",
    "image/png",
    "image/webp",
    "image/tiff",
    "image/tif",
}
_IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".tif", ".tiff"}


class ApiError(Exception):
    def __init__(self, status: int, code: str, message: str, headers: dict[str, str] | None = None):
        self.status = status
        self.code = code
        self.message = message
        self.headers = headers or {}


def create_app(pipeline, token: str) -> FastAPI:
    """Serve one-page transcriptions. The token is required because the host is public."""
    if not token:
        raise ValueError("token is required")

    app = FastAPI(title="Thaana OCR", version="1")
    lock = threading.Lock()
    jobs: dict[str, dict] = {}
    jobs_lock = threading.Lock()

    @app.middleware("http")
    async def request_id(request: Request, call_next):
        incoming = request.headers.get("x-request-id")
        request.state.request_id = incoming or str(uuid.uuid4())
        response = await call_next(request)
        response.headers["X-Request-Id"] = request.state.request_id
        return response

    @app.exception_handler(ApiError)
    async def api_error(_request: Request, exc: ApiError):
        return JSONResponse(
            status_code=exc.status,
            content={"code": exc.code, "message": exc.message},
            headers=exc.headers,
        )

    @app.exception_handler(RequestValidationError)
    async def invalid_request(_request: Request, _exc: RequestValidationError):
        return JSONResponse(
            status_code=422,
            content={"code": "invalid_image", "message": "The image file is required."},
        )

    @app.exception_handler(Exception)
    async def unexpected(_request: Request, _exc: Exception):
        return JSONResponse(
            status_code=500,
            content={"code": "inference_failed", "message": "Transcription failed."},
        )

    @app.get("/v1/health")
    def health():
        return {"status": "ok"}

    @app.post("/v1/transcriptions")
    def create_transcription(
        image: UploadFile | None = File(default=None),
        max_new_tokens: str | None = Form(default=None),
        authorization: str | None = Header(default=None),
    ):
        _require_token(authorization, token)
        token_limit = _max_new_tokens(max_new_tokens)
        filename, payload = _read_image(image)
        if not lock.acquire(blocking=False):
            raise ApiError(
                503,
                "busy",
                "A transcription is already running.",
                {"Retry-After": RETRY_AFTER_SECONDS},
            )
        job_id = str(uuid.uuid4())
        try:
            path = _prepare_image(filename, payload)
        except Exception:
            lock.release()
            raise
        _save_job(jobs, jobs_lock, {"id": job_id, "status": "running"})
        threading.Thread(
            target=_run_transcription,
            args=(pipeline, jobs, jobs_lock, lock, job_id, filename, path, token_limit),
            daemon=True,
        ).start()
        return JSONResponse(
            status_code=202,
            content={"id": job_id, "status": "running"},
            headers={"Location": f"/v1/transcriptions/{job_id}"},
        )

    @app.get("/v1/transcriptions/{job_id}")
    def get_transcription(
        job_id: str,
        authorization: str | None = Header(default=None),
    ):
        _require_token(authorization, token)
        job = _load_job(jobs, jobs_lock, job_id)
        if job is None:
            raise ApiError(404, "not_found", "No transcription with that id.")
        return job

    return app


def _require_token(authorization: str | None, token: str) -> None:
    scheme, _, presented = (authorization or "").partition(" ")
    if scheme.lower() != "bearer" or not presented or not secrets.compare_digest(presented, token):
        raise ApiError(401, "unauthorized", "A bearer token is required.")


def _max_new_tokens(value: str | None) -> int:
    if value is None or value == "":
        return DEFAULT_MAX_NEW_TOKENS
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        parsed = 0
    if parsed < 1 or parsed > MAX_NEW_TOKENS_LIMIT:
        raise ApiError(
            422,
            "invalid_max_new_tokens",
            f"max_new_tokens must be an integer from 1 to {MAX_NEW_TOKENS_LIMIT}.",
        )
    return parsed


def _read_image(image: UploadFile | None) -> tuple[str, bytes]:
    if image is None or not image.filename:
        raise ApiError(422, "invalid_image", "The image file is required.")
    content_type = (image.content_type or "").split(";", 1)[0].strip().lower()
    filename = Path(image.filename).name
    suffix = Path(filename).suffix.lower()
    if content_type and content_type not in _IMAGE_TYPES and suffix not in _IMAGE_SUFFIXES:
        raise ApiError(422, "invalid_image", "The image must be PNG, JPEG, WebP, or TIFF.")
    if not content_type and suffix not in _IMAGE_SUFFIXES:
        raise ApiError(422, "invalid_image", "The image must be PNG, JPEG, WebP, or TIFF.")
    payload = image.file.read(MAX_IMAGE_BYTES + 1)
    if not payload:
        raise ApiError(422, "invalid_image", "The image file is empty.")
    if len(payload) > MAX_IMAGE_BYTES:
        raise ApiError(413, "payload_too_large", "The image must be 25 MB or smaller.")
    return filename, payload


def _save_job(jobs: dict[str, dict], jobs_lock: threading.Lock, job: dict) -> None:
    with jobs_lock:
        jobs[job["id"]] = job


def _load_job(jobs: dict[str, dict], jobs_lock: threading.Lock, job_id: str) -> dict | None:
    with jobs_lock:
        job = jobs.get(job_id)
        return None if job is None else dict(job)


def _prepare_image(filename: str, payload: bytes) -> Path:
    directory = Path(tempfile.mkdtemp())
    path = directory / filename
    path.write_bytes(payload)
    try:
        load_image(path)
    except Exception as exc:
        shutil.rmtree(directory, ignore_errors=True)
        raise ApiError(422, "invalid_image", "The image could not be read.") from exc
    return path


def _run_transcription(pipeline, jobs, jobs_lock, lock, job_id: str, filename: str, path: Path, max_new_tokens: int) -> None:
    try:
        body = _transcribe(pipeline, filename, path, max_new_tokens)
        _save_job(jobs, jobs_lock, {"id": job_id, "status": "succeeded", **body})
    except ApiError as exc:
        _save_job(jobs, jobs_lock, {
            "id": job_id,
            "status": "failed",
            "code": exc.code,
            "message": exc.message,
        })
    except Exception:
        _save_job(jobs, jobs_lock, {
            "id": job_id,
            "status": "failed",
            "code": "inference_failed",
            "message": "Transcription failed.",
        })
    finally:
        shutil.rmtree(path.parent, ignore_errors=True)
        lock.release()


def _transcribe(pipeline, filename: str, path: Path, max_new_tokens: int) -> dict:
    previous = pipeline.ocr.max_new_tokens
    pipeline.ocr.max_new_tokens = max_new_tokens
    try:
        result = pipeline.process(str(path))
    finally:
        pipeline.ocr.max_new_tokens = previous
    return {
        "text": result["text"],
        "language": result["language"],
        "script": result["script"],
        "direction": result["direction"],
        "filename": filename,
        "regions": result["regions"],
        "tables": result["tables"],
        "warnings": result["warnings"],
    }
