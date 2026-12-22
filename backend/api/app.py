from contextlib import asynccontextmanager
import json
import mimetypes
from pathlib import Path
from tempfile import TemporaryDirectory
import time
import uuid

import anyio
from starlette.applications import Starlette
from starlette.exceptions import HTTPException
from starlette.middleware import Middleware
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.middleware.cors import CORSMiddleware
from starlette.requests import Request
from starlette.responses import FileResponse, JSONResponse
from starlette.routing import Mount, Route
from starlette.staticfiles import StaticFiles

from backend.models.registry import ModelUnavailableError, registry
from backend.services.analytics import (
    build_overview,
    compute_task_metrics,
    get_clusters,
    get_distribution,
    get_predictions,
    get_unknowns,
)
from backend.services.inference import (
    predict_audio_file,
    predict_frog_features,
    predict_image_bytes,
)
from backend.utils.config import (
    AUDIO_EXTS,
    CLUSTER_TASKS,
    CORS_ORIGINS,
    FRONTEND_DIST,
    IMAGE_EXTS,
    INFERENCE_TIMEOUT_S,
    MAX_AUDIO_BYTES,
    MAX_IMAGE_BYTES,
    TASKS,
)
from backend.utils.logging import get_logger
from backend.utils.validation import (
    ValidationError,
    detect_extension,
    validate_audio_upload,
    validate_frog_features,
    validate_image_upload,
    validate_limit,
)

log = get_logger("echotrace.api")


class SecurityAndLoggingMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next):
        req_id = uuid.uuid4().hex[:10]
        start = time.perf_counter()
        try:
            response = await call_next(request)
        except Exception:
            log.exception("Unhandled error [%s] %s %s", req_id, request.method, request.url.path)
            response = JSONResponse(
                {"error": "Internal server error.", "request_id": req_id},
                status_code=500,
            )
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        response.headers["X-Request-ID"] = req_id
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "same-origin"
        response.headers["X-Frame-Options"] = "SAMEORIGIN"
        if request.url.path.startswith("/api/"):
            log.info(
                "%s %s -> %d (%.1f ms) [%s]",
                request.method,
                request.url.path,
                response.status_code,
                elapsed_ms,
                req_id,
            )
        return response


@asynccontextmanager
async def lifespan(_app: Starlette):
    log.info("Starting EchoTrace backend; warming up local models & encoders (no auto-download).")
    await anyio.to_thread.run_sync(registry.warmup, True)
    yield
    log.info("EchoTrace backend shutting down.")


def _error_response(message: str, status_code: int) -> JSONResponse:
    return JSONResponse({"error": message}, status_code=status_code)


async def _read_upload(request: Request, max_bytes: int):
    try:
        form = await request.form()
    except Exception:
        raise ValidationError("Invalid multipart form upload.")
    upload = form.get("file")
    if upload is None or not hasattr(upload, "read"):
        raise ValidationError("Missing 'file' field in multipart upload.")
    data = await upload.read(max_bytes + 1)
    if len(data) > max_bytes:
        raise ValidationError(f"Uploaded file exceeds maximum allowed size of {max_bytes // (1024 * 1024)} MB.")
    filename = getattr(upload, "filename", "upload") or "upload"
    content_type = getattr(upload, "content_type", None)
    return filename, content_type, data


async def _run_audio_inference(filename: str, content_type: str | None, data: bytes) -> JSONResponse:
    safe_name, ext = validate_audio_upload(filename, data, content_type)
    with TemporaryDirectory() as tmpdir:
        tmp_path = Path(tmpdir) / f"input{ext}"
        tmp_path.write_bytes(data)
        with anyio.fail_after(INFERENCE_TIMEOUT_S):
            result = await anyio.to_thread.run_sync(predict_audio_file, tmp_path, safe_name)
    return JSONResponse(result)


async def _run_image_inference(filename: str, content_type: str | None, data: bytes) -> JSONResponse:
    safe_name, _ext = validate_image_upload(filename, data, content_type)
    with anyio.fail_after(INFERENCE_TIMEOUT_S):
        result = await anyio.to_thread.run_sync(predict_image_bytes, data, safe_name)
    return JSONResponse(result)


async def health(_request: Request) -> JSONResponse:
    videos_dir = FRONTEND_DIST / "videos"
    videos = sorted(p.name for p in videos_dir.glob("*.mp4")) if videos_dir.exists() else []
    payload = registry.health()
    payload["videos"] = videos
    return JSONResponse(payload, status_code=200 if payload["ok"] else 503)


async def overview(_request: Request) -> JSONResponse:
    try:
        data = await anyio.to_thread.run_sync(build_overview)
        return JSONResponse(data)
    except ModelUnavailableError as exc:
        return _error_response(str(exc), 503)


async def metrics(request: Request) -> JSONResponse:
    task = request.path_params["task"]
    if task not in TASKS:
        return _error_response(f"Unknown task '{task}'.", 404)
    try:
        data = await anyio.to_thread.run_sync(compute_task_metrics, task)
        return JSONResponse(data)
    except ModelUnavailableError as exc:
        return _error_response(str(exc), 503)


async def predictions(request: Request) -> JSONResponse:
    task = request.path_params["task"]
    if task not in TASKS:
        return _error_response(f"Unknown task '{task}'.", 404)
    try:
        limit = validate_limit(request.query_params.get("limit"), default=200)
    except ValidationError as exc:
        return _error_response(str(exc), 400)
    status_filter = request.query_params.get("status")
    return JSONResponse(get_predictions(task, limit=limit, status_filter=status_filter))


async def unknowns(request: Request) -> JSONResponse:
    task = request.path_params["task"]
    if task not in TASKS:
        return _error_response(f"Unknown task '{task}'.", 404)
    try:
        limit = validate_limit(request.query_params.get("limit"), default=200)
    except ValidationError as exc:
        return _error_response(str(exc), 400)
    return JSONResponse(get_unknowns(task, limit=limit))


async def distribution(request: Request) -> JSONResponse:
    task = request.path_params["task"]
    if task not in TASKS:
        return _error_response(f"Unknown task '{task}'.", 404)
    return JSONResponse(get_distribution(task))


async def clusters(request: Request) -> JSONResponse:
    task = request.path_params["task"]
    if task not in CLUSTER_TASKS:
        return _error_response("DBSCAN clusters are available only for 'audio' and 'image'.", 404)
    return JSONResponse(get_clusters(task))


async def predict_audio(request: Request) -> JSONResponse:
    try:
        filename, content_type, data = await _read_upload(request, MAX_AUDIO_BYTES)
        return await _run_audio_inference(filename, content_type, data)
    except ValidationError as exc:
        return _error_response(str(exc), 400)
    except ModelUnavailableError as exc:
        return _error_response(str(exc), 503)
    except TimeoutError:
        return _error_response("Audio inference timed out.", 504)
    except RuntimeError as exc:
        log.error("Audio runtime error: %s", exc)
        return _error_response("Audio decoding service is unavailable.", 503)


async def predict_image(request: Request) -> JSONResponse:
    try:
        filename, content_type, data = await _read_upload(request, MAX_IMAGE_BYTES)
        return await _run_image_inference(filename, content_type, data)
    except ValidationError as exc:
        return _error_response(str(exc), 400)
    except ModelUnavailableError as exc:
        return _error_response(str(exc), 503)
    except TimeoutError:
        return _error_response("Image inference timed out.", 504)


async def predict_frog(request: Request) -> JSONResponse:
    try:
        body = await request.body()
        if not body:
            raise ValidationError("Request body is empty. Send JSON {'features': [22 floats]}.")
        if len(body) > 64 * 1024:
            raise ValidationError("JSON body exceeds maximum allowed size.")
        try:
            payload = json.loads(body)
        except json.JSONDecodeError as exc:
            raise ValidationError("Malformed JSON payload.") from exc
        features = validate_frog_features(payload)
        result = await anyio.to_thread.run_sync(predict_frog_features, features)
        return JSONResponse(result)
    except ValidationError as exc:
        return _error_response(str(exc), 400)
    except ModelUnavailableError as exc:
        return _error_response(str(exc), 503)


async def predict_dispatch(request: Request) -> JSONResponse:
    """Backward-compatible unified /api/predict route for audio/image uploads."""
    try:
        max_any = max(MAX_AUDIO_BYTES, MAX_IMAGE_BYTES)
        filename, content_type, data = await _read_upload(request, max_any)
        ext = detect_extension(filename)
        if ext in IMAGE_EXTS:
            return await _run_image_inference(filename, content_type, data)
        if ext in AUDIO_EXTS:
            return await _run_audio_inference(filename, content_type, data)
        raise ValidationError(
            f"Unsupported file type '{ext or 'unknown'}'. "
            f"Audio: {sorted(AUDIO_EXTS)}; Image: {sorted(IMAGE_EXTS)}"
        )
    except ValidationError as exc:
        return _error_response(str(exc), 400)
    except ModelUnavailableError as exc:
        return _error_response(str(exc), 503)
    except TimeoutError:
        return _error_response("Inference timed out.", 504)
    except RuntimeError as exc:
        log.error("Inference runtime error: %s", exc)
        return _error_response("Inference backend dependency unavailable.", 503)


async def spa_fallback(request: Request):
    req_path = request.path_params.get("path", "")
    if req_path.startswith("api/"):
        return _error_response("API endpoint not found.", 404)
    if FRONTEND_DIST.exists():
        dist_root = FRONTEND_DIST.resolve()
        if req_path:
            candidate = (FRONTEND_DIST / req_path).resolve()
            if candidate.is_file() and candidate.is_relative_to(dist_root):
                media_type, _ = mimetypes.guess_type(str(candidate))
                return FileResponse(candidate, media_type=media_type)
        index_file = FRONTEND_DIST / "index.html"
        if index_file.exists():
            return FileResponse(index_file)
    return JSONResponse({"message": "EchoTrace API running. Build frontend/ to serve the UI here."})


async def http_exception_handler(_request: Request, exc: HTTPException) -> JSONResponse:
    return _error_response(str(exc.detail), exc.status_code)


def create_app(use_lifespan: bool = True) -> Starlette:
    routes = [
        Route("/api/health", health, methods=["GET"]),
        Route("/api/overview", overview, methods=["GET"]),
        Route("/api/metrics/{task}", metrics, methods=["GET"]),
        Route("/api/predictions/{task}", predictions, methods=["GET"]),
        Route("/api/unknowns/{task}", unknowns, methods=["GET"]),
        Route("/api/distribution/{task}", distribution, methods=["GET"]),
        Route("/api/clusters/{task}", clusters, methods=["GET"]),
        Route("/api/predict/audio", predict_audio, methods=["POST"]),
        Route("/api/predict/image", predict_image, methods=["POST"]),
        Route("/api/predict/frog", predict_frog, methods=["POST"]),
        Route("/api/predict", predict_dispatch, methods=["POST"]),
    ]

    if (FRONTEND_DIST / "assets").exists():
        routes.append(Mount("/assets", StaticFiles(directory=str(FRONTEND_DIST / "assets")), name="assets"))

    routes.append(Route("/{path:path}", spa_fallback, methods=["GET"]))

    middleware = [
        Middleware(SecurityAndLoggingMiddleware),
        Middleware(
            CORSMiddleware,
            allow_origins=CORS_ORIGINS,
            allow_methods=["GET", "POST", "OPTIONS"],
            allow_headers=["Content-Type", "Accept"],
        ),
    ]

    return Starlette(
        debug=False,
        routes=routes,
        middleware=middleware,
        exception_handlers={HTTPException: http_exception_handler},
        lifespan=lifespan if use_lifespan else None,
    )


app = create_app(use_lifespan=True)
