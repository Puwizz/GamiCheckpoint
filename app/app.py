import io
import logging
import os
import re
import sys
import threading
import time
import uuid
from typing import Optional
import torch
from PIL import Image, UnidentifiedImageError
from contextlib import asynccontextmanager
from fastapi import FastAPI, File, UploadFile, Query, Path, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse, JSONResponse
from starlette.concurrency import run_in_threadpool

_SRC_DIR = os.path.normpath(os.path.join(os.path.dirname(__file__), "..", "src"))
if _SRC_DIR not in sys.path:
    sys.path.append(_SRC_DIR)
from figure_registry import registry
from inference import StepVerifier
from step_config import STEP_CLASSES


def _configure_logging() -> logging.Logger:
    level_name = os.environ.get("LOG_LEVEL", "INFO").upper()
    level = getattr(logging, level_name, logging.INFO)
    pkg_logger = logging.getLogger("gamisenpai")
    pkg_logger.setLevel(level)
    if not logging.getLogger().handlers and not pkg_logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s %(message)s"))
        pkg_logger.addHandler(handler)
        pkg_logger.propagate = False
    return logging.getLogger("gamisenpai.api")


logger = _configure_logging()


class InvalidImageError(ValueError):
    """Raised when uploaded image bytes cannot be decoded into a valid image."""


class InferenceBusyError(RuntimeError):
    """Raised when waiting for a figure verifier lock times out."""


REQUEST_ID_PATTERN = re.compile(r"^[A-Za-z0-9._:-]{1,64}$")
MAX_IMAGE_PIXELS = 25_000_000
INFERENCE_LOCK_TIMEOUT_SECONDS = float(os.environ.get("INFERENCE_LOCK_TIMEOUT_SECONDS", "5.0"))


def _resolve_request_id(raw_id: Optional[str]) -> str:
    if raw_id and REQUEST_ID_PATTERN.fullmatch(raw_id):
        return raw_id
    return uuid.uuid4().hex[:12]

BASE_DIR = os.path.dirname(__file__)
STATIC_DIR = os.path.join(BASE_DIR, "..", "frontend", "dist")
VIDEOS_DIR = os.path.join(BASE_DIR, "..", "frontend", "public", "videos")

MAX_UPLOAD_SIZE = 10 * 1024 * 1024
ALLOWED_IMAGE_TYPES = {"image/jpeg", "image/png", "image/webp", "image/bmp"}
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class AppState:
    def __init__(self):
        self.registry = registry
        self.verifiers = {}
        self.default_classes = list(STEP_CLASSES)
        self._locks_guard = threading.Lock()
        self._verifier_locks: dict[str, threading.Lock] = {}

    def get_verifier_lock(self, figure_id: str) -> threading.Lock:
        with self._locks_guard:
            lock = self._verifier_locks.get(figure_id)
            if lock is None:
                lock = threading.Lock()
                self._verifier_locks[figure_id] = lock
            return lock

    def load(self):
        self.registry.load()
        logger.info("Loaded %d origami figure specifications: %s", len(self.registry), list(self.registry.keys()))
        for figure_id, fig_config in self.registry.items():
            if fig_config.get("status") == "available":
                try:
                    verifier = self.registry.get_verifier(figure_id, device=str(DEVICE))
                    if verifier is not None:
                        self.verifiers[figure_id] = verifier
                except Exception as e:
                    logger.error("Failed to initialize verifier for available figure '%s': %s", figure_id, e)
                    self.verifiers[figure_id] = None

    def get_verifier(self, figure_id: str):
        if figure_id not in self.verifiers:
            if figure_id in self.registry:
                try:
                    v = self.registry.get_verifier(figure_id, device=str(DEVICE))
                    if v is not None:
                        self.verifiers[figure_id] = v
                except Exception as e:
                    logger.error("Failed to dynamically load verifier for figure '%s': %s", figure_id, e)
        return self.verifiers.get(figure_id)

    def get_classes(self, figure_id: str):
        verifier = self.get_verifier(figure_id)
        if verifier and hasattr(verifier, "classes"):
            return list(verifier.classes)
        reg_classes = self.registry.get_classes(figure_id)
        if reg_classes:
            return list(reg_classes)
        return self.default_classes


state = AppState()


@asynccontextmanager
async def lifespan(app: FastAPI):
    state.load()
    yield
    state.verifiers.clear()
    state.registry.clear_verifiers()


app = FastAPI(title="GamiSenpai API", lifespan=lifespan)

DEFAULT_CORS_ORIGINS = [
    "http://localhost:5173",
    "http://127.0.0.1:5173",
    "http://localhost:3000",
    "http://127.0.0.1:3000",
]
cors_origins_env = os.environ.get("CORS_ORIGINS")
if cors_origins_env:
    cors_origins = [origin.strip() for origin in cors_origins_env.split(",") if origin.strip()]
else:
    cors_origins = DEFAULT_CORS_ORIGINS

app.add_middleware(
    CORSMiddleware,
    allow_origins=cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def request_context_middleware(request: Request, call_next):
    request_id = _resolve_request_id(request.headers.get("X-Request-ID"))
    request.state.request_id = request_id
    start = time.perf_counter()
    response = await call_next(request)
    elapsed_ms = (time.perf_counter() - start) * 1000.0
    response.headers["X-Request-ID"] = request_id
    response.headers["X-Process-Time-Ms"] = f"{elapsed_ms:.2f}"
    if request.url.path in ("/", "/index.html") or request.url.path.endswith(".html"):
        response.headers["Cache-Control"] = "no-cache, no-store, must-revalidate"
        response.headers["Pragma"] = "no-cache"
        response.headers["Expires"] = "0"
    return response


def make_error_response(
    status_code: int,
    detail: str,
    extra: Optional[dict] = None,
    headers: Optional[dict] = None,
) -> JSONResponse:
    """Return a consistent error JSON response containing both RFC-standard 'detail' and 'error' keys."""
    content = {
        "detail": detail,
        "error": detail,
    }
    if extra:
        content.update(extra)
    return JSONResponse(status_code=status_code, content=content, headers=headers)


@app.exception_handler(HTTPException)
async def http_exception_handler(request, exc: HTTPException):
    return JSONResponse(
        status_code=exc.status_code,
        content={"detail": exc.detail, "error": str(exc.detail)},
        headers=exc.headers,
    )


@app.get("/api/figures")
async def list_figures(reload: bool = Query(False, description="Force reload registry from disk")):
    if reload:
        if os.environ.get("APP_ENV") == "production":
            return make_error_response(403, "Registry reload is disabled in production mode.")
        state.registry.load(force_reload=True)
        state.verifiers.clear()
    return state.registry.list_summaries()


@app.get("/api/figures/{figure_id}")
async def get_figure_detail(
    figure_id: str = Path(..., pattern=r"^[a-z0-9_-]{1,64}$", description="Figure identifier"),
):
    fig = state.registry.get(figure_id)
    if not fig:
        raise HTTPException(status_code=404, detail=f"Origami figure '{figure_id}' not found.")
    return fig


@app.get("/api/health")
async def health_check():
    default_figure = next(
        (fid for fid, cfg in state.registry.items() if cfg.get("status") == "available"),
        "crane",
    )
    verifier_ready = state.get_verifier(default_figure) is not None
    registry_ready = len(state.registry) > 0
    is_healthy = verifier_ready and registry_ready
    status_code = 200 if is_healthy else 503
    return JSONResponse(
        status_code=status_code,
        content={
            "status": "healthy" if is_healthy else "unhealthy",
            "model_loaded": verifier_ready,
            "figure_count": len(state.registry),
        },
    )


@app.get("/api/model-info")
async def model_info(
    figure: str = Query("crane", pattern=r"^[a-z0-9_-]{1,64}$", description="Target origami figure ID"),
):
    target_verifier = state.get_verifier(figure)
    return {
        "task": "instance-segmentation",
        "figure": figure,
        "classes": state.get_classes(figure),
        "model_loaded": target_verifier is not None,
        "available_figures": list(state.registry.keys()),
    }


@app.post("/api/predict")
async def predict_frame(
    request: Request,
    file: UploadFile = File(...),
    figure: str = Query("crane", pattern=r"^[a-z0-9_-]{1,64}$", description="Target origami figure ID"),
    expected_step: Optional[int] = Query(None, ge=1, le=20, description="Current step number expected by the session"),
):
    request_id = getattr(request.state, "request_id", uuid.uuid4().hex[:12])
    fig_config = state.registry.get(figure)
    if not fig_config:
        return make_error_response(status_code=404, detail=f"Origami figure '{figure}' does not exist.")

    if fig_config.get("status") != "available":
        return make_error_response(
            status_code=400,
            detail=f"Model for '{figure}' is currently under development (Coming Soon).",
            extra={
                "figure": figure,
                "status": fig_config.get("status"),
            },
        )

    if file.content_type and file.content_type.lower() not in ALLOWED_IMAGE_TYPES:
        return make_error_response(
            status_code=400,
            detail=f"Unsupported media type '{file.content_type}'. Allowed types: {sorted(list(ALLOWED_IMAGE_TYPES))}",
        )

    contents = bytearray()
    chunk_size = 64 * 1024
    try:
        while True:
            chunk = await file.read(chunk_size)
            if not chunk:
                break
            contents.extend(chunk)
            if len(contents) > MAX_UPLOAD_SIZE:
                return make_error_response(
                    status_code=413,
                    detail=f"File size exceeds maximum allowed limit of {MAX_UPLOAD_SIZE // (1024 * 1024)}MB.",
                )
    except Exception as e:
        return make_error_response(status_code=400, detail=f"Failed to read uploaded file: {str(e)}")
    finally:
        await file.close()

    if len(contents) == 0:
        return make_error_response(status_code=400, detail="Uploaded image file is empty.")

    contents = bytes(contents)

    target_verifier = state.get_verifier(figure)
    if not target_verifier:
        return make_error_response(status_code=503, detail=f"Model for '{figure}' is not loaded yet.")

    def _execute_verifier(verifier, image_bytes, exp_step, verifier_lock):
        decode_start = time.perf_counter()
        try:
            with Image.open(io.BytesIO(image_bytes)) as img:
                width, height = img.size
                if width * height > MAX_IMAGE_PIXELS:
                    raise InvalidImageError(
                        f"Image resolution {width}x{height} exceeds maximum allowed {MAX_IMAGE_PIXELS} pixels."
                    )
                decoded_image = img.convert("RGB")
        except InvalidImageError:
            raise
        except (UnidentifiedImageError, Image.DecompressionBombError, ValueError, OSError, SyntaxError) as exc:
            raise InvalidImageError(f"Invalid image format: {exc}") from exc
        decode_ms = (time.perf_counter() - decode_start) * 1000.0

        wait_start = time.perf_counter()
        acquired = verifier_lock.acquire(timeout=INFERENCE_LOCK_TIMEOUT_SECONDS)
        lock_wait_ms = (time.perf_counter() - wait_start) * 1000.0
        if not acquired:
            raise InferenceBusyError("Inference server is busy; please retry shortly.")

        infer_start = time.perf_counter()
        try:
            if isinstance(verifier, StepVerifier):
                result = verifier.verify_pil(decoded_image, expected_step=exp_step)
            elif exp_step is not None:
                try:
                    result = verifier.verify_bytes(image_bytes, expected_step=exp_step)
                except TypeError:
                    result = verifier.verify_bytes(image_bytes)
            else:
                result = verifier.verify_bytes(image_bytes)
        finally:
            verifier_lock.release()
        infer_ms = (time.perf_counter() - infer_start) * 1000.0
        return result, decode_ms, lock_wait_ms, infer_ms

    try:
        result, decode_ms, lock_wait_ms, infer_ms = await run_in_threadpool(
            _execute_verifier,
            target_verifier,
            contents,
            expected_step,
            state.get_verifier_lock(figure),
        )
        payload = result.to_dict()
        logger.info(
            "predict_complete request_id=%s figure=%s expected_step=%s recognized=%s step=%s decode_ms=%.2f lock_wait_ms=%.2f inference_ms=%.2f",
            request_id,
            figure,
            expected_step,
            payload.get("recognized"),
            payload.get("step"),
            decode_ms,
            lock_wait_ms,
            infer_ms,
        )
        return payload
    except InvalidImageError as e:
        logger.warning("predict_invalid_image request_id=%s figure=%s error=%s", request_id, figure, e)
        return make_error_response(status_code=400, detail=str(e))
    except InferenceBusyError as e:
        logger.warning(
            "predict_busy request_id=%s figure=%s timeout_s=%.2f",
            request_id,
            figure,
            INFERENCE_LOCK_TIMEOUT_SECONDS,
        )
        return make_error_response(status_code=503, detail=str(e), headers={"Retry-After": "1"})
    except Exception:
        logger.exception("predict_failed request_id=%s figure=%s", request_id, figure)
        return make_error_response(
            status_code=500,
            detail="Internal inference error occurred while processing the frame.",
        )


if os.path.exists(VIDEOS_DIR):
    app.mount("/videos", StaticFiles(directory=VIDEOS_DIR), name="videos")

if os.path.exists(STATIC_DIR):
    app.mount("/", StaticFiles(directory=STATIC_DIR, html=True), name="static")
else:
    logger.warning("Static directory %s not found. Build frontend first!", STATIC_DIR)
