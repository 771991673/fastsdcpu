"""OpenAI-compatible image API for FLUX.2-klein-4B (OpenVINO).

Endpoints follow the OpenAI Images API:

- POST /v1/images/generations
- POST /v1/images/edits
- GET  /v1/models

Photo restoration and colorization use the same response shape. They are
available as ``task`` on the edits endpoint and as dedicated routes.
Inference steps are limited to 2, 3, or 4.
"""

import os
import threading
import uuid
from base64 import b64decode
from contextlib import asynccontextmanager
from io import BytesIO
from time import time
from typing import Optional

import uvicorn
from fastapi import Depends, FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps
from pydantic import BaseModel, ConfigDict, Field

from backend.base64_image import pil_image_to_base64_str
from constants import APP_VERSION, DEVICE
from context import Context
from edit_prompts import default_edit_prompts
from models.interface_types import InterfaceType
from models.settings import Settings
from backend.models.lcmdiffusion_setting import DiffusionTask, LCMDiffusionSetting
from paths import FastStableDiffusionPaths

MODEL_ID = "flux.2-klein-4b"
HUB_MODEL_ID = os.environ.get("FLUX_MODEL_ID", "rupeshs/flux2-klein-4b-int4-ov")
MODEL_ALIASES = {
    MODEL_ID,
    "flux2-klein-4b",
    "flux.2-klein-4b-int4",
    HUB_MODEL_ID,
    "dall-e-2",
    "dall-e-3",
    "gpt-image-1",
}
MIN_STEPS = 2
MAX_STEPS = 4
MAX_IMAGES = 4
MIN_SIDE = 256
MAX_SIDE = 1024

RESTORE_PROMPT = default_edit_prompts["restore_old_photo"]["prompt"]
COLORIZE_PROMPT = default_edit_prompts["restore_old_photo_colorize"]["prompt"]
ENHANCE_PROMPT = default_edit_prompts["enhance_photo"]["prompt"]

TASK_PROMPTS = {
    "edit": None,
    "restore": RESTORE_PROMPT,
    "colorize": COLORIZE_PROMPT,
    "restore_and_colorize": COLORIZE_PROMPT,
    "enhance": ENHANCE_PROMPT,
}

_generation_lock = threading.Lock()
_model_loaded = False
_load_error = ""
_context = Context(InterfaceType.API_SERVER)

_files_dir = os.path.join(FastStableDiffusionPaths.get_results_path(), "openai")
os.makedirs(_files_dir, exist_ok=True)


def _clear_empty_tokens() -> None:
    for name in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "API_KEY"):
        if not os.environ.get(name, "").strip():
            os.environ.pop(name, None)


def _warmup() -> None:
    global _model_loaded, _load_error
    try:
        _generate_images(
            prompt="warmup",
            width=512,
            height=512,
            steps=MIN_STEPS,
            guidance_scale=1.0,
            seed=0,
            count=1,
            init_image=None,
            task=DiffusionTask.text_to_image.value,
        )
        _model_loaded = True
        _load_error = ""
        print("FLUX.2-klein pipeline is ready")
    except Exception as exc:
        _load_error = str(exc)
        print(f"FLUX.2-klein warmup failed: {exc}")


@asynccontextmanager
async def _lifespan(_app: FastAPI):
    _clear_empty_tokens()
    if os.environ.get("FLUX_WARMUP", "1") != "0":
        threading.Thread(target=_warmup, name="flux-warmup", daemon=True).start()
    yield


app = FastAPI(
    title="FastSD CPU FLUX.2-klein",
    description=(
        "OpenAI-compatible image generation, editing, photo restoration, "
        "and colorization with FLUX.2-klein-4B OpenVINO (2 to 4 steps)."
    ),
    version=APP_VERSION,
    lifespan=_lifespan,
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
app.mount("/v1/images/files", StaticFiles(directory=_files_dir), name="openai-files")


def _error(
    status: int,
    message: str,
    err_type: str = "invalid_request_error",
    param: Optional[str] = None,
    code: Optional[str] = None,
) -> JSONResponse:
    return JSONResponse(
        status_code=status,
        content={
            "error": {
                "message": message,
                "type": err_type,
                "param": param,
                "code": code,
            }
        },
    )


def require_api_key(request: Request):
    expected = os.environ.get("API_KEY", "").strip()
    if not expected:
        return
    header = request.headers.get("authorization", "")
    token = header[7:].strip() if header.lower().startswith("bearer ") else ""
    if token != expected:
        raise _AuthError()


class _AuthError(Exception):
    pass


@app.exception_handler(_AuthError)
async def _auth_error_handler(_request: Request, _exc: _AuthError):
    return _error(
        401,
        "Incorrect API key provided.",
        err_type="authentication_error",
        code="invalid_api_key",
    )


@app.exception_handler(RequestValidationError)
async def _validation_error_handler(_request: Request, exc: RequestValidationError):
    detail = exc.errors()[0] if exc.errors() else {}
    loc = detail.get("loc") or []
    param = str(loc[-1]) if loc else None
    return _error(400, detail.get("msg", "Invalid request"), param=param)


def _check_model(model: Optional[str]) -> Optional[JSONResponse]:
    if not model or model in MODEL_ALIASES:
        return None
    return _error(
        404,
        f"The model '{model}' does not exist.",
        code="model_not_found",
        param="model",
    )


def _resolve_steps(steps: Optional[int], quality: Optional[str]) -> int:
    if steps is not None:
        if steps < MIN_STEPS or steps > MAX_STEPS:
            raise ValueError(
                f"steps must be between {MIN_STEPS} and {MAX_STEPS}"
            )
        return steps
    quality_name = (quality or "").strip().lower()
    if quality_name in ("standard", "low"):
        return 2
    if quality_name == "medium":
        return 3
    if quality_name in ("hd", "high", "auto"):
        return 4
    default = int(os.environ.get("FLUX_STEPS", "4"))
    if default < MIN_STEPS or default > MAX_STEPS:
        return 4
    return default


def _parse_size(size: str) -> tuple[int, int]:
    if not size or size.strip().lower() == "auto":
        return 1024, 1024
    try:
        width_text, height_text = size.lower().replace(" ", "").split("x")
        width = int(width_text)
        height = int(height_text)
    except (AttributeError, ValueError):
        raise ValueError("size must look like 1024x1024") from None

    def fit(value: int) -> int:
        value = max(MIN_SIDE, min(MAX_SIDE, value))
        value = int(round(value / 8.0) * 8)
        return max(MIN_SIDE, min(MAX_SIDE, value))

    return fit(width), fit(height)


def _image_from_bytes(data: bytes) -> Image.Image:
    image = Image.open(BytesIO(data))
    image = ImageOps.exif_transpose(image)
    return image.convert("RGB")


def _image_from_base64(value: str) -> Image.Image:
    if value.startswith("data:"):
        value = value.split(",", 1)[1]
    return _image_from_bytes(b64decode(value))


def _prompt_for_task(task: str, prompt: str) -> str:
    task_name = (task or "edit").strip().lower()
    if task_name not in TASK_PROMPTS:
        raise ValueError(
            "task must be one of: " + ", ".join(TASK_PROMPTS)
        )
    preset = TASK_PROMPTS[task_name]
    user_prompt = (prompt or "").strip()
    if preset is None:
        if not user_prompt:
            raise ValueError("prompt is required")
        return user_prompt
    if user_prompt:
        return f"{preset}. {user_prompt}"
    return preset


def _generate_images(
    prompt: str,
    width: int,
    height: int,
    steps: int,
    guidance_scale: float,
    seed: Optional[int],
    count: int,
    init_image: Optional[Image.Image],
    task: str,
) -> list[Image.Image]:
    images: list[Image.Image] = []
    with _generation_lock:
        for index in range(count):
            setting = LCMDiffusionSetting()
            setting.use_openvino = True
            setting.use_lcm_lora = False
            setting.use_gguf_model = False
            setting.use_tiny_auto_encoder = False
            setting.use_safety_checker = False
            setting.negative_prompt = ""
            setting.openvino_lcm_model_id = HUB_MODEL_ID
            setting.prompt = prompt
            setting.inference_steps = steps
            setting.guidance_scale = guidance_scale
            setting.image_width = width
            setting.image_height = height
            setting.number_of_images = 1
            setting.diffusion_task = task
            setting.init_image = init_image
            setting.lora.enabled = False
            if seed is None:
                setting.use_seed = False
            else:
                setting.use_seed = True
                setting.seed = seed + index

            settings = Settings(lcm_diffusion_setting=setting)
            settings.generated_images.save_image = False
            result = _context.generate_text_to_image(
                settings,
                reshape=False,
                device=DEVICE,
                save_config=False,
            )
            if _context.error or not result:
                raise RuntimeError(_context.error or "Image generation failed")
            images.append(result[0])
    return images


def _store_image(image: Image.Image) -> str:
    name = f"{uuid.uuid4().hex}.png"
    image.save(os.path.join(_files_dir, name), format="PNG")
    return name


def _response(request: Request, images: list[Image.Image], prompt: str, response_format: str):
    created = int(time())
    data = []
    for image in images:
        item = {"revised_prompt": prompt}
        if response_format == "url":
            name = _store_image(image)
            item["url"] = str(request.base_url) + f"v1/images/files/{name}"
        else:
            item["b64_json"] = pil_image_to_base64_str(image, format="PNG")
        data.append(item)
    return {"created": created, "data": data}


class ImageGenerationRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")

    prompt: str
    model: str = MODEL_ID
    n: int = Field(default=1, ge=1, le=MAX_IMAGES)
    size: str = "1024x1024"
    response_format: str = "b64_json"
    quality: Optional[str] = None
    style: Optional[str] = None
    user: Optional[str] = None
    steps: Optional[int] = None
    guidance_scale: float = 1.0
    seed: Optional[int] = None


def _run_generation(
    request: Request,
    prompt: str,
    model: str,
    count: int,
    size: str,
    response_format: str,
    quality: Optional[str],
    steps: Optional[int],
    guidance_scale: float,
    seed: Optional[int],
    init_image: Optional[Image.Image],
    task_name: str,
):
    model_error = _check_model(model)
    if model_error:
        return model_error
    if response_format not in ("url", "b64_json"):
        return _error(
            400,
            "response_format must be 'url' or 'b64_json'",
            param="response_format",
        )
    if count < 1 or count > MAX_IMAGES:
        return _error(400, f"n must be between 1 and {MAX_IMAGES}", param="n")
    if guidance_scale < 0 or guidance_scale > 20:
        return _error(
            400,
            "guidance_scale must be between 0 and 20",
            param="guidance_scale",
        )
    try:
        resolved_steps = _resolve_steps(steps, quality)
        width, height = _parse_size(size)
        final_prompt = _prompt_for_task(task_name, prompt)
    except ValueError as exc:
        return _error(400, str(exc))

    diffusion_task = (
        DiffusionTask.text_to_image.value
        if init_image is None
        else DiffusionTask.edit_image.value
    )
    try:
        images = _generate_images(
            prompt=final_prompt,
            width=width,
            height=height,
            steps=resolved_steps,
            guidance_scale=guidance_scale,
            seed=seed,
            count=count,
            init_image=init_image,
            task=diffusion_task,
        )
    except Exception as exc:
        return _error(500, str(exc), err_type="server_error", code="generation_failed")

    global _model_loaded, _load_error
    _model_loaded = True
    _load_error = ""
    return _response(request, images, final_prompt, response_format)


def _optional_int(value) -> Optional[int]:
    if value is None or value == "":
        return None
    return int(value)


def _optional_float(value, default: float) -> float:
    if value is None or value == "":
        return default
    return float(value)


async def _read_edit_request(request: Request) -> dict:
    content_type = request.headers.get("content-type", "")
    if "application/json" in content_type:
        body = await request.json()
        image_value = body.get("image")
        if isinstance(image_value, list):
            image_value = image_value[0] if image_value else None
        if not isinstance(image_value, str) or not image_value:
            raise ValueError("image is required")
        if body.get("mask"):
            raise ValueError(
                "mask is not supported; FLUX.2-klein edits from the prompt"
            )
        return {
            "image": _image_from_base64(image_value),
            "prompt": body.get("prompt") or "",
            "model": body.get("model") or MODEL_ID,
            "n": int(body.get("n") or 1),
            "size": body.get("size") or "1024x1024",
            "response_format": body.get("response_format") or "b64_json",
            "quality": body.get("quality"),
            "steps": _optional_int(body.get("steps")),
            "guidance_scale": float(body.get("guidance_scale") or 1.0),
            "seed": _optional_int(body.get("seed")),
            "task": body.get("task") or "edit",
        }

    form = await request.form()
    upload = form.get("image")
    if upload is None:
        uploads = form.getlist("image[]")
        upload = uploads[0] if uploads else None
    if upload is None:
        raise ValueError("image is required")
    if hasattr(upload, "read"):
        image = _image_from_bytes(await upload.read())
    elif isinstance(upload, str):
        image = _image_from_base64(upload)
    else:
        raise ValueError("image is required")
    if form.get("mask"):
        raise ValueError("mask is not supported; FLUX.2-klein edits from the prompt")
    return {
        "image": image,
        "prompt": str(form.get("prompt") or ""),
        "model": str(form.get("model") or MODEL_ID),
        "n": int(form.get("n") or 1),
        "size": str(form.get("size") or "1024x1024"),
        "response_format": str(form.get("response_format") or "b64_json"),
        "quality": form.get("quality"),
        "steps": _optional_int(form.get("steps")),
        "guidance_scale": _optional_float(form.get("guidance_scale"), 1.0),
        "seed": _optional_int(form.get("seed")),
        "task": str(form.get("task") or "edit"),
    }


@app.get("/health")
async def health():
    return {
        "status": "ok",
        "model": MODEL_ID,
        "openvino_model": HUB_MODEL_ID,
        "device": DEVICE,
        "model_loaded": _model_loaded,
        "error": _load_error,
        "steps": [MIN_STEPS, MAX_STEPS],
        "tasks": list(TASK_PROMPTS),
    }


@app.get("/")
async def root():
    return {
        "message": "FastSD CPU FLUX.2-klein OpenAI-compatible image API",
        "docs": "/docs",
        "models": "/v1/models",
        "generations": "/v1/images/generations",
        "edits": "/v1/images/edits",
        "restorations": "/v1/images/restorations",
        "colorizations": "/v1/images/colorizations",
    }


@app.get("/v1/models", dependencies=[Depends(require_api_key)])
async def list_models():
    created = 1719000000
    data = [
        {
            "id": model_id,
            "object": "model",
            "created": created,
            "owned_by": "fastsdcpu",
        }
        for model_id in (
            MODEL_ID,
            HUB_MODEL_ID,
            "dall-e-2",
            "dall-e-3",
            "gpt-image-1",
        )
    ]
    return {"object": "list", "data": data}


@app.get("/v1/models/{model_id:path}", dependencies=[Depends(require_api_key)])
async def retrieve_model(model_id: str):
    if model_id not in MODEL_ALIASES:
        return _error(
            404,
            f"The model '{model_id}' does not exist.",
            code="model_not_found",
        )
    return {
        "id": model_id,
        "object": "model",
        "created": 1719000000,
        "owned_by": "fastsdcpu",
    }


@app.post("/v1/images/generations", dependencies=[Depends(require_api_key)])
async def generations(body: ImageGenerationRequest, request: Request):
    return _run_generation(
        request=request,
        prompt=body.prompt,
        model=body.model,
        count=body.n,
        size=body.size,
        response_format=body.response_format,
        quality=body.quality,
        steps=body.steps,
        guidance_scale=body.guidance_scale,
        seed=body.seed,
        init_image=None,
        task_name="edit",
    )


async def _edits(request: Request, task_override: Optional[str] = None):
    try:
        payload = await _read_edit_request(request)
    except ValueError as exc:
        return _error(400, str(exc))
    except Exception as exc:
        return _error(400, f"Could not read the edit request: {exc}")
    if task_override:
        payload["task"] = task_override
    return _run_generation(
        request=request,
        prompt=payload["prompt"],
        model=payload["model"],
        count=payload["n"],
        size=payload["size"],
        response_format=payload["response_format"],
        quality=payload["quality"],
        steps=payload["steps"],
        guidance_scale=payload["guidance_scale"],
        seed=payload["seed"],
        init_image=payload["image"],
        task_name=payload["task"],
    )


@app.post("/v1/images/edits", dependencies=[Depends(require_api_key)])
async def edits(request: Request):
    """Edit an image. Set task to restore, colorize, restore_and_colorize, or enhance."""
    return await _edits(request)


@app.post("/v1/images/restorations", dependencies=[Depends(require_api_key)])
async def restorations(request: Request):
    """Restore an old photo. Optional prompt is appended to the restoration preset."""
    return await _edits(request, task_override="restore")


@app.post("/v1/images/colorizations", dependencies=[Depends(require_api_key)])
async def colorizations(request: Request):
    """Restore and colorize a photo. Uses 2 to 4 inference steps."""
    return await _edits(request, task_override="colorize")


def start_openai_server(port: int = 8000):
    print(
        "Starting OpenAI-compatible FLUX.2-klein API "
        f"on http://0.0.0.0:{port} (model {HUB_MODEL_ID}, device {DEVICE})"
    )
    uvicorn.run(app, host="0.0.0.0", port=port)
