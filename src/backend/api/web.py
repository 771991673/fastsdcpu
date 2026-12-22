import platform
from typing import Optional

import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from backend.api.models.response import StableDiffusionResponse
from backend.base64_image import base64_image_to_pil, pil_image_to_base64_str
from backend.device import get_device_name
from backend.icon import (
    DEFAULT_ENGINE,
    DEFAULT_STYLE,
    build_icon_setting,
    finalize_icon,
    load_icon_presets,
)
from backend.models.device import DeviceInfo
from backend.models.lcmdiffusion_setting import DiffusionTask, LCMDiffusionSetting
from constants import APP_VERSION, DEVICE
from context import Context
from models.interface_types import InterfaceType
from state import get_settings

app_settings = get_settings()
app = FastAPI(
    title="FastSD CPU",
    description="Fast stable diffusion on CPU",
    version=APP_VERSION,
    license_info={
        "name": "MIT",
        "identifier": "MIT",
    },
    docs_url="/api/docs",
    redoc_url="/api/redoc",
    openapi_url="/api/openapi.json",
)
print(app_settings.settings.lcm_diffusion_setting)
origins = ["*"]
app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
context = Context(InterfaceType.API_SERVER)


@app.get("/api/")
async def root():
    return {"message": "Welcome to FastSD CPU API"}


@app.get(
    "/api/info",
    description="Get system information",
    summary="Get system information",
)
async def info():
    device_info = DeviceInfo(
        device_type=DEVICE,
        device_name=get_device_name(),
        os=platform.system(),
        platform=platform.platform(),
        processor=platform.processor(),
    )
    return device_info.model_dump()


@app.get(
    "/api/config",
    description="Get current configuration",
    summary="Get configurations",
)
async def config():
    return app_settings.settings


@app.get(
    "/api/models",
    description="Get available models",
    summary="Get available models",
)
async def models():
    return {
        "lcm_lora_models": app_settings.lcm_lora_models,
        "stable_diffusion": app_settings.stable_diffsuion_models,
        "openvino_models": app_settings.openvino_lcm_models,
        "lcm_models": app_settings.lcm_models,
    }


@app.post(
    "/api/generate",
    description="Generate image(Text to image,Image to Image)",
    summary="Generate image(Text to image,Image to Image)",
)
async def generate(diffusion_config: LCMDiffusionSetting) -> StableDiffusionResponse:
    app_settings.settings.lcm_diffusion_setting = diffusion_config
    if (
        diffusion_config.diffusion_task == DiffusionTask.image_to_image
        or diffusion_config.diffusion_task == DiffusionTask.edit_image
    ):
        app_settings.settings.lcm_diffusion_setting.init_image = base64_image_to_pil(
            diffusion_config.init_image
        )

    images = context.generate_text_to_image(app_settings.settings)

    if images:
        images_base64 = [pil_image_to_base64_str(img) for img in images]
    else:
        images_base64 = []
    return StableDiffusionResponse(
        latency=round(context.latency, 2),
        images=images_base64,
        error=context.error,
    )


class IconRequest(BaseModel):
    """CPU-fast icon generation (Icon/Asset Maker preset, Civitai 344835)."""

    subject: str = Field(
        ..., examples=["golden treasure chest with gems"]
    )
    style: str = DEFAULT_STYLE  # game | app | 3d | pixel
    engine: str = DEFAULT_ENGINE  # openvino-turbo | openvino-lightning | civitai-lcm-lora
    background: str = "gradient"  # gradient | white | transparent
    transparent: Optional[bool] = None  # legacy alias
    output_size: int = 1024
    steps: Optional[int] = None
    seed: Optional[int] = None


@app.get(
    "/api/icon/presets",
    description="Get icon styles and engines",
    summary="Get icon presets",
)
async def icon_presets():
    return load_icon_presets()


@app.post(
    "/api/icon",
    description=(
        "Generate a game/app icon on CPU (512px few-step generation, "
        "upscaled to output_size, gradient background by default). "
        "Returns PNG base64 images."
    ),
    summary="Generate icon (CPU fast)",
)
async def generate_icon(request: IconRequest) -> StableDiffusionResponse:
    try:
        setting = build_icon_setting(
            subject=request.subject,
            style=request.style,
            engine=request.engine,
            steps=request.steps,
            seed=request.seed,
        )
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
    if request.background not in ("gradient", "white", "transparent"):
        raise HTTPException(
            status_code=422,
            detail="background must be gradient, white, or transparent",
        )
    app_settings.settings.lcm_diffusion_setting = setting
    images = context.generate_text_to_image(app_settings.settings)
    if not images:
        return StableDiffusionResponse(
            latency=round(context.latency, 2),
            images=[],
            error=context.error or "Icon generation failed",
        )
    icons = [
        finalize_icon(
            img,
            transparent=bool(request.transparent),
            output_size=request.output_size,
            background=request.background,
            style=request.style,
        )
        for img in images
    ]
    return StableDiffusionResponse(
        latency=round(context.latency, 2),
        images=[pil_image_to_base64_str(img, format="PNG") for img in icons],
        error=context.error,
    )


def start_web_server(port: int = 8000):
    uvicorn.run(
        app,
        host="0.0.0.0",
        port=port,
    )
