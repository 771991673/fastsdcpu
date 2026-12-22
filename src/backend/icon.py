"""CPU-fast icon generation preset.

Integrates the Icon/Asset Maker flow (Civitai model 344835, by theally --
credit required) into FastSD CPU. The original ComfyUI flow is an SDXL
GPU recipe (Faetastic v24 + xl_more_art LoRA, 1024px, 30 steps, CFG 6);
on CPU that takes many minutes per icon. This preset keeps the prompt
recipe and plain-background icon look, but generates at 512px with a
few-step distilled model and upscales to 1024px:

- ``openvino-turbo`` (default): SDXL Turbo OpenVINO int8 + TAESDXL,
  2 steps, guidance 1. Seconds per icon on a modern desktop CPU.
- ``openvino-lightning``: SDXL-Lightning 2-step OpenVINO int8 + TAESDXL.
- ``civitai-lcm-lora``: original Faetastic checkpoint + xl_more_art LoRA
  through LCM-LoRA mode (PyTorch, slower, closest to the Civitai flow).
  See docs/icon-maker.md for download/setup (Civitai needs a token).

Post-processing (white background -> alpha, Lanczos upscale) is PIL-only.
"""

import json
import os
from collections import deque
from typing import Optional

from PIL import Image

from backend.models.lcmdiffusion_setting import LCMLora, LCMDiffusionSetting

ICON_STYLES = {
    "game": (
        "single game icon of a {subject}, centered, plain white background, "
        "cartoon style, game asset style, bold clean silhouette, vibrant "
        "colors, soft studio lighting, no text"
    ),
    "app": (
        "single app icon of a {subject}, centered, plain white background, "
        "flat vector style, rounded shapes, minimal, bold silhouette, "
        "vibrant gradient colors, no text"
    ),
    "3d": (
        "single 3d game asset icon of a {subject}, centered, plain white "
        "background, cute 3d render, clay style, soft shadows, "
        "vibrant colors, no text"
    ),
    "pixel": (
        "single pixel art game icon of a {subject}, centered, plain white "
        "background, 16-bit RPG item sprite, bold outline, no text"
    ),
}

ICON_NEGATIVE_PROMPT = (
    "blurry, deformed, multiple objects, text, watermark, busy "
    "background, photo, realistic"
)

ICON_ENGINES = {
    "openvino-turbo": {
        "openvino_model_id": "rupeshs/sdxl-turbo-openvino-int8",
        "steps": 2,
        "guidance_scale": 1.0,
    },
    "openvino-lightning": {
        "openvino_model_id": "rupeshs/SDXL-Lightning-2steps-openvino-int8",
        "steps": 2,
        "guidance_scale": 1.0,
    },
    "civitai-lcm-lora": {
        "base_model_id": "models/SDXLFaetastic_v24.safetensors",
        "lcm_lora_id": "latent-consistency/lcm-lora-sdxl",
        "lora_path": "lora_models/xl_more_art-full_v1.safetensors",
        "lora_weight": 0.5,
        "steps": 6,
        "guidance_scale": 1.5,
    },
}

DEFAULT_ENGINE = "openvino-turbo"
DEFAULT_STYLE = "game"
GENERATION_SIZE = 512
OUTPUT_SIZE = 1024


def load_icon_presets() -> dict:
    """Read configs/icon-presets.json if present; fall back to defaults."""
    presets = {
        "styles": dict(ICON_STYLES),
        "negative_prompt": ICON_NEGATIVE_PROMPT,
        "engines": {k: dict(v) for k, v in ICON_ENGINES.items()},
    }
    try:
        from paths import get_configs_path

        path = os.path.join(get_configs_path(), "icon-presets.json")
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data.get("styles"), dict) and data["styles"]:
            presets["styles"] = data["styles"]
        if data.get("negative_prompt"):
            presets["negative_prompt"] = data["negative_prompt"]
        if isinstance(data.get("engines"), dict):
            for name, cfg in data["engines"].items():
                if isinstance(cfg, dict):
                    presets["engines"].setdefault(name, {}).update(cfg)
    except Exception:
        pass
    return presets


def build_icon_prompt(subject: str, style: str = DEFAULT_STYLE) -> str:
    subject = (subject or "").strip()
    if not subject:
        raise ValueError("subject is required")
    styles = load_icon_presets()["styles"]
    if style not in styles:
        raise ValueError(
            f"style must be one of: {', '.join(sorted(styles))}"
        )
    return styles[style].format(subject=subject)


def build_icon_setting(
    subject: str,
    style: str = DEFAULT_STYLE,
    engine: str = DEFAULT_ENGINE,
    steps: Optional[int] = None,
    seed: Optional[int] = None,
    size: int = GENERATION_SIZE,
    base_model_id: Optional[str] = None,
    lora_path: Optional[str] = None,
) -> LCMDiffusionSetting:
    """Build a ready-to-run LCMDiffusionSetting for one icon."""
    presets = load_icon_presets()
    engines = presets["engines"]
    if engine not in engines:
        raise ValueError(
            f"engine must be one of: {', '.join(sorted(engines))}"
        )
    cfg = engines[engine]
    setting = LCMDiffusionSetting()
    setting.prompt = build_icon_prompt(subject, style)
    # Guidance 1 ignores the negative prompt in the sampler; keep it for
    # engines/settings where guidance > 1.
    setting.negative_prompt = presets["negative_prompt"]
    setting.image_width = size
    setting.image_height = size
    setting.inference_steps = steps or cfg.get("steps", 2)
    setting.guidance_scale = cfg.get("guidance_scale", 1.0)
    setting.number_of_images = 1
    setting.use_tiny_auto_encoder = True
    setting.use_safety_checker = False
    setting.use_gguf_model = False
    setting.diffusion_task = "text_to_image"
    setting.init_image = None
    if seed is None:
        setting.use_seed = False
    else:
        setting.use_seed = True
        setting.seed = seed

    if engine == "civitai-lcm-lora":
        setting.use_openvino = False
        setting.use_lcm_lora = True
        setting.lcm_lora = LCMLora(
            base_model_id=base_model_id or cfg["base_model_id"],
            lcm_lora_id=cfg.get("lcm_lora_id", "latent-consistency/lcm-lora-sdxl"),
        )
        path = lora_path or cfg.get("lora_path")
        if path and os.path.exists(path):
            setting.lora.path = path
            setting.lora.weight = cfg.get("lora_weight", 0.5)
            setting.lora.fuse = False
            setting.lora.enabled = True
        else:
            # Style LoRA is optional; generation still works without it.
            setting.lora.enabled = False
    else:
        setting.use_openvino = True
        setting.use_lcm_lora = False
        setting.openvino_lcm_model_id = cfg["openvino_model_id"]
        setting.lora.enabled = False
    return setting


def white_to_alpha(image: Image.Image, tolerance: int = 28) -> Image.Image:
    """Flood-fill near-white from the borders into transparency.

    White details inside the icon (eyes, highlights) are preserved
    because only border-connected near-white pixels are cleared.
    """
    im = image.convert("RGBA")
    width, height = im.size
    px = im.load()
    seen = bytearray(width * height)
    queue = deque()
    for x in range(width):
        queue.append((x, 0))
        queue.append((x, height - 1))
    for y in range(height):
        queue.append((0, y))
        queue.append((width - 1, y))

    def near_white(x: int, y: int) -> bool:
        r, g, b, _ = px[x, y]
        return (
            r > 255 - tolerance
            and g > 255 - tolerance
            and b > 255 - tolerance
        )

    while queue:
        x, y = queue.popleft()
        if not (0 <= x < width and 0 <= y < height):
            continue
        idx = y * width + x
        if seen[idx]:
            continue
        seen[idx] = 1
        if not near_white(x, y):
            continue
        r, g, b, _ = px[x, y]
        alpha = (
            max(0, int((255 - min(r, g, b)) / tolerance * 255))
            if tolerance
            else 0
        )
        px[x, y] = (r, g, b, alpha)
        queue.extend([(x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)])
    return im


def finalize_icon(
    image: Image.Image,
    transparent: bool = True,
    output_size: int = OUTPUT_SIZE,
) -> Image.Image:
    """Upscale a generated icon and optionally make the background alpha."""
    im = image.convert("RGBA")
    if output_size and im.size != (output_size, output_size):
        im = im.resize((output_size, output_size), Image.LANCZOS)
    if transparent:
        im = white_to_alpha(im)
    return im
