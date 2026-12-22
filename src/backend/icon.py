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
        "single game icon of a {subject}, centered, isolated on pure solid white background, "
        "cartoon style, game asset style, bold clean silhouette, vibrant "
        "colors, soft studio lighting, no text, no shadow, no border, no frame, no vignette, no background elements"
    ),
    "app": (
        "single app icon of a {subject}, centered, isolated on pure solid white background, "
        "flat vector style, rounded shapes, minimal, bold silhouette, "
        "vibrant gradient colors, no text, no shadow, no border, no frame, no vignette, no background elements"
    ),
    "3d": (
        "single 3d game asset icon of a {subject}, centered, plain white "
        "background, cute 3d render, clay style, soft shadows, "
        "vibrant colors, no text, no shadow, no border, no frame, no vignette, no background elements"
    ),
    "pixel": (
        "single pixel art game icon of a {subject}, centered, plain white "
        "background, 16-bit RPG item sprite, bold outline, no text, no shadow, no border, no frame, no vignette, no background elements"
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


def _background_like(r: int, g: int, b: int) -> bool:
    """True for near-white, shadow, or washed-out artifact pixels.

    Few-step models leave dirty backgrounds: grey shadows, corner
    smudges, vignette-like stains. Those are low-saturation, while
    icon subjects are usually vivid, so saturation separates them.
    Very dark pixels are kept (outlines), however grey they are.
    """
    hi = max(r, g, b)
    lo = min(r, g, b)
    if lo >= 205:
        return True
    if hi < 60:
        return False
    saturation = (hi - lo) / hi
    return saturation <= 0.20


def clean_background(image: Image.Image) -> Image.Image:
    """Clear the border-connected background into transparency.

    Flood-fills from the borders through background-like pixels
    (near-white / low-saturation), so white details inside the icon
    are preserved and dirty corner/shadow artifacts are removed,
    not just pure white. A silver/grey subject touching the border
    can lose edge pixels; icons are centered with margin by prompt.
    """
    from PIL import ImageFilter

    im = image.convert("RGBA")
    width, height = im.size
    px = im.load()
    seen = bytearray(width * height)
    background = bytearray(width * height)
    queue = deque()
    for x in range(width):
        queue.append((x, 0))
        queue.append((x, height - 1))
    for y in range(height):
        queue.append((0, y))
        queue.append((width - 1, y))

    while queue:
        x, y = queue.popleft()
        if not (0 <= x < width and 0 <= y < height):
            continue
        idx = y * width + x
        if seen[idx]:
            continue
        seen[idx] = 1
        r, g, b, _ = px[x, y]
        if not _background_like(r, g, b):
            continue
        background[idx] = 1
        queue.extend([(x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)])

    # Drop isolated opaque fragments (artifact outlines the flood
    # could not eat): keep only the largest connected subject.
    labels = bytearray(width * height)
    largest = []
    for start in range(width * height):
        if background[start] or labels[start]:
            continue
        component = []
        stack = [start]
        labels[start] = 1
        while stack:
            idx = stack.pop()
            component.append(idx)
            x, y = idx % width, idx // width
            for nx, ny in ((x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)):
                if 0 <= nx < width and 0 <= ny < height:
                    nidx = ny * width + nx
                    if not background[nidx] and not labels[nidx]:
                        labels[nidx] = 1
                        stack.append(nidx)
        if len(component) > len(largest):
            largest = component
    if largest:
        keep = bytearray(width * height)
        for idx in largest:
            keep[idx] = 1
        background = bytearray(
            1 if (bg or not keep[i]) else 0
            for i, bg in enumerate(background)
        )

    alpha = Image.new("L", (width, height), 255)
    alpha.putdata([0 if bg else 255 for bg in background])
    # Slight feather so the cut edge is not jagged.
    alpha = alpha.filter(ImageFilter.GaussianBlur(radius=0.7))
    im.putalpha(alpha)
    return im


def white_to_alpha(image: Image.Image, tolerance: int = 28) -> Image.Image:
    """Backward-compatible alias for clean_background."""
    return clean_background(image)


GRADIENT_PRESETS = {
    # style -> (top-left, bottom-right) diagonal gradient
    "game": ((30, 27, 75), (124, 58, 237)),      # indigo -> violet
    "app": ((30, 64, 175), (6, 182, 212)),       # blue -> cyan
    "3d": ((8, 47, 73), (13, 148, 136)),         # deep sea -> teal
    "pixel": ((49, 10, 101), (192, 38, 211)),    # purple -> magenta
}


def gradient_background(size: int, style: str = DEFAULT_STYLE) -> Image.Image:
    """Diagonal gradient with a soft center glow, app-icon style."""
    from PIL import ImageDraw, ImageFilter

    top, bottom = GRADIENT_PRESETS.get(style, GRADIENT_PRESETS[DEFAULT_STYLE])
    small = 64
    base = Image.new("RGB", (small, small))
    px = base.load()
    for y in range(small):
        for x in range(small):
            t = (x + y) / (2 * (small - 1))
            px[x, y] = tuple(int(top[i] + (bottom[i] - top[i]) * t) for i in range(3))
    im = base.resize((size, size), Image.BICUBIC).convert("RGBA")
    glow = Image.new("L", (size, size), 0)
    d = ImageDraw.Draw(glow)
    r = size * 0.55
    cx, cy = size / 2, size * 0.42
    d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=90)
    glow = glow.filter(ImageFilter.GaussianBlur(radius=size * 0.18))
    white = Image.new("RGBA", (size, size), (255, 255, 255, 255))
    im = Image.composite(white, im, glow)
    im.putalpha(255)
    return im


def finalize_icon(
    image: Image.Image,
    transparent: bool = False,
    output_size: int = OUTPUT_SIZE,
    background: str = "gradient",
    style: str = DEFAULT_STYLE,
) -> Image.Image:
    """Upscale a generated icon with a cleaned background.

    background: "gradient" (default, app-icon look), "white", or
    "transparent" (game assets). transparent=True is kept as a
    backward-compatible alias for background="transparent".
    """
    if transparent:
        background = "transparent"
    if background not in ("gradient", "white", "transparent"):
        raise ValueError("background must be gradient, white, or transparent")
    im = clean_background(image.convert("RGBA"))
    if output_size and im.size != (output_size, output_size):
        im = im.resize((output_size, output_size), Image.LANCZOS)
    if background == "transparent":
        return im
    if background == "white":
        bg = Image.new("RGBA", im.size, (255, 255, 255, 255))
    else:
        bg = gradient_background(im.size[0], style)
    bg.alpha_composite(im)
    return bg
