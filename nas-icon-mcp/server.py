"""NAS icon MCP experiment: FLUX.3 Image Klein (OpenVINO int4) on QNAP iGPU.

Slim service, no torch: reuses src/backend/openvino/ov_flux3_image_klein_pipeline.py
(pure OpenVINO + numpy + PIL + transformers tokenizer).

Endpoints (LAN only, port 8010):
  GET  /health     device actually visible to OpenVINO, RAM, model state, timings
  POST /api/icon   AppMaster FastSD-compatible {subject,style,background,output_size,steps,seed}
                   -> {latency, images:[base64 PNG], error}
  POST /mcp        MCP streamable-HTTP (JSON-RPC): initialize, tools/list, tools/call
                   tools: generate_icon, get_system_info

Env: DEVICE=GPU|CPU (default GPU, falls back to CPU only if GPU absent and
ALLOW_CPU_FALLBACK=1; health always reports the truth), MODEL_ID, STEPS=2,
SIZE=512, HF_HOME=/data/hf, RESULTS_DIR=/data/results, PUBLIC_BASE_URL.
Experimental lane only; AppMaster default stays Cloudflare flux-1-schnell.
FLUX.3 Image Klein weights: FLUX Kommunity License (commercial output
generation for qualifying users under US$5M gross annualized revenue).
"""
import base64, io, json, os, platform, resource, sys, threading, time, traceback
from pathlib import Path

sys.path.insert(0, os.environ.get("FASTSD_SRC", "/app/src"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from PIL import Image, ImageDraw, ImageFilter
from pydantic import BaseModel

DEVICE = os.environ.get("DEVICE", "GPU").upper()
MODEL_ID = os.environ.get("MODEL_ID", "rupeshs/flux3-image-klein-int4-ov")
DEFAULT_STEPS = int(os.environ.get("STEPS", "2"))
DEFAULT_SIZE = int(os.environ.get("SIZE", "512"))
RESULTS = Path(os.environ.get("RESULTS_DIR", "/data/results"))
ALLOW_CPU_FALLBACK = os.environ.get("ALLOW_CPU_FALLBACK", "1") == "1"

STYLES = {
    "game": "polished cartoon game icon, bold clean silhouette, vibrant colors, soft studio lighting, glossy 3D-rendered game asset look",
    "app": "modern flat app icon, rounded shapes, minimal, bold silhouette, vibrant gradient colors",
    "3d": "cute clay-style 3D render icon, soft shadows, vibrant colors",
    "pixel": "16-bit pixel art RPG item sprite icon, bold outline",
}
GRADIENTS = {"game": ((30, 27, 75), (124, 58, 237)), "app": ((30, 64, 175), (6, 182, 212)),
             "3d": ((8, 47, 73), (13, 148, 136)), "pixel": ((49, 10, 101), (192, 38, 211))}

_state = {"pipe": None, "device_used": None, "load_seconds": None, "error": None,
          "last": None, "generations": 0}
_lock = threading.Lock()  # concurrency = 1, protect NAS RAM


def mem_info():
    info = {}
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            k, v = line.split(":", 1)
            if k in ("MemTotal", "MemAvailable", "SwapTotal", "SwapFree"):
                info[k] = round(int(v.split()[0]) / 1048576, 2)  # GiB
    except Exception:
        pass
    info["process_peak_rss_gib"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1048576, 2)
    return info


def ov_devices():
    try:
        import openvino as ov
        core = ov.Core()
        return {d: core.get_property(d, "FULL_DEVICE_NAME") for d in core.available_devices}
    except Exception as e:
        return {"error": f"{type(e).__name__}: {e}"}


def load_pipe():
    if _state["pipe"] is not None:
        return _state["pipe"]
    from backend.openvino.ov_flux3_image_klein_pipeline import OVFlux3KleinPipeline
    devices = ov_devices()
    device = DEVICE
    if device not in devices:
        if ALLOW_CPU_FALLBACK and "CPU" in devices:
            device = "CPU"
        else:
            raise RuntimeError(f"OpenVINO device {DEVICE} not available; saw {devices}")
    t0 = time.time()
    try:
        pipe = OVFlux3KleinPipeline.from_pretrained(MODEL_ID, device=device)
    except Exception as e:
        # UHD 600 may be listed but fail compile on current NEO/OpenVINO.
        if device != "CPU" and ALLOW_CPU_FALLBACK and "CPU" in devices:
            _state["error"] = f"{device} load failed, CPU fallback: {type(e).__name__}: {e}"
            device = "CPU"
            pipe = OVFlux3KleinPipeline.from_pretrained(MODEL_ID, device=device)
        else:
            raise
    _state.update(pipe=pipe, device_used=device, load_seconds=round(time.time() - t0, 1))
    return pipe


def build_prompt(subject, style):
    return (f"A single app icon of {subject}, centered with generous margin, isolated on a pure solid "
            f"white background, {STYLES[style]}, one hero subject only, no text, no letters, no watermark, "
            f"no border, no frame, no background elements, crisp edges, professional mobile game icon quality.")


def finalize(image, style, background, output_size):
    """White-bg cleanup (border flood fill) -> gradient/white/transparent, opaque 1024 default.
    Simplified from backend/icon.py finalize_icon (kept torch-free)."""
    im = image.convert("RGBA")
    w, h = im.size
    px = im.load()
    def bg_like(r, g, b):
        hi, lo = max(r, g, b), min(r, g, b)
        return lo >= 205 or (hi >= 60 and (hi - lo) / hi <= 0.20)
    seen, bg, stack = bytearray(w * h), bytearray(w * h), []
    for x in range(w):
        stack += [(x, 0), (x, h - 1)]
    for y in range(h):
        stack += [(0, y), (w - 1, y)]
    while stack:
        x, y = stack.pop()
        if not (0 <= x < w and 0 <= y < h) or seen[y * w + x]:
            continue
        seen[y * w + x] = 1
        r, g, b, _ = px[x, y]
        if bg_like(r, g, b):
            bg[y * w + x] = 1
            stack += [(x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)]
    alpha = Image.new("L", (w, h), 255)
    alpha.putdata([0 if v else 255 for v in bg])
    im.putalpha(alpha.filter(ImageFilter.GaussianBlur(0.7)))
    if output_size and im.size != (output_size, output_size):
        im = im.resize((output_size, output_size), Image.LANCZOS)
    if background == "transparent":
        return im
    if background == "white":
        out = Image.new("RGBA", im.size, (255, 255, 255, 255))
    else:
        top, bot = GRADIENTS.get(style, GRADIENTS["game"])
        small = Image.new("RGB", (64, 64))
        sp = small.load()
        for y in range(64):
            for x in range(64):
                t = (x + y) / 126
                sp[x, y] = tuple(int(top[i] + (bot[i] - top[i]) * t) for i in range(3))
        out = small.resize(im.size, Image.BICUBIC).convert("RGBA")
        glow = Image.new("L", im.size, 0)
        d = ImageDraw.Draw(glow)
        r = im.size[0] * 0.55
        d.ellipse([im.size[0]/2 - r, im.size[1]*0.42 - r, im.size[0]/2 + r, im.size[1]*0.42 + r], fill=90)
        out = Image.composite(Image.new("RGBA", im.size, (255, 255, 255, 255)), out,
                              glow.filter(ImageFilter.GaussianBlur(im.size[0] * 0.18)))
        out.putalpha(255)
    out.alpha_composite(im)
    return out


def generate_icon(subject, style="game", background="gradient", output_size=1024,
                  steps=None, seed=None, size=None):
    if style not in STYLES:
        raise ValueError(f"style must be one of {sorted(STYLES)}")
    if background not in ("gradient", "white", "transparent"):
        raise ValueError("background must be gradient, white, or transparent")
    if not (subject or "").strip():
        raise ValueError("subject is required")
    steps = steps or DEFAULT_STEPS
    size = size or DEFAULT_SIZE
    with _lock:
        t0 = time.time()
        pipe = load_pipe()
        load_s = _state["load_seconds"] if _state["generations"] == 0 else 0
        t1 = time.time()
        result = pipe(build_prompt(subject.strip(), style), width=size, height=size,
                      num_inference_steps=steps, seed=seed)
        gen_s = time.time() - t1
        icon = finalize(result.images[0], style, background, output_size)
        buf = io.BytesIO()
        icon.save(buf, "PNG")
        png = buf.getvalue()
        RESULTS.mkdir(parents=True, exist_ok=True)
        name = f"icon-{int(time.time())}-{seed if seed is not None else 'rand'}.png"
        (RESULTS / name).write_bytes(png)
        _state["generations"] += 1
        _state["last"] = {"subject": subject, "style": style, "steps": steps, "size": size,
                          "device": _state["device_used"], "load_seconds": load_s,
                          "generate_seconds": round(gen_s, 1),
                          "total_seconds": round(time.time() - t0, 1),
                          "step_seconds": [round(s, 1) for s in pipe.timings.get("steps", [])],
                          "file": name, "mem": mem_info()}
        return png, _state["last"]


app = FastAPI(title="NAS FLUX.3 Klein Icon MCP (experimental)")


@app.get("/health")
def health():
    return {"ok": True, "experimental": True, "model": MODEL_ID, "device_requested": DEVICE,
            "device_used": _state["device_used"], "openvino_devices": ov_devices(),
            "model_loaded": _state["pipe"] is not None, "load_seconds": _state["load_seconds"],
            "generations": _state["generations"], "last": _state["last"], "error": _state["error"],
            "mem_gib": mem_info(), "platform": platform.platform(),
            "license": "FLUX Kommunity License: commercial output generation only for qualifying users under US$5M gross annualized revenue"}


class IconRequest(BaseModel):
    subject: str
    style: str = "game"
    background: str = "gradient"
    transparent: bool | None = None
    output_size: int = 1024
    size: int = DEFAULT_SIZE
    steps: int | None = None
    seed: int | None = None
    engine: str | None = None  # accepted for AppMaster compat, ignored (FLUX.3 only)


@app.post("/api/icon")
def api_icon(req: IconRequest):
    bg = "transparent" if req.transparent else req.background
    try:
        png, meta = generate_icon(req.subject, req.style, bg, req.output_size, req.steps, req.seed, req.size)
    except Exception as e:
        traceback.print_exc()
        _state["error"] = f"{type(e).__name__}: {e}"
        return JSONResponse(status_code=500, content={"latency": 0, "images": [], "error": _state["error"]})
    return {"latency": meta["total_seconds"], "images": [base64.b64encode(png).decode()],
            "error": None, "meta": meta}


TOOLS = [
    {"name": "generate_icon",
     "description": "Generate a 1024x1024 opaque app/game icon PNG with FLUX.3 Image Klein (OpenVINO int4) on the NAS. Single hero subject, no text, gradient background by default. Experimental; may take minutes on NAS iGPU/CPU.",
     "inputSchema": {"type": "object", "properties": {
         "subject": {"type": "string"}, "style": {"type": "string", "enum": list(STYLES), "default": "game"},
         "background": {"type": "string", "enum": ["gradient", "white", "transparent"], "default": "gradient"},
         "seed": {"type": "integer"}, "steps": {"type": "integer", "default": DEFAULT_STEPS}},
         "required": ["subject"]}},
    {"name": "get_system_info",
     "description": "NAS OpenVINO devices (GPU name or CPU), RAM/swap, model, last generation timings.",
     "inputSchema": {"type": "object", "properties": {}}},
]


@app.post("/mcp")
async def mcp(request: Request):
    body = await request.json()
    method, mid, params = body.get("method"), body.get("id"), body.get("params") or {}
    def reply(result):
        return {"jsonrpc": "2.0", "id": mid, "result": result}
    if method == "initialize":
        return reply({"protocolVersion": params.get("protocolVersion", "2025-03-26"),
                      "capabilities": {"tools": {}},
                      "serverInfo": {"name": "nas-flux3-klein-icon", "version": "0.1.0-experimental"}})
    if method in ("notifications/initialized", "notifications/cancelled"):
        return JSONResponse(status_code=202, content={})
    if method == "ping":
        return reply({})
    if method == "tools/list":
        return reply({"tools": TOOLS})
    if method == "tools/call":
        name, args = params.get("name"), params.get("arguments") or {}
        try:
            if name == "get_system_info":
                return reply({"content": [{"type": "text", "text": json.dumps(health(), indent=2)}]})
            if name == "generate_icon":
                png, meta = generate_icon(args["subject"], args.get("style", "game"),
                                          args.get("background", "gradient"), 1024,
                                          args.get("steps"), args.get("seed"))
                base = os.environ.get("PUBLIC_BASE_URL", "").rstrip("/")
                text = json.dumps({**meta, "url": f"{base}/results/{meta['file']}" if base else None})
                return reply({"content": [{"type": "image", "data": base64.b64encode(png).decode(),
                                           "mimeType": "image/png"},
                                          {"type": "text", "text": text}]})
            raise ValueError(f"unknown tool {name}")
        except Exception as e:
            traceback.print_exc()
            _state["error"] = f"{type(e).__name__}: {e}"
            return reply({"content": [{"type": "text", "text": _state["error"]}], "isError": True})
    return {"jsonrpc": "2.0", "id": mid, "error": {"code": -32601, "message": f"method not found: {method}"}}


@app.get("/results/{name}")
def result_file(name: str):
    from fastapi.responses import FileResponse
    p = RESULTS / Path(name).name
    if not p.exists():
        return JSONResponse(status_code=404, content={"error": "not found"})
    return FileResponse(p, media_type="image/png")


if __name__ == "__main__":
    import uvicorn
    print("OpenVINO devices:", ov_devices(), flush=True)
    print("Mem GiB:", mem_info(), flush=True)
    uvicorn.run(app, host="0.0.0.0", port=int(os.environ.get("PORT", "8010")))
