# CPU Icon Maker

Fast icon generation on CPU, integrating the
[Icon/Asset Maker - ComfyUI Flow](https://civitai.com/models/344835/iconasset-maker-comfyui-flow)
by **theally** (Civitai model 344835; credit required when using/sharing
the workflow).

The original flow is an SDXL GPU recipe: Faetastic v24 checkpoint +
xl_more_art-full LoRA, 512px sketch upscaled to 1024px, 30 steps,
CFG 6.04. On CPU that takes many minutes per icon. This integration
keeps the prompt recipe ("plain background, icon, cartoon style, game
asset style") and generates at 512px with a few-step distilled model,
then upscales to 1024px and optionally removes the white background.

## Engines

| Engine | Model | Steps | Notes |
|---|---|---|---|
| `openvino-turbo` (default) | `rupeshs/sdxl-turbo-openvino-int8` + TAESDXL | 2 | Fastest; seconds/icon on a modern desktop CPU |
| `openvino-lightning` | `rupeshs/SDXL-Lightning-2steps-openvino-int8` + TAESDXL | 2 | Alternative distilled SDXL |
| `civitai-lcm-lora` | Faetastic v24 safetensors + xl_more_art LoRA, LCM-LoRA mode | 6 | Closest to the original flow; PyTorch path, slower |

Styles (`configs/icon-presets.json`): `game` (default), `app`, `3d`,
`pixel`.

## API

Start the API server (`python src/app.py --api`), then:

```bash
curl -X POST http://localhost:8000/api/icon \
  -H "Content-Type: application/json" \
  -d '{"subject": "golden treasure chest with gems", "style": "game", "transparent": true}'
```

Response: `{latency, images: [PNG base64], error}` — 1024x1024 PNG,
transparent background when `transparent` is true (white background is
flood-filled to alpha; white details inside the icon are preserved).

`GET /api/icon/presets` lists styles/engines. Optional fields:
`engine`, `output_size`, `steps`, `seed`.

## Civitai engine setup (original checkpoint)

Civitai downloads require an account token (anonymous downloads return
401). With a token from civitai.com → Settings → API Keys:

```bash
export CIVITAI_TOKEN=...
curl -L -H "Authorization: Bearer $CIVITAI_TOKEN" \
  "https://civitai.com/api/download/models/291443?fileId=229182" \
  -o models/SDXLFaetastic_v24.safetensors
curl -L -H "Authorization: Bearer $CIVITAI_TOKEN" \
  "https://civitai.com/api/download/models/152309" \
  -o lora_models/xl_more_art-full_v1.safetensors
```

Then call `/api/icon` with `"engine": "civitai-lcm-lora"`. This uses
LCM-LoRA mode (`latent-consistency/lcm-lora-sdxl`) on the single-file
SDXL checkpoint, with xl_more_art at weight 0.5 when the file exists.
Checkpoint/LoRA licenses are separate from the workflow's; check them
before commercial use. SDXL Turbo/Lightning weights are research-use
distillations of SDXL (OpenRAIL++-M).

## Verified benchmark (2026-12-22)

Intel i5-12400, 40 GB RAM, CPU only (torch 2.8.0+cpu, `DEVICE=cpu`),
`openvino-turbo`, 512x512, guidance 1.0, TAESDXL, API mode:

- First generation incl. model download (~48 s) + compile: 78.4 s
- First generation with model cached (pipeline load/compile): 24.8 s
- Warm, 2 steps: **6.7 s/icon** (recommended default)
- Warm, 1 step: 3.6 s/icon (visibly lower quality)

Windows install note: `requirements.txt` can pull a too-new torch that
breaks diffusers (`torch.jit.script` removed). After install,
force-reinstall `torch==2.8.0+cpu` + `torchvision==0.23.0+cpu`, then
pin `numpy==1.26.4` / `Pillow==9.4.0`. Python 3.11 via uv venv.

The `civitai-lcm-lora` engine is a PyTorch LCM-LoRA path (OpenVINO
cannot load Civitai single-file checkpoints), so expect it to be much
slower than the OpenVINO engines. The base model filename must contain
"xl" for the SDXL pipeline to be selected
(`SDXLFaetastic_v24.safetensors` qualifies); xl_more_art must live in
`lora_models/` and is applied unfused at weight 0.5.

## ComfyUI version

A ComfyUI workflow version of the same recipe (Faetastic +
xl_more_art + SDXL-Lightning 4-step LoRA, 512px, CFG 1, TAESDXL)
exists outside this repo; this FastSD integration is the faster
OpenVINO route and does not need ComfyUI.
