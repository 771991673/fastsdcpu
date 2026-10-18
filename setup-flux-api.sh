#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

echo "FastSD CPU - FLUX.2-klein OpenAI image API"
echo

if ! command -v docker >/dev/null 2>&1; then
    echo "Docker was not found. Install Docker and try again."
    exit 1
fi

if ! docker info >/dev/null 2>&1; then
    echo "Docker is installed but the engine is not running."
    exit 1
fi

if ! docker compose version >/dev/null 2>&1; then
    echo "Docker Compose v2 is required."
    exit 1
fi

if [[ ! -f .env.flux ]]; then
    echo "Creating .env.flux"
    cat > .env.flux <<'EOF'
# OpenVINO device: CPU, GPU, or NPU
DEVICE=CPU
FLUX_API_PORT=8000
# Inference steps used when the request omits steps and quality. Must be 2, 3, or 4.
FLUX_STEPS=4
# Download and compile the model when the container starts.
FLUX_WARMUP=1
FLUX_MODEL_ID=rupeshs/flux2-klein-4b-int4-ov
# Optional. When set, send Authorization: Bearer <API_KEY>
API_KEY=
# Optional Hugging Face token for gated downloads.
HF_TOKEN=
EOF
fi

compose=(docker compose -f docker-compose.flux-api.yml --env-file .env.flux)

case "${1:-up}" in
    down)
        "${compose[@]}" down
        ;;
    logs)
        "${compose[@]}" logs -f flux-api
        ;;
    up|"")
        echo "Building and starting the FLUX.2-klein API. The first run downloads the model."
        echo "This model needs about 8 GB of RAM."
        "${compose[@]}" up --build -d
        cat <<'EOF'

API is starting on http://localhost:8000
Docs:          http://localhost:8000/docs
Health:        http://localhost:8000/health
Models:        http://localhost:8000/v1/models
Generate:      POST /v1/images/generations
Edit:          POST /v1/images/edits
Restore:       POST /v1/images/restorations
Colorize:      POST /v1/images/colorizations

Steps are 2, 3, or 4. quality=standard uses 2 steps, quality=hd uses 4.
Edit tasks: edit, restore, colorize, restore_and_colorize, enhance.

Follow logs:  ./setup-flux-api.sh logs
Stop:          ./setup-flux-api.sh down

Example:
  curl http://localhost:8000/v1/images/generations \
    -H "Content-Type: application/json" \
    -d '{"model":"flux.2-klein-4b","prompt":"a red fox in snow","size":"1024x1024","steps":4}'
EOF
        ;;
    *)
        echo "Usage: ./setup-flux-api.sh [up|down|logs]"
        exit 1
        ;;
esac
