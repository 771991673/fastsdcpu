#!/usr/bin/env bash
# One command setup and launch for the SANA OpenAI-compatible image API.
#
# Works on Linux and macOS. It installs uv when missing, creates a Python
# 3.11 environment, installs the dependencies, and starts the API on
# 0.0.0.0 so other devices on the same network can use it.
set -euo pipefail
cd "$(dirname "$0")"

ACTION="${1:-up}"
SANA_MODEL_ID="${SANA_MODEL_ID:-Efficient-Large-Model/Sana_Sprint_0.6B_1024px_diffusers}"
SANA_API_PORT="${SANA_API_PORT:-8000}"
SANA_STEPS="${SANA_STEPS:-2}"
SANA_GUIDANCE_SCALE="${SANA_GUIDANCE_SCALE:-4.5}"
export SANA_MODEL_ID SANA_API_PORT SANA_STEPS SANA_GUIDANCE_SCALE

PYTHON=""

usage() {
    cat <<EOF
Usage: ./setup-sana-api.sh [up|install|docker|down|logs]

  up       Install dependencies if needed and start the API (default)
  install  Only install the Python environment and dependencies
  docker   Start the API with Docker Compose instead of the local env
  down     Stop the Docker Compose API
  logs     Follow the Docker Compose logs

Environment variables:
  SANA_MODEL_ID          Default: $SANA_MODEL_ID
  SANA_API_PORT          Default: $SANA_API_PORT
  SANA_STEPS             Default: $SANA_STEPS
  SANA_GUIDANCE_SCALE    Default: $SANA_GUIDANCE_SCALE
  API_KEY                Optional bearer token for API clients
  HF_TOKEN               Optional Hugging Face token
EOF
}

ensure_uv() {
    if command -v uv >/dev/null 2>&1; then
        return 0
    fi
    echo "uv was not found. Installing uv..."
    if command -v curl >/dev/null 2>&1; then
        curl -LsSf https://astral.sh/uv/install.sh | sh
    elif command -v wget >/dev/null 2>&1; then
        wget -qO- https://astral.sh/uv/install.sh | sh
    else
        echo "Error: curl or wget is required to install uv."
        echo "Install uv manually: https://docs.astral.sh/uv/getting-started/installation/"
        exit 1
    fi
    export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
    if ! command -v uv >/dev/null 2>&1; then
        echo "Error: uv installation failed."
        exit 1
    fi
}

ensure_env() {
    ensure_uv

    if [ -x "env/bin/python" ]; then
        PYTHON="env/bin/python"
    elif [ -x "env/Scripts/python.exe" ]; then
        PYTHON="env/Scripts/python.exe"
    else
        echo "Creating Python 3.11 environment in ./env ..."
        uv venv --python 3.11.6 env
        if [ -x "env/bin/python" ]; then
            PYTHON="env/bin/python"
        else
            PYTHON="env/Scripts/python.exe"
        fi
    fi

    if ! "$PYTHON" -c "import torch, diffusers, transformers, fastapi, uvicorn, PIL, openvino, yaml" >/dev/null 2>&1; then
        echo "Installing dependencies. The first run can take several minutes..."
        if [ "$(uname -s)" = "Darwin" ]; then
            # The PyTorch CPU index does not publish macOS wheels.
            uv pip install --python "$PYTHON" torch==2.8.0 torchvision==0.23.0
        else
            uv pip install --python "$PYTHON" torch==2.8.0 torchvision==0.23.0 \
                --index-url https://download.pytorch.org/whl/cpu
        fi
        uv pip install --python "$PYTHON" -r requirements.txt
    fi
}

show_urls() {
    local ip=""
    if command -v ipconfig >/dev/null 2>&1; then
        ip="$(ipconfig getifaddr en0 2>/dev/null || true)"
        [ -n "$ip" ] || ip="$(ipconfig getifaddr en1 2>/dev/null || true)"
    fi
    if [ -z "$ip" ]; then
        ip="$(hostname -I 2>/dev/null | tr ' ' '\n' \
            | grep -E '^[0-9]+\.[0-9]+\.[0-9]+\.[0-9]+$' \
            | head -n 1 || true)"
    fi

    echo
    echo "Local docs:   http://localhost:${SANA_API_PORT}/docs"
    if [ -n "$ip" ]; then
        echo "Network docs: http://${ip}:${SANA_API_PORT}/docs"
    else
        echo "Network docs: http://<this-computer-ip>:${SANA_API_PORT}/docs"
    fi
    echo "Model:        ${SANA_MODEL_ID}"
    echo
}

docker_compose() {
    if ! command -v docker >/dev/null 2>&1; then
        echo "Docker was not found. Install Docker or run ./setup-sana-api.sh without 'docker'."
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
}

ensure_docker_env() {
    [ -f .env.sana ] && return 0
    echo "Creating .env.sana"
    cat > .env.sana <<EOF
# SANA OpenAI-compatible image API
SANA_MODEL_ID=${SANA_MODEL_ID}
SANA_API_PORT=${SANA_API_PORT}
SANA_STEPS=${SANA_STEPS}
SANA_GUIDANCE_SCALE=${SANA_GUIDANCE_SCALE}
DEVICE=${DEVICE:-cpu}
# Optional. When set, send Authorization: Bearer <API_KEY>
API_KEY=${API_KEY:-}
# Optional Hugging Face token for gated downloads.
HF_TOKEN=${HF_TOKEN:-}
EOF
}

case "$ACTION" in
    up|start|"")
        ensure_env
        show_urls
        echo "Starting the API. Leave this window open and press Ctrl+C to stop."
        exec uv run --no-project --python "$PYTHON" src/app.py \
            --sana-api --sana_model_id "$SANA_MODEL_ID" --port "$SANA_API_PORT"
        ;;
    install)
        ensure_env
        echo "Setup complete. Start the API with ./setup-sana-api.sh"
        ;;
    docker)
        docker_compose
        ensure_docker_env
        echo "Building and starting the SANA API. The first run downloads the model."
        docker compose -f docker-compose.sana-api.yml --env-file .env.sana up --build -d
        show_urls
        ;;
    down)
        docker_compose
        ensure_docker_env
        docker compose -f docker-compose.sana-api.yml --env-file .env.sana down
        ;;
    logs)
        docker_compose
        ensure_docker_env
        docker compose -f docker-compose.sana-api.yml --env-file .env.sana logs -f sana-api
        ;;
    -h|--help|help)
        usage
        ;;
    *)
        usage
        exit 1
        ;;
esac
