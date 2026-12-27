#!/usr/bin/env bash
# One command setup and launch for the Iris-3B OpenAI-compatible image API.
#
# Works on Linux and macOS. It installs uv when missing, creates a Python
# 3.11 environment, installs the dependencies, and starts the API on
# 0.0.0.0 so other devices on the same network can use it.
set -euo pipefail
cd "$(dirname "$0")"

ACTION="${1:-up}"
IRIS_MODEL_ID="${IRIS_MODEL_ID:-rupeshs/iris-3b-int8-ov}"
IRIS_API_PORT="${IRIS_API_PORT:-8000}"
IRIS_STEPS="${IRIS_STEPS:-4}"
IRIS_LOW_MEMORY="${IRIS_LOW_MEMORY:-1}"
export IRIS_MODEL_ID IRIS_API_PORT IRIS_STEPS IRIS_LOW_MEMORY

PYTHON=""

usage() {
    cat <<EOF
Usage: ./setup-iris-api.sh [up|install|docker|down|logs]

  up       Install dependencies if needed and start the API (default)
  install  Only install the Python environment and dependencies
  docker   Start the API with Docker Compose instead of the local env
  down     Stop the Docker Compose API
  logs     Follow the Docker Compose logs

Environment variables:
  IRIS_MODEL_ID          Default: $IRIS_MODEL_ID
  IRIS_API_PORT          Default: $IRIS_API_PORT
  IRIS_STEPS             Default: $IRIS_STEPS
  IRIS_WARMUP            Default: 1 (set 0 to skip startup generation)
  IRIS_LOW_MEMORY        Default: 1 (keep one Iris model in RAM at a time)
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
    echo "Local docs:   http://localhost:${IRIS_API_PORT}/docs"
    if [ -n "$ip" ]; then
        echo "Network docs: http://${ip}:${IRIS_API_PORT}/docs"
    else
        echo "Network docs: http://<this-computer-ip>:${IRIS_API_PORT}/docs"
    fi
    echo "Model:        ${IRIS_MODEL_ID}"
    echo "Image size:   1024x1024"
    echo "This model needs about 8.4 GB of RAM."
    echo
}

docker_compose() {
    if ! command -v docker >/dev/null 2>&1; then
        echo "Docker was not found. Install Docker or run ./setup-iris-api.sh without 'docker'."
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
    [ -f .env.iris ] && return 0
    echo "Creating .env.iris"
    cat > .env.iris <<EOF
# Iris-3B OpenAI-compatible image API
IRIS_MODEL_ID=${IRIS_MODEL_ID}
IRIS_API_PORT=${IRIS_API_PORT}
IRIS_STEPS=${IRIS_STEPS}
IRIS_WARMUP=${IRIS_WARMUP:-1}
IRIS_LOW_MEMORY=${IRIS_LOW_MEMORY:-1}
DEVICE=${DEVICE:-CPU}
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
            --iris-api --iris_model_id "$IRIS_MODEL_ID" --port "$IRIS_API_PORT"
        ;;
    install)
        ensure_env
        echo "Setup complete. Start the API with ./setup-iris-api.sh"
        ;;
    docker)
        docker_compose
        ensure_docker_env
        echo "Building and starting the Iris-3B API. The first run downloads the model."
        docker compose -f docker-compose.iris-api.yml --env-file .env.iris up --build -d
        show_urls
        ;;
    down)
        docker_compose
        ensure_docker_env
        docker compose -f docker-compose.iris-api.yml --env-file .env.iris down
        ;;
    logs)
        docker_compose
        ensure_docker_env
        docker compose -f docker-compose.iris-api.yml --env-file .env.iris logs -f iris-api
        ;;
    -h|--help|help)
        usage
        ;;
    *)
        usage
        exit 1
        ;;
esac
