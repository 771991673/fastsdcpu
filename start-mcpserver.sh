#!/usr/bin/env bash
echo Starting FastSD CPU please wait...
set -e

BASEDIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_COMMAND="$BASEDIR/env/bin/python"

if [ ! -x "$PYTHON_COMMAND" ]; then
    echo "Error: Python environment not found, please run ./install.sh first"
    exit 1
fi

if ! command -v uv &>/dev/null; then
    echo "Error: uv command not found, please install uv and try again"
    exit 1
fi

python_version=$("$PYTHON_COMMAND" --version 2>&1 | awk '{print $2}')
echo "Python version : $python_version"

uv run --no-project --python "$PYTHON_COMMAND" "$BASEDIR/src/app.py" --mcp
