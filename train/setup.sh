#!/bin/sh
# setup.sh -- builds tactus's training environment, ALL of it inside this
# folder: Python itself (.python/), the libraries (.venv/), uv's download
# cache (.uv-cache/) and, once a model first runs, its weights (.cache/).
# Nothing system-wide, no admin. To undo: delete those four folders.
set -eu
here=$(cd "$(dirname "$0")" && pwd)
export UV_CACHE_DIR="$here/.uv-cache"
export UV_PYTHON_INSTALL_DIR="$here/.python"
export UV_PYTHON_PREFERENCE=only-managed
uv python install --no-bin 3.12
uv venv --clear --python 3.12 "$here/.venv"
uv pip install --python "$here/.venv/bin/python" -r "$here/requirements.txt"
uv pip freeze --python "$here/.venv/bin/python" > "$here/requirements.lock"
echo "ready: $here/py"
