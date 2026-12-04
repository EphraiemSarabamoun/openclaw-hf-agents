#!/usr/bin/env bash
# One command to chat with a Hugging Face model as a local OpenClaw agent.
#
# What this script does, in order, then hands over to launcher.py:
#   1. Checks that the Node.js on PATH is one OpenClaw supports. Nothing is built before this.
#   2. Builds the Python environment in .venv (with uv when available, else python3 -m venv),
#      and reinstalls only when requirements.txt changed since the last install.
#   3. Installs OpenClaw into node_modules from the pinned package-lock.json.
#   4. Runs launcher.py with every argument passed through.
#
# Written for bash 3.2 (the macOS default), so it avoids newer bash features.
set -euo pipefail

# Node versions OpenClaw 2026.12.2 accepts (its package.json "engines" field):
# 24.16.0 or newer within 24.x, or 26.1.0 or newer.
NODE_NEEDED="24.16.0 or newer in the 24.x line, or 26.1.0 or newer"
PYTHON_VERSION_FOR_UV="3.12"   # uv fetches this Python itself when it is missing
VENV_DIR=".venv"
VENV_MARKER="$VENV_DIR/installed-requirements.txt"   # copy of requirements.txt at last install

cd "$(dirname "$0")"

say() {
    # Print one status line, prefixed so it is clear where it came from.
    echo "run.sh: $*"
}

die() {
    # Print an error line and stop with status 1.
    echo "run.sh: error: $*" >&2
    exit 1
}

node_version_ok() {
    # Succeed when version $1 (like 24.23.0) is inside OpenClaw's supported range.
    local major minor
    IFS=. read -r major minor _ <<< "$1"
    if [ "$major" -eq 24 ] && [ "$minor" -ge 16 ]; then return 0; fi
    if [ "$major" -eq 26 ] && [ "$minor" -ge 1 ]; then return 0; fi
    if [ "$major" -gt 26 ]; then return 0; fi
    return 1
}

check_node() {
    # Stop early, before installing anything, when Node is missing or the wrong version.
    local found
    if ! command -v node > /dev/null 2>&1 || ! command -v npm > /dev/null 2>&1; then
        echo "run.sh: Node.js was not found on PATH." >&2
        echo "run.sh: OpenClaw needs Node.js $NODE_NEEDED." >&2
        echo "run.sh: Get it from https://nodejs.org (the 24 LTS installer), or with nvm: nvm install 24" >&2
        exit 1
    fi
    found="$(node -p 'process.versions.node')"
    if ! node_version_ok "$found"; then
        echo "run.sh: found Node.js $found, but OpenClaw needs Node.js $NODE_NEEDED." >&2
        echo "run.sh: Get it from https://nodejs.org (the 24 LTS installer), or with nvm: nvm install 24" >&2
        exit 1
    fi
}

python_ok() {
    # Succeed when the interpreter named in $1 is Python 3.11 or newer (what transformers and peft need).
    "$1" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 11) else 1)' > /dev/null 2>&1
}

build_venv() {
    # Create .venv and install requirements.txt, unless the last install used the same file.
    if [ -x "$VENV_DIR/bin/python" ] && [ -f "$VENV_MARKER" ] && cmp -s requirements.txt "$VENV_MARKER"; then
        return 0
    fi
    if command -v uv > /dev/null 2>&1; then
        say "installing Python packages into $VENV_DIR with uv (PyTorch is large: the first run downloads several GB)"
        [ -x "$VENV_DIR/bin/python" ] || uv venv --python "$PYTHON_VERSION_FOR_UV" "$VENV_DIR"
        uv pip install --python "$VENV_DIR/bin/python" -r requirements.txt
    elif command -v python3 > /dev/null 2>&1 && python_ok python3; then
        say "installing Python packages into $VENV_DIR with pip (PyTorch is large: the first run downloads several GB)"
        [ -x "$VENV_DIR/bin/python" ] || python3 -m venv "$VENV_DIR"
        "$VENV_DIR/bin/python" -m pip install --disable-pip-version-check -r requirements.txt
    else
        die "Python 3.11 or newer is needed, or uv, which fetches its own Python (the easiest fix: https://docs.astral.sh/uv/). Python itself: https://www.python.org"
    fi
    # Written only after a successful install, so an interrupted install is retried next time.
    cp requirements.txt "$VENV_MARKER"
}

install_openclaw() {
    # Install the pinned OpenClaw when it is missing or package-lock.json changed since the install.
    if [ -x node_modules/.bin/openclaw ] && ! [ package-lock.json -nt node_modules/.package-lock.json ]; then
        return 0
    fi
    say "installing OpenClaw into node_modules (about 0.7 GB, one time)"
    npm ci --no-audit --no-fund
}

check_node
build_venv
install_openclaw
exec "$VENV_DIR/bin/python" launcher.py "$@"
