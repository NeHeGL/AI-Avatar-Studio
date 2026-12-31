#!/bin/sh
# install.sh - the Linux counterpart of install.bat: Python, the packages and the models. Safe to run again.
# Needs an NVIDIA driver and uv (https://docs.astral.sh/uv/). Tested on Ubuntu only.
set -e
cd "$(dirname "$0")"
# missing system packages are installed with apt (Ubuntu, Debian, Mint); sudo asks for your password
if command -v apt-get >/dev/null 2>&1; then
    need=""
    command -v gcc >/dev/null 2>&1 || need="$need gcc"
    dpkg -s libgomp1 >/dev/null 2>&1 || need="$need libgomp1"
    if [ -n "$need" ]; then
        echo "Installing:$need"
        sudo apt-get install -y $need || echo "Could not install. Run: sudo apt update && sudo apt install$need"
    fi
fi
if ! command -v uv >/dev/null 2>&1; then
    export PATH="$HOME/.local/bin:$PATH"
    if ! command -v uv >/dev/null 2>&1; then
        echo "Installing uv (it fetches Python and the packages) ..."
        { curl -LsSf https://astral.sh/uv/install.sh || wget -qO- https://astral.sh/uv/install.sh; } | sh
    fi
    command -v uv >/dev/null 2>&1 || { echo "uv could not be installed. See https://docs.astral.sh/uv/"; exit 1; }
fi
# the package cache is often on another drive than the app, where uv cannot link files and would warn
UV_LINK_MODE=copy uv run --no-project --python 3.11 installer.py
