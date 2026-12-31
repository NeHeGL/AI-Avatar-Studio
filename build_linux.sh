#!/bin/sh
# build_linux.sh - builds the single-file program on Linux, in dist/
# Needs uv (https://docs.astral.sh/uv/); it fetches Python 3.11 itself.
# Tested on Ubuntu only; the Windows build is build_windows.bat.
set -e
cd "$(dirname "$0")"
# missing system packages are installed with apt (Ubuntu, Debian, Mint); sudo asks for your password
if command -v apt-get >/dev/null 2>&1; then
    need=""
    command -v objdump >/dev/null 2>&1 || need="$need binutils"
    if [ -n "$need" ]; then
        echo "Installing:$need"
        sudo apt-get install -y $need || echo "Could not install. Run: sudo apt update && sudo apt install$need"
    fi
fi
command -v uv >/dev/null || { echo "uv was not found: curl -LsSf https://astral.sh/uv/install.sh | sh"; exit 1; }
uv run --no-project --python 3.11 build_standalone.py "$@"
