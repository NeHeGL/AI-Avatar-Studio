#!/bin/sh
# start.sh - starts AI Avatar Studio on Linux; installs first if needed. Ctrl+C stops it.
# Options: --web (browser tab instead of its own window), --max (Max Quality), --4bit (smallest model).
set -e
cd "$(dirname "$0")"
export AVATAR_WINDOW=app AVATAR_MINICPM_BITS=8 AVATAR_LLM_MODE=relaxed AVATAR_FACE_BITS=4
for a in "$@"; do
    case "$a" in
        --web) AVATAR_WINDOW=web ;;
        --max) AVATAR_MINICPM_BITS=16 ;;
        --4bit) AVATAR_MINICPM_BITS=4 ;;
        *) echo "Unknown option: $a (use --web, --max or --4bit)"; exit 1 ;;
    esac
done
for v in ml ml/minicpm ml/voice; do
    [ -x "$v/.venv/bin/python" ] || { sh install.sh; break; }
done
sh tools/stop.sh
exec ml/.venv/bin/python start_all.py
