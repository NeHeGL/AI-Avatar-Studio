#!/bin/sh
# AI Avatar Studio: setup for Linux. "sh setup.sh" for the menu, or name what you want: sh setup.sh app | web | app-max | web-max | stop | install | build | shortcuts
# It prepares what is needed the first time. Tested on Ubuntu.
cd "$(dirname "$0")" || exit 1

build() (
set -e
# missing system packages are installed with apt (Ubuntu, Debian, Mint); sudo asks for your password
if command -v apt-get >/dev/null 2>&1; then
    need=""
    command -v objdump >/dev/null 2>&1 || need="$need binutils"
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
uv run --no-project --python 3.11 build_standalone.py "$@"
)

do_app() {
sh start.sh
}

do_web() {
sh start.sh --web
}

do_app_max() {
sh start.sh --max
}

do_web_max() {
sh start.sh --web --max
}

do_stop() {
sh tools/stop.sh
}

do_install() {
bash install.sh
}

do_shortcuts() {
[ -x "dist/AI-Avatar-Studio" ] || build || return 1
for dir in "${SETUP_SHORTCUT_DIR:-$HOME/.local/share/applications}" "${SETUP_SHORTCUT_DIR:-$HOME/Desktop}"; do
    mkdir -p "$dir"
    printf '[Desktop Entry]\nType=Application\nName=AI Avatar Studio\nExec="%s"\nPath=%s\nIcon=%s\nTerminal=false\n' \
        "$PWD/dist/AI-Avatar-Studio" "$PWD" "$PWD/icon.png" > "$dir/AI Avatar Studio.desktop"
    chmod 755 "$dir/AI Avatar Studio.desktop"
done
echo "Shortcuts added."
}

DO="$1"
if [ -z "$DO" ]; then
    printf '\n  AI Avatar Studio\n\n'
    echo '    1. Start app'
    echo '    2. Start web'
    echo '    3. Start app (Max Quality)'
    echo '    4. Start web (Max Quality)'
    echo '    5. Stop'
    echo '    6. Install or repair'
    echo '    7. Build the program'
    echo '    8. Add to the applications menu and desktop'
    printf '\n  Pick a number, or Enter to quit: '
    read -r n
    case "$n" in
        1) DO=app ;;
        2) DO=web ;;
        3) DO=app-max ;;
        4) DO=web-max ;;
        5) DO=stop ;;
        6) DO=install ;;
        7) DO=build ;;
        8) DO=shortcuts ;;
        *) exit 0 ;;
    esac
fi
case "$DO" in
    app) do_app ;;
    web) do_web ;;
    app-max) do_app_max ;;
    web-max) do_web_max ;;
    stop) do_stop ;;
    install) do_install ;;
    build) shift; build "$@" ;;
    shortcuts) do_shortcuts ;;
    *) echo "Use: sh setup.sh app | web | app-max | web-max | stop | install | build | shortcuts"; exit 2 ;;
esac
