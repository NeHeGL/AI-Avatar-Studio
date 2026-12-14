"""AI-Avatar-Studio.exe: unpacks the app next to itself, sets up Python and the packages the first time, then starts it.

The .exe carries the app's own files (payload.zip) and the `uv` tool (uv.exe), so nothing has to be installed first, not even Python. It is
built by build_standalone.py. Put it in the folder (or on the drive) where you want the app and its downloads to live (about 50 GB in all): it
creates an "AI Avatar Studio" folder beside itself. The models are downloaded by the app, with progress on its start screen.

  "AI-Avatar-Studio.exe"              set up whatever is missing, then start the app
  "AI-Avatar-Studio.exe" --16bit      MiniCPM as downloaded instead of 8-bit (more graphics memory); --4bit for less than 8-bit
  "AI-Avatar-Studio.exe" --web        open it in a browser tab instead of its own window
  "AI-Avatar-Studio.exe" --check      unpack and report what would be done; installs nothing, starts nothing
  "AI-Avatar-Studio.exe" --install-only   set up the Python environments, but do not start the app
"""
from __future__ import annotations

import importlib.util
import json
import os
import shutil
import subprocess
import sys
import zipfile
# used by installer.py, which is loaded from disk: imported here so that PyInstaller packs them into the exe
import hashlib, threading, urllib.request  # noqa: E401, F401
from pathlib import Path

FROZEN = bool(getattr(sys, "frozen", False))
BUNDLE = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parent))
EXE_DIR = Path(sys.executable).resolve().parent if FROZEN else Path(__file__).resolve().parent

def say(msg: str = "") -> None:
    print(msg, flush=True)


def app_dir() -> Path:
    for d in (EXE_DIR, EXE_DIR.parent):  # the exe sits inside (or in dist\ of) an existing copy of the app: a development checkout
        if (d / "start_all.py").exists():
            return d
    return EXE_DIR / "AI Avatar Studio"


def payload() -> zipfile.ZipFile | None:
    z = BUNDLE / "payload.zip"
    return zipfile.ZipFile(z) if z.exists() else None


def unpack(app: Path) -> str:
    """Write the app's files into `app` (only when they are not already this version). Never touches data/, the models or the environments."""
    if (app / ".git").exists():  # a development checkout: run it as it is, never overwrite its files
        return "dev"
    z = payload()
    if z is None:
        return "dev"
    with z:
        version = json.loads(z.read("release.json"))["version"]
        marker = app / ".release"
        if marker.exists() and marker.read_text(encoding="utf-8").strip() == version:
            say(f"  [OK] The app files are already version {version}.")
            return version
        say(f"  Unpacking the app (version {version}) into {app} ...")
        n = 0
        for info in z.infolist():
            if info.is_dir() or info.filename == "release.json":
                continue
            dest = app / info.filename
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(z.read(info))
            n += 1
        marker.write_text(version, encoding="utf-8")
        say(f"  [OK] {n} files unpacked.")
    return version


def uv_exe() -> str:
    bundled = BUNDLE / "uv.exe"
    if bundled.exists():
        return str(bundled)
    found = shutil.which("uv")
    if not found:
        raise SystemExit("The uv tool is missing from this build.")
    return found


def installer(app: Path):
    """The app's own installer.py, from the folder that was just unpacked: the same steps install.bat runs."""
    sys.path.insert(0, str(app))
    spec = importlib.util.spec_from_file_location("installer", app / "installer.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def env_ready(app: Path) -> bool:
    return all((venv / "installed.txt").exists() for venv, *_ in installer(app).ENVS)


def stop_old_servers() -> None:
    ps = "foreach($p in 8765,8770,8771,8772,8773,8774){Get-NetTCPConnection -LocalPort $p -State Listen -ErrorAction SilentlyContinue | ForEach-Object { Stop-Process -Id $_.OwningProcess -Force -ErrorAction SilentlyContinue }}"
    subprocess.run(["powershell", "-NoProfile", "-Command", ps], capture_output=True)


def start(app: Path, args: set[str]) -> int:
    bits = "4" if "--4bit" in args else "16" if "--16bit" in args else "8"
    env = dict(os.environ, AVATAR_WINDOW="web" if "--web" in args else "app", AVATAR_LLM_MODE="relaxed", AVATAR_MINICPM_BITS=bits, AVATAR_FACE_BITS="4")
    say("Closing any old AI Avatar Studio servers first ...")
    stop_old_servers()
    say("Starting AI Avatar Studio (the models start in the background) ...")
    return subprocess.run([str(app / "ml" / ".venv" / "Scripts" / "python.exe"), "start_all.py"], cwd=app, env=env).returncode


def main() -> int:
    args = set(sys.argv[1:])
    say("=" * 60)
    say("  AI Avatar Studio")
    say("=" * 60)
    app = app_dir()
    version = unpack(app)
    if "--check" in args:
        say(f"\nCheck only: app folder {app} (version {version}); Python environments ready: {env_ready(app)}; uv: {uv_exe()}")
        return 0
    # UV_LINK_MODE=copy: the package cache is usually on another drive than the install, where uv cannot link files and would print a warning
    os.environ["UV_LINK_MODE"] = "copy"
    try:
        installer(app).setup_environments(uv_exe(), say)
    except subprocess.CalledProcessError:
        raise SystemExit("\n[ERROR] The install failed. Check your internet connection and try again; it picks up where it left off.")
    if "--install-only" in args:
        say("\nInstall finished: the environments are ready. Start the app by running this program again.")
        return 0
    rc = start(app, args)
    if rc != 0:
        say(f"\nAI Avatar Studio stopped with an error (code {rc}). See the messages above.")
        if sys.stdin and sys.stdin.isatty():
            input("Press Enter to close ...")
    return rc


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        raise SystemExit(130)
    except SystemExit as e:
        if isinstance(e.code, str):
            say(e.code)
            if sys.stdin and sys.stdin.isatty():
                input("Press Enter to close ...")
            raise SystemExit(1)
        raise
