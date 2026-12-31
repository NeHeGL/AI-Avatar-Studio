"""Build dist/AI-Avatar-Studio.exe. It never makes a zip: the GitHub "Release" workflow zips the .exe
with README.md and app_image.jpg.

  python build_standalone.py [version]        (or double-click build_windows.bat)

The .exe is launcher.py packed with PyInstaller. Inside it: the app's own files (payload.zip) and the `uv` tool, which sets up Python 3.11 and the
packages on first run. It holds none of your people, chats, voice samples or logs, and none of the large downloads (the Python packages and
PyTorch, and the models, about 32 GB): those are fetched when it is first run.
The GitHub "Release" workflow runs this through build_windows.bat. Needs `uv` (https://docs.astral.sh/uv/) on the PATH.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DIST = ROOT / "dist"
BUILD = ROOT / "build"
NAME = "AI-Avatar-Studio"

FILES = [
    "installer.py", "start_all.py", "tools/stop.ps1", "tools/stop.sh", "requirements.txt", "README.md", "LICENSE",
    "ml/minicpm/server.py", "ml/minicpm/requirements.txt", "ml/voice/server.py", "ml/voice/requirements.txt", "ml/gemma/server.py",
    "ml/realtime/flashhead_render_server.py", "ml/realtime/setup_flashhead.py",
]
DIRS = ["app", "static", "demo", "ml/realtime/flashhead_stubs"]
SKIP_PARTS = {"__pycache__"}
SKIP_SUFFIX = {".pyc"}


def payload(version: str) -> Path:
    BUILD.mkdir(exist_ok=True)
    out = BUILD / "payload.zip"
    paths = [ROOT / f for f in FILES if (ROOT / f).exists()]
    for d in DIRS:
        paths += [p for p in sorted((ROOT / d).rglob("*")) if p.is_file() and not (SKIP_PARTS & set(p.parts)) and p.suffix not in SKIP_SUFFIX]
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for p in paths:
            z.write(p, p.relative_to(ROOT).as_posix())
        z.writestr("release.json", json.dumps({"version": version, "built": int(time.time())}))
    print(f"payload: {len(paths)} files, {out.stat().st_size / 1e6:.1f} MB")
    return out


def main() -> int:
    version = sys.argv[1] if len(sys.argv) > 1 else "dev"
    uv = shutil.which("uv")
    if not uv:
        print("uv is needed to build (https://docs.astral.sh/uv/).")
        return 1
    pay = payload(version)
    DIST.mkdir(exist_ok=True)
    cmd = [
        uv, "tool", "run", "--python", "3.11", "pyinstaller", "--noconfirm", "--clean", "--onefile", "--console", "--name", NAME,
        "--distpath", str(DIST), "--workpath", str(BUILD / "pyinstaller"), "--specpath", str(BUILD),
        "--icon", str(ROOT / "static" / "icons" / "app.ico"),
        "--add-data", f"{pay}{os.pathsep}.", "--add-binary", f"{uv}{os.pathsep}.", str(ROOT / "launcher.py"),
    ]
    if subprocess.run(cmd, cwd=ROOT).returncode != 0:
        return 1
    exe = DIST / (f"{NAME}.exe" if os.name == "nt" else NAME)
    print(f"\nBuilt {exe} ({exe.stat().st_size / 1e6:.1f} MB).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
