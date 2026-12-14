"""Everything that has to be on this PC before the studio runs: three Python environments, the models and FFmpeg.

  uv run --no-project --python 3.11 installer.py        install whatever is missing (install.bat does this)
  ml\\.venv\\Scripts\\python.exe installer.py --check    exit 0 if everything is installed, 1 (and list what is missing) if not

Each step is skipped when already done. Only the standard library is used up to the point where ml/.venv exists.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import threading
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ML = ROOT / "ml"
# (environment, the versions it gets, packages added without their own dependency lists)
# mediapipe asks for numpy below 2, which would pull everything else back; it works with numpy 2, so it goes in on its own.
ENVS = [(ML / ".venv", ROOT / "requirements.txt", ["mediapipe==0.10.18"]),
        (ML / "minicpm" / ".venv", ML / "minicpm" / "requirements.txt", []),
        (ML / "voice" / ".venv", ML / "voice" / "requirements.txt", [])]
# MiniCPM runs code that comes with the model, so one known revision is fetched, never "whatever is newest"
MINICPM_REPO, MINICPM_REV = "openbmb/MiniCPM-o-4_5", "fb09628e98b1f55d8d5b863e0eccfcdd11bff499"
MINICPM_DIR = ML / "minicpm" / "model"
QWEN_REPO = os.environ.get("AVATAR_QWEN_MODEL", "Qwen/Qwen3-TTS-12Hz-1.7B-Base")
FFMPEG = ML / "realtime" / "ffmpeg" / "ffmpeg-master-latest-win64-gpl" / "bin" / "ffmpeg.exe"
FFMPEG_URL = "https://github.com/BtbN/FFmpeg-Builds/releases/download/latest/ffmpeg-master-latest-win64-gpl.zip"
YUNET = ML / "realtime" / "models" / "face_detection_yunet_2023mar.onnx"
YUNET_URL = "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx"


# ---------------------------------------------------------------- the environments
def setup_environments(uv: str, say=print) -> None:
    for venv, needs, alone in ENVS:
        stamp = venv / "installed.txt"
        want = hashlib.sha256(needs.read_bytes() + " ".join(alone).encode()).hexdigest()
        if stamp.exists() and stamp.read_text() == want:
            continue
        say(f"== Python environment {venv.relative_to(ROOT)} (several GB the first time) ==")
        python = venv / "Scripts" / "python.exe"
        if not python.exists():
            subprocess.run([uv, "venv", "--python", "3.11", "--seed", str(venv)], check=True)
        subprocess.run([uv, "pip", "install", "--python", str(python), "--index-strategy", "unsafe-best-match", "-r", str(needs)], check=True)
        if alone:
            subprocess.run([uv, "pip", "install", "--python", str(python), "--no-deps", *alone], check=True)
        stamp.write_text(want)


# ---------------------------------------------------------------- the downloads
def minicpm_ready() -> bool:
    try:
        shards = set(json.loads((MINICPM_DIR / "model.safetensors.index.json").read_text())["weight_map"].values())
    except (OSError, ValueError, KeyError):
        return False
    return (MINICPM_DIR / "config.json").exists() and all((MINICPM_DIR / s).exists() for s in shards)


def qwen_ready() -> bool:
    try:
        from huggingface_hub import snapshot_download

        folder = Path(snapshot_download(QWEN_REPO, local_files_only=True))
        return (folder / "model.safetensors").exists() and (folder / "speech_tokenizer" / "model.safetensors").exists()
    except Exception:
        return False


def video_ready() -> bool:
    sys.path.insert(0, str(ML / "realtime"))
    import setup_flashhead

    return setup_flashhead.complete() and FFMPEG.exists() and YUNET.exists()


def _size(folder: Path) -> int:
    return sum(f.stat().st_size for f in folder.rglob("*") if f.is_file() and not f.is_symlink()) if folder.exists() else 0


def _fetch_model(repo: str, rev: str | None, into: Path | None, report) -> None:
    """A model from Hugging Face, resuming what is there, with the percentage reported as it grows."""
    from huggingface_hub import HfApi, constants, snapshot_download

    total = sum(f.size or 0 for f in HfApi().model_info(repo, revision=rev, files_metadata=True).siblings) or 1
    folder = into or Path(constants.HF_HUB_CACHE) / ("models--" + repo.replace("/", "--"))
    done = threading.Event()

    def watch() -> None:
        while not done.wait(1.0):
            report("download", min(99, int(100 * _size(folder) / total)))

    threading.Thread(target=watch, daemon=True).start()
    try:
        snapshot_download(repo, revision=rev, local_dir=str(into) if into else None)
    finally:
        done.set()


def _download(url: str, to: Path) -> None:
    to.parent.mkdir(parents=True, exist_ok=True)
    part = to.with_name(to.name + ".part")
    urllib.request.urlretrieve(url, part)
    part.replace(to)


def _get_minicpm(report) -> None:
    _fetch_model(MINICPM_REPO, MINICPM_REV, MINICPM_DIR, report)


def _get_voice(report) -> None:
    _fetch_model(QWEN_REPO, None, None, report)


def _get_video(report) -> None:
    sys.path.insert(0, str(ML / "realtime"))
    import setup_flashhead

    if not FFMPEG.exists():
        report("download", 0)
        archive = ML / "realtime" / "ffmpeg" / "ffmpeg.zip"
        _download(FFMPEG_URL, archive)
        with zipfile.ZipFile(archive) as z:
            z.extractall(archive.parent)
        archive.unlink()
    if not YUNET.exists():
        _download(YUNET_URL, YUNET)
    if not setup_flashhead.complete():
        setup_flashhead.main(sys.executable, report)


# (key the start screen knows it by, what it is, is it there, get it)
PARTS = [("brain", "MiniCPM-o (about 19 GB)", minicpm_ready, _get_minicpm),
         ("voice", "Qwen3-TTS voice (about 5 GB)", qwen_ready, _get_voice),
         ("video", "video renderer and FFmpeg (about 8 GB)", video_ready, _get_video)]
# What the page shows while the app gets what it is missing: state is wait | download | setup | ok | failed
STATUS = {key: {"state": "wait", "pct": 0} for key, *_ in PARTS}


def missing() -> list[str]:
    return [what for _key, what, ready, _get in PARTS if not ready()]


def download(say=print) -> None:
    for key, what, ready, get in PARTS:
        def report(state, pct=0, key=key):
            STATUS[key].update(state=state, pct=pct)

        try:
            if not ready():
                say(f"== {what} ==")
                get(report)
            report("ok", 100)
        except BaseException as exc:  # shown on the page; the other parts still get their turn
            say(f"[install] {what} failed: {exc}")
            report("failed")


def start_background() -> None:
    """Get whatever is missing while the app runs; STATUS tells the page how each part is getting on."""
    threading.Thread(target=download, daemon=True, name="installer").start()


def main() -> int:
    if "--check" not in sys.argv:
        if "--downloads" not in sys.argv:
            uv = os.environ.get("UV") or shutil.which("uv")  # uv sets UV when it runs this script
            if not uv:
                print("uv was not found: run install.bat, which gets it.")
                return 1
            setup_environments(uv)
            # the downloads need the packages that have just been installed
            python = ML / ".venv" / "Scripts" / "python.exe"
            return subprocess.run([str(python), str(Path(__file__)), "--downloads"]).returncode
        download()
    m = missing()
    print("\nEverything is installed." if not m else "\nStill missing: " + ", ".join(m))
    return 1 if m else 0


if __name__ == "__main__":
    raise SystemExit(main())
