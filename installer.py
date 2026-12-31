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
import tarfile
import threading
import urllib.request
import zipfile
from pathlib import Path

from app import plat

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
_FFMPEG_NAME = "ffmpeg-master-latest-" + ("win64" if plat.WINDOWS else "linux64") + "-gpl"
_FFMPEG_PACK = _FFMPEG_NAME + (".zip" if plat.WINDOWS else ".tar.xz")
FFMPEG = ML / "realtime" / "ffmpeg" / _FFMPEG_NAME / "bin" / plat.exe("ffmpeg")
FFMPEG_URL = "https://github.com/BtbN/FFmpeg-Builds/releases/download/latest/" + _FFMPEG_PACK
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
        python = plat.venv_python(venv)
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


def _unpack(archive: Path, into: Path, flat: bool = False) -> None:
    """A .zip or .tar.* into a folder. `flat`: without the archive's own top folder."""
    if archive.suffix == ".zip":
        with zipfile.ZipFile(archive) as z:
            z.extractall(into)
        return
    with tarfile.open(archive) as t:
        if flat:
            members = []
            for m in t.getmembers():
                m.name = m.name.split("/", 1)[-1] if "/" in m.name else ""
                if m.name:
                    members.append(m)
            t.extractall(into, members=members, filter="tar")
        else:
            t.extractall(into, filter="tar")


def _get_minicpm(report) -> None:
    _fetch_model(MINICPM_REPO, MINICPM_REV, MINICPM_DIR, report)


def voice_ready() -> bool:
    """Speech cloning: Qwen3-TTS, and Whisper to write down what a voice sample says."""
    from app import transcribe

    return qwen_ready() and transcribe.ready()


def _get_voice(report) -> None:
    from app import transcribe

    both = not qwen_ready()  # one bar for the two: Qwen is most of it
    if both:
        _fetch_model(QWEN_REPO, None, None, lambda state, pct=0: report(state, int(pct * 0.85)))
    if not transcribe.ready():
        transcribe.download(lambda state, pct=0: report(state, 85 + int(pct * 0.14) if both else pct))


def _get_video(report) -> None:
    sys.path.insert(0, str(ML / "realtime"))
    import setup_flashhead

    if not FFMPEG.exists():
        report("download", 0)
        archive = ML / "realtime" / "ffmpeg" / _FFMPEG_PACK
        _download(FFMPEG_URL, archive)
        _unpack(archive, archive.parent)
        archive.unlink()
    if not YUNET.exists():
        _download(YUNET_URL, YUNET)
    if not setup_flashhead.complete():
        setup_flashhead.main(sys.executable, report)


# Gemma 4 26B and Parakeet: Max Quality on a 32 GB card, and all that a new install on one downloads to think and hear with
GEMMA_DIR = ML / "gemma"
GEMMA_REPO, GEMMA_REV = "google/gemma-4-26B-A4B-it-qat-q4_0-gguf", "d1c082be9cf3c8a514acf63b8761f4b41935842e"
PARAKEET_REPO, PARAKEET_REV = "istupakov/parakeet-tdt-0.6b-v2-onnx", "13288b36e8b7a7e90d46f10cae60d9c5ec7b1d45"
LLAMA_URL = "https://github.com/ggml-org/llama.cpp/releases/download/b13815/"
LLAMA_PACKS = (("llama-b13815-bin-win-cuda-13.5-x64.zip", "cudart-llama-bin-win-cuda-13.5-x64.zip") if plat.WINDOWS else
               ("llama-b13815-bin-ubuntu-cuda-13.5-x64.tar.gz", "cudart-llama-b13815-bin-ubuntu-cuda-13.5-x64.tar.gz"))
GEMMA_BYTES = 17_000_000_000  # about what it all comes to, for the percentage


def gemma_ready() -> bool:
    from app import hardware

    return hardware.gemma_ready()


def _get_gemma(report) -> None:
    from huggingface_hub import snapshot_download

    done = threading.Event()

    def watch() -> None:
        while not done.wait(1.0):
            report("download", min(99, int(100 * _size(GEMMA_DIR) / GEMMA_BYTES)))

    threading.Thread(target=watch, daemon=True).start()
    try:
        llama = GEMMA_DIR / "llama"
        if not (llama / plat.exe("llama-server")).exists():
            for name in LLAMA_PACKS[::-1]:  # the program itself last: it is what says this step is done
                _download(LLAMA_URL + name, GEMMA_DIR / name)
                _unpack(GEMMA_DIR / name, llama, flat=not plat.WINDOWS)
                (GEMMA_DIR / name).unlink()
        if not plat.WINDOWS:  # not on every Linux, and PyTorch brings one: llama.cpp finds it beside itself
            for lib in (ML / ".venv" / "lib").glob("python*/site-packages/torch/lib/libgomp.so.1"):
                shutil.copy2(lib, llama / "libgomp.so.1")
        snapshot_download(PARAKEET_REPO, revision=PARAKEET_REV, local_dir=str(GEMMA_DIR / "asr"),
                          allow_patterns=["config.json", "vocab.txt", "encoder-model.int8.onnx", "decoder_joint-model.int8.onnx"])
        snapshot_download(GEMMA_REPO, revision=GEMMA_REV, local_dir=str(GEMMA_DIR / "model"), allow_patterns=["*.gguf"])
    finally:
        done.set()


def _wants_gemma() -> bool:
    """Is Gemma the brain this PC is starting with? (With nothing said about bits, as install.bat runs: a 32 GB card with no MiniCPM yet.)"""
    from app import hardware

    bits = os.environ.get("AVATAR_MINICPM_BITS")
    return hardware.card32() and (bits == "16" or not bits and not minicpm_ready())


def brain_ready() -> bool:
    return gemma_ready() if _wants_gemma() else minicpm_ready()


def _get_brain(report) -> None:
    (_get_gemma if _wants_gemma() else _get_minicpm)(report)


# The other brain, fetched only when the person says yes to the Max button
EXTRA = {"which": "", "state": "", "pct": 0}


def fetch_extra(which: str, then) -> None:
    """Get "gemma" or "minicpm" while the app carries on; `then()` is called when it is all there."""
    if EXTRA["state"] == "download":
        return
    EXTRA.update(which=which, state="download", pct=0)

    def report(state, pct=0):
        if state == "download":
            EXTRA["pct"] = pct

    def run() -> None:
        try:
            (_get_gemma if which == "gemma" else _get_minicpm)(report)
            then()
            EXTRA["state"] = "ok"
        except BaseException as exc:
            print(f"[install] {which} failed: {exc}")
            EXTRA["state"] = "failed"

    threading.Thread(target=run, daemon=True, name="installer-extra").start()


# (key the start screen knows it by, what it is, is it there, get it)
PARTS = [("brain", "the chat model (Gemma about 16 GB, or MiniCPM-o about 19 GB)", brain_ready, _get_brain),
         ("voice", "speech cloning: Qwen3-TTS and Whisper (about 6 GB)", voice_ready, _get_voice),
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
            python = plat.venv_python(ML / ".venv")
            return subprocess.run([str(python), str(Path(__file__)), "--downloads"]).returncode
        download()
    m = missing()
    print("\nEverything is installed." if not m else "\nStill missing: " + ", ".join(m))
    return 1 if m else 0


if __name__ == "__main__":
    raise SystemExit(main())
