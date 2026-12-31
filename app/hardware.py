"""The graphics card's memory. MiniCPM, the voice and the face share one card; a 32 GB card holds them at any of 16, 8 or 4-bit."""
from __future__ import annotations

from pathlib import Path

from app import plat

import os
import subprocess
from functools import lru_cache


@lru_cache(maxsize=1)
def vram_gb() -> float:
    """Total memory of the first NVIDIA GPU in GB (0 when there is none). AVATAR_VRAM_GB pretends to be another card, to test one."""
    forced = os.environ.get("AVATAR_VRAM_GB", "").strip()
    if forced:
        try:
            return float(forced)
        except ValueError:
            pass
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=10).stdout
        return max(float(line) for line in out.split() if line.strip().replace(".", "").isdigit()) / 1024
    except Exception:
        return 0.0


# MiniCPM's bits by card size; a card reports a little under its nominal size, hence the slack
ONLY_4BIT_BELOW_GB = 22  # 16 GB cards
FULL_FROM_GB = 30  # 32 GB cards and up; a 24 GB card drops one step


def minicpm_bits(asked: str) -> str:
    """What MiniCPM is loaded in. `asked`: "8" (normal) or "16" (Max Quality) is the step for a 32 GB card; smaller cards are lowered."""
    gb = vram_gb()
    if 0 < gb < ONLY_4BIT_BELOW_GB:
        return "4"
    if 0 < gb < FULL_FROM_GB:
        return {"16": "8", "8": "4"}.get(asked, asked)
    return asked

GEMMA = Path(__file__).resolve().parent.parent / "ml" / "gemma"
_MAX = Path(__file__).resolve().parent.parent / "data" / "max_mode"  # "on" or "off": how Max was left


def save_max(on: bool) -> None:
    try:
        _MAX.parent.mkdir(parents=True, exist_ok=True)
        _MAX.write_text("on" if on else "off", encoding="utf-8")
    except OSError:  # not remembering it is no reason to fail
        pass


def card32() -> bool:
    """A 32 GB card: the one kind whose Max Quality is Gemma 4 26B, and which gets Gemma first."""
    return vram_gb() >= FULL_FROM_GB


def gemma_ready() -> bool:
    needs = ("llama/" + plat.exe("llama-server"), "model/gemma-4-26B_q4_0-it.gguf", "model/gemma-4-26B-it-mmproj.gguf", "asr/encoder-model.int8.onnx",
             "asr/decoder_joint-model.int8.onnx", "asr/vocab.txt", "asr/config.json")
    return all((GEMMA / n).exists() for n in needs)


def startup_bits(asked: str) -> str:
    """What to ask for at this start. A plain start ("8") comes back the way Max was left, and on a 32 GB card a new install starts on Max,
    so that Gemma is all it has to download. Asking for Max is remembered; 4 is 4."""
    if asked == "4":
        return asked
    try:
        left = _MAX.read_text(encoding="utf-8").strip()
    except OSError:
        left = ""
    if asked == "16":
        save_max(True)
    wanted = asked == "16" or left == "on"
    if not card32():
        return "16" if wanted else asked
    import installer

    fresh = not installer.minicpm_ready()
    if (wanted or not left and fresh) and (gemma_ready() or fresh):
        return "16"
    return "8"  # without Gemma, the MiniCPM that is already here: the Max button offers to get Gemma


def use_gemma(bits: str) -> bool:
    """Max Quality on a 32 GB card is Gemma 4 26B (ml/gemma), when its files are there."""
    return bits == "16" and card32() and gemma_ready()
