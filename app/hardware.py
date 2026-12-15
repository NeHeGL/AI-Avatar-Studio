"""The graphics card's memory. MiniCPM, the voice and the face share one card; a 32 GB card holds them at any of 16, 8 or 4-bit."""
from __future__ import annotations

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
ONLY_4BIT_BELOW_GB = 22  # 16 and 20 GB cards
NO_16BIT_BELOW_GB = 30  # 24 GB cards


def minicpm_bits(asked: str) -> str:
    """What MiniCPM is loaded in: what the launcher asked for, lowered if this card cannot hold it."""
    gb = vram_gb()
    if 0 < gb < ONLY_4BIT_BELOW_GB:
        return "4"
    if 0 < gb < NO_16BIT_BELOW_GB and asked == "16":
        return "8"
    return asked
