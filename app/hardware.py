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
