"""The graphics card's memory. MiniCPM, the voice and the face share one card; a 32 GB card holds them at any of 16, 8 or 4-bit."""
from __future__ import annotations

import subprocess
from functools import lru_cache


@lru_cache(maxsize=1)
def vram_gb() -> float:
    """Total memory of the first NVIDIA GPU in GB (0 when there is none)."""
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=10).stdout
        return max(float(line) for line in out.split() if line.strip().replace(".", "").isdigit()) / 1024
    except Exception:
        return 0.0
