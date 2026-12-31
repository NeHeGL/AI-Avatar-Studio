"""What differs between Windows and Linux. Standard library only: the installer uses it before anything is installed."""
from __future__ import annotations

import os
import signal
import subprocess
from pathlib import Path

WINDOWS = os.name == "nt"
NO_WINDOW = 0x08000000 if WINDOWS else 0  # CREATE_NO_WINDOW: a helper gets no console window of its own


def venv_python(venv: Path) -> Path:
    return venv / ("Scripts/python.exe" if WINDOWS else "bin/python")


def exe(name: str) -> str:
    return name + ".exe" if WINDOWS else name


def _with_parent() -> None:  # Linux: in the child, before it starts: it is killed when the program that started it ends
    import ctypes

    ctypes.CDLL(None).prctl(1, signal.SIGKILL)  # 1: PR_SET_PDEATHSIG


def helper_options() -> dict:
    """Options for subprocess.Popen for a helper that must not outlive the app (on Windows start_all.py's job object sees to that)."""
    if WINDOWS:
        return {"creationflags": NO_WINDOW}
    return {"start_new_session": True, "preexec_fn": _with_parent}


def kill_tree(p: subprocess.Popen) -> None:
    if WINDOWS:
        subprocess.run(["taskkill", "/F", "/T", "/PID", str(p.pid)], capture_output=True)
        return
    try:
        os.killpg(p.pid, signal.SIGKILL)
    except OSError:
        pass
