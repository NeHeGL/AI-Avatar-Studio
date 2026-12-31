"""Start AI Avatar Studio as ONE thing.

The studio is four programs. MiniCPM and the voice have their own Python environments (their libraries clash), so they are separate
processes:
  - the app            http://localhost:8765  (this process: pages, chat)
  - MiniCPM            port 8773  (hears, sees and writes the replies)
  - the voice          port 8774  (Qwen3-TTS)
  - the video renderer port 8771  (talking video of each spoken sentence)

This launcher runs the app in its own window, starts the others hidden (their output goes to data/tmp_render/*.log), restarts one that
crashes, and closes everything together when this process ends (a Windows "job object" ties them to it).
"""
from __future__ import annotations

import ctypes
import os
import subprocess
import sys
import threading
import time
from ctypes import wintypes
from pathlib import Path

ROOT = Path(__file__).resolve().parent
os.chdir(ROOT)
# Logs are UTF-8. Left alone, Windows writes them in its old character set, and printing what was heard or said then fails on any
# letter outside it (another language, an emoji), which loses the reply.
os.environ["PYTHONIOENCODING"] = "utf-8:replace"  # for the services started below
# The face model is compiled once (minutes the first time, seconds after). Keep that work in the project, not in the system Temp folder,
# which clean-up tools empty; an emptied cache means another multi-minute start.
for _var, _sub in (("TORCHINDUCTOR_CACHE_DIR", "inductor"), ("TRITON_CACHE_DIR", "triton")):
    os.environ.setdefault(_var, str(ROOT / "data" / "cache" / _sub))
for stream in (sys.stdout, sys.stderr):
    if stream is not None:
        stream.reconfigure(encoding="utf-8", errors="replace")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import installer  # noqa: E402
from app import plat  # noqa: E402

ML = ROOT / "ml"
LOGS = ROOT / "data" / "tmp_render"
def _when(ready: bool, folder: Path) -> Path:
    """A service is started once its model is completely there (half a model would only make it crash)."""
    return folder / ("server.py" if ready else "_model_not_downloaded_yet")


def _video_files() -> Path:
    """The same for the video renderer, which needs its code, its weights and FFmpeg."""
    return ML / "realtime" / ("flashhead_render_server.py" if installer.video_ready() else "_video_not_downloaded_yet")


# (name, program, arguments, log file, file that must exist). MiniCPM and the voice have their own Python environments (ml/*/.venv).
MINICPM = ROOT / "ml" / "minicpm"
VOICE = ROOT / "ml" / "voice"
CHILDREN = [
    # the chat brain: MiniCPM, or Gemma for Max Quality on a 32 GB card (asked afresh at every start, so the Max button can change it)
    ("minicpm", lambda: Path(sys.executable) if _gemma() else plat.venv_python(MINICPM / ".venv"),
     lambda: [ROOT / "ml" / "gemma" / "server.py"] if _gemma() else [MINICPM / "server.py"], "minicpm.out.log",
     lambda: ROOT / "ml" / "gemma" if _gemma() else _when(installer.minicpm_ready(), MINICPM)),
    ("voice", plat.venv_python(VOICE / ".venv"), [VOICE / "server.py"], "voice.out.log", lambda: _when(installer.qwen_ready(), VOICE)),
    ("video renderer", Path(sys.executable), [ROOT / "ml" / "realtime" / "flashhead_render_server.py"], "flashhead.out.log", _video_files),
]

# ---- a Windows job object: when this process ends for any reason, everything in the job is closed too ----


class _IO(ctypes.Structure):
    _fields_ = [(n, ctypes.c_ulonglong) for n in ("r", "w", "o", "rb", "wb", "ob")]


class _BASIC(ctypes.Structure):
    _fields_ = [
        ("PerProcessUserTimeLimit", ctypes.c_int64), ("PerJobUserTimeLimit", ctypes.c_int64), ("LimitFlags", wintypes.DWORD),
        ("MinimumWorkingSetSize", ctypes.c_size_t), ("MaximumWorkingSetSize", ctypes.c_size_t), ("ActiveProcessLimit", wintypes.DWORD),
        ("Affinity", ctypes.c_size_t), ("PriorityClass", wintypes.DWORD), ("SchedulingClass", wintypes.DWORD),
    ]


class _EXT(ctypes.Structure):
    _fields_ = [("Basic", _BASIC), ("Io", _IO), ("ProcessMemoryLimit", ctypes.c_size_t), ("JobMemoryLimit", ctypes.c_size_t),
                ("PeakProcessMemoryUsed", ctypes.c_size_t), ("PeakJobMemoryUsed", ctypes.c_size_t)]


def _make_job():
    if os.name != "nt":
        return None
    k32 = ctypes.windll.kernel32
    k32.CreateJobObjectW.restype = wintypes.HANDLE
    k32.GetCurrentProcess.restype = wintypes.HANDLE
    job = k32.CreateJobObjectW(None, None)
    info = _EXT()
    info.Basic.LimitFlags = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
    # To test a PC with little RAM on a bigger one: AVATAR_RAM_CAP_GB=10 lets the app and its helpers use 10 GB of RAM together, and an
    # allocation past that fails. Windows also counts graphics memory the programs use as theirs, so the card's size is added on top.
    cap = os.environ.get("AVATAR_RAM_CAP_GB", "").strip()
    if cap:
        from app import hardware

        info.Basic.LimitFlags |= 0x200  # JOB_OBJECT_LIMIT_JOB_MEMORY
        info.JobMemoryLimit = int((float(cap) + hardware.vram_gb()) * 2**30)
    k32.SetInformationJobObject(wintypes.HANDLE(job), 9, ctypes.byref(info), ctypes.sizeof(info))
    if cap:  # the app itself (this process) counts too
        k32.AssignProcessToJobObject(wintypes.HANDLE(job), k32.GetCurrentProcess())
        print(f"RAM cap: {cap} GB for the app and its helpers (plus {hardware.vram_gb():.0f} GB of graphics memory)")
    return job


JOB = _make_job()
_procs: dict[str, subprocess.Popen] = {}
_stop = threading.Event()


def _gemma() -> bool:
    from app import hardware

    return hardware.use_gemma(os.environ.get("AVATAR_MINICPM_BITS") or "8")


def _start(name: str, exe: Path, args, log: str, needs, quiet: bool = False) -> subprocess.Popen | None:
    exe = exe() if callable(exe) else exe
    args = args() if callable(args) else args
    needs = needs() if callable(needs) else needs
    if not exe.exists() or not needs.exists():
        if quiet:
            return None
        print(f"[{name}] not found ({exe if not exe.exists() else needs}); skipping" + "  -> run install.bat")
        return None
    LOGS.mkdir(parents=True, exist_ok=True)
    out = open(LOGS / log, "ab", buffering=0)
    out.write(f"\n=== {time.strftime('%H:%M:%S')} starting {name} ===\n".encode())
    # The model services work from what is already on this PC: no update checks or usage reports while you talk.
    env = dict(os.environ, HF_HUB_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1", GRADIO_ANALYTICS_ENABLED="False")
    p = subprocess.Popen([str(exe), *map(str, args)], cwd=str(ROOT), env=env, stdout=out, stderr=subprocess.STDOUT, **plat.helper_options())
    if JOB:
        ctypes.windll.kernel32.AssignProcessToJobObject(JOB, wintypes.HANDLE(int(p._handle)))
    print(f"[{name}] started (pid {p.pid}), log: data/tmp_render/{log}")
    return p


def _watch() -> None:
    """Restart a child that has died (at most 6 times in 10 minutes, so a broken one does not spin)."""
    history: dict[str, list[float]] = {c[0]: [] for c in CHILDREN}
    while not _stop.wait(5.0):
        for name, exe, script, log, needs in CHILDREN:
            p = _procs.get(name)
            if p is None:  # was not installed at launch: start it as soon as the installer has put it in place
                _procs[name] = _start(name, exe, script, log, needs, quiet=True)
                continue
            if p.poll() is not None:
                now = time.time()
                history[name] = [t for t in history[name] if now - t < 600]
                if p.returncode != 3:  # 3: it was asked to restart (the Max button), which is not a fault
                    if len(history[name]) >= 6:
                        continue
                    history[name].append(now)
                print(f"[{name}] stopped (exit {p.returncode}); restarting")
                _procs[name] = _start(name, exe, script, log, needs)


def _shutdown() -> None:
    _stop.set()
    for p in _procs.values():
        if p is not None and p.poll() is None:
            plat.kill_tree(p)


def _clear_temp_renders() -> None:
    """Start clean: drop last session's temp renders/logs and old reply videos so no stale video can be shown."""
    import shutil

    if LOGS.exists():
        for f in LOGS.iterdir():
            try:
                shutil.rmtree(f) if f.is_dir() else f.unlink()
            except OSError:
                pass
    for f in (ROOT / "data" / "profiles").glob("*/cache/talk/reply_*.mp4"):
        f.unlink(missing_ok=True)


if __name__ == "__main__":
    if not plat.WINDOWS:  # closing the terminal or a plain kill ends the helpers too
        import signal

        for s in (signal.SIGTERM, signal.SIGHUP):
            signal.signal(s, lambda *_: sys.exit(0))
    _clear_temp_renders()
    from app import hardware

    asked = hardware.startup_bits(os.environ.get("AVATAR_MINICPM_BITS") or "8")
    bits = hardware.minicpm_bits(asked)
    os.environ["AVATAR_MINICPM_BITS"] = bits  # the services started below take it from here
    if bits != asked:
        print(f"{hardware.vram_gb():.0f} GB graphics card: MiniCPM is loaded in {bits}-bit so that everything fits")
    print("AI Avatar Studio: starting the live face and the video renderer in the background...")
    for name, exe, script, log, needs in CHILDREN:
        _procs[name] = _start(name, exe, script, log, needs)
    threading.Thread(target=_watch, daemon=True).start()
    installer.start_background()  # anything not installed yet (chat brain, video renderer) is fetched now, in the background
    try:
        from app.main import run

        run(open_browser=not os.environ.get("AVATAR_NO_BROWSER"))  # tests/smoke.py asks for no window
    except KeyboardInterrupt:
        pass
    except Exception as exc:
        print(f"\nFailed to start AI Avatar Studio:\n  {exc}\n")
        input("Press Enter to close...")
        raise SystemExit(1) from exc
    finally:
        _shutdown()
