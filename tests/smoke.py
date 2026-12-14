"""Does it start and answer? One real chat turn through the running app, or through one this starts (and stops again).

  ml\\.venv\\Scripts\\python.exe tests\\smoke.py [avatar]

Passes when every model reports ready and a typed question comes back as speech with a talking video. Takes a minute or two from cold.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
APP = "http://127.0.0.1:8765"


def call(path: str, body: dict | None = None, post: bool = False, timeout: float = 180) -> bytes:
    data = json.dumps(body).encode() if body is not None else (b"" if post else None)
    req = urllib.request.Request(APP + path, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def up() -> bool:
    try:
        call("/api/chat/ready", timeout=3)
        return True
    except OSError:
        return False


def wait(what: str, check, seconds: float):
    end = time.time() + seconds
    while time.time() < end:
        got = check()
        if got:
            return got
        time.sleep(2)
    raise SystemExit(f"FAIL: {what} after {seconds:.0f}s. Logs: data/_server.log and data/tmp_render/")


def avatar() -> str:
    if len(sys.argv) > 1:
        return sys.argv[1]
    for d in sorted((ROOT / "data" / "profiles").iterdir()):
        if (d / "cache" / "face" / "source.jpg").exists() and (d / "voice").is_dir() and any((d / "voice").iterdir()):
            return d.name
    raise SystemExit("FAIL: no avatar with both a photo and a voice to test with")


def main() -> int:
    started = None
    t0 = time.time()
    if not up():
        env = dict(os.environ, AVATAR_WINDOW="none", AVATAR_MINICPM_BITS=os.environ.get("AVATAR_MINICPM_BITS", "8"), AVATAR_FACE_BITS="4",
                   AVATAR_NO_BROWSER="1")
        started = subprocess.Popen([str(ROOT / "ml" / ".venv" / "Scripts" / "python.exe"), "start_all.py"], cwd=ROOT, env=env,
                                   stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT)
    try:
        wait("the app did not answer", up, 90)
        call("/api/chat/warmup", post=True)
        wait("the models were not ready", lambda: json.loads(call("/api/chat/ready"))["all"], 240)
        name = avatar()
        session = json.loads(call("/api/chat/start", {"canonical_name": name}))
        if session.get("status") != "ok":
            raise SystemExit(f"FAIL: chat did not start: {session.get('message')}")
        asked = time.time()
        reply = call("/api/chat/turn", {"canonical_name": name, "token": session["token"], "text": "What is seventeen plus five?"})
        events = [json.loads(line) for line in reply.decode().splitlines() if line.strip()]
        said = [e for e in events if e["type"] == "say"]
        errors = [e.get("message") for e in events if e["type"] == "error"]
        if errors or not said:
            raise SystemExit(f"FAIL: no reply ({errors})")
        if not all(len(e["audio"]) > 1000 for e in said):
            raise SystemExit("FAIL: a sentence came without speech")
        if not all(e["video_url"] for e in said):
            raise SystemExit("FAIL: a sentence came without its video")
        print(f"PASS: {name} answered in {time.time() - asked:.1f}s ({time.time() - t0:.0f}s in all): " + " ".join(e["text"] for e in said))
        return 0
    finally:
        if started:
            subprocess.run(["taskkill", "/F", "/T", "/PID", str(started.pid)], capture_output=True)


if __name__ == "__main__":
    raise SystemExit(main())
