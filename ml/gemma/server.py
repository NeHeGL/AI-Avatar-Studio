"""Gemma 4 26B for Max Quality on 32 GB cards, behind the same address and requests as ml/minicpm/server.py, so the app need not care
which one it is talking to. llama.cpp runs Gemma (it sees and writes; this build cannot hear), and Parakeet turns speech into text on the
processor.

  GET  /health, /v1/models    200 once both are ready
  POST /hear                  {"audio": base64 WAV} -> {"text": the words said in it}
  POST /v1/chat/completions   OpenAI-style, always streamed; an extra "image" (data URL) is what the camera shows right now
  POST /drop                  {"id": ...} stop writing that reply
  POST /quit                  stop (start_all.py then starts whichever brain the app now wants)
"""
from __future__ import annotations

import base64
import io
import json
import os
import secrets
import subprocess
import sys
import threading
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from app import plat  # noqa: E402

HERE = Path(__file__).resolve().parent
PORT = int(os.environ.get("AVATAR_MINICPM_PORT") or 8773)
ENGINE_PORT = int(os.environ.get("AVATAR_GEMMA_PORT") or 8775)
CTX = int(os.environ.get("AVATAR_LLM_CTX", "4096"))
_KEY = secrets.token_hex(16)  # the engine answers only this program: a web page open in a browser cannot use it

_engine: subprocess.Popen | None = None
_ears = None
_ready = threading.Event()
_ear_lock = threading.Lock()
_dropped: dict[str, float] = {}


def _log(*a) -> None:
    print("[gemma]", *a, flush=True)


def _engine_env() -> dict:
    """On Linux llama.cpp's own libraries (and CUDA's) sit beside it and have to be pointed at."""
    llama = str(HERE / "llama")
    return dict(os.environ) if plat.WINDOWS else dict(os.environ, LD_LIBRARY_PATH=llama + os.pathsep + os.environ.get("LD_LIBRARY_PATH", ""))


def _load() -> None:
    global _engine, _ears
    import onnx_asr

    t = time.time()
    _ears = onnx_asr.load_model("nemo-parakeet-tdt-0.6b-v2", path=HERE / "asr", quantization="int8", providers=["CPUExecutionProvider"])
    import numpy as np
    import soundfile as sf

    quiet = io.BytesIO()
    sf.write(quiet, np.zeros(16000, dtype=np.float32), 16000, format="WAV")
    _hear(base64.b64encode(quiet.getvalue()).decode())  # the first use of all this is slow: get it over with now
    _engine = subprocess.Popen(
        [str(HERE / "llama" / plat.exe("llama-server")), "-m", str(HERE / "model" / "gemma-4-26B_q4_0-it.gguf"),
         "--mmproj", str(HERE / "model" / "gemma-4-26B-it-mmproj.gguf"), "--host", "127.0.0.1", "--port", str(ENGINE_PORT),
         "--api-key", _KEY, "-ngl", "99", "-c", str(CTX), "-np", "1", "--reasoning", "off", "--cache-ram", "0"],
        env=_engine_env(), **plat.helper_options())
    while _engine.poll() is None:
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{ENGINE_PORT}/health", timeout=2).close()
            break
        except OSError:
            time.sleep(1.0)
    if _engine.poll() is not None:
        _log("llama.cpp stopped while loading")
        os._exit(1)
    _ready.set()
    _log(f"ready in {time.time() - t:.0f}s")
    _engine.wait()
    _log("llama.cpp stopped")
    os._exit(1)  # start_all.py starts it all again


def _hear(audio: str) -> str:
    import librosa

    x = librosa.load(io.BytesIO(base64.b64decode(audio)), sr=16000, mono=True)[0]
    t = time.time()
    with _ear_lock:
        said = _ears.recognize(x, sample_rate=16000)
    _log(f"heard {len(x) / 16000:.1f}s of audio in {time.time() - t:.2f}s")
    return said.strip()


def _ask(data: dict):
    """The request to llama.cpp, with the camera picture put into the last thing the person said."""
    messages = list(data["messages"])
    if data.get("image") and messages and messages[-1]["role"] == "user":
        messages[-1] = {"role": "user", "content": [{"type": "text", "text": messages[-1]["content"]},
                                                    {"type": "image_url", "image_url": {"url": data["image"]}}]}
    body = {"messages": messages, "stream": True, "temperature": data.get("temperature", 0.7), "max_tokens": data.get("max_tokens", 280)}
    return urllib.request.urlopen(urllib.request.Request(
        f"http://127.0.0.1:{ENGINE_PORT}/v1/chat/completions", json.dumps(body).encode(),
        {"Content-Type": "application/json", "Authorization": f"Bearer {_KEY}"}), timeout=300)


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a) -> None:  # one line per reply is logged; the request log is noise
        pass

    def _send(self, code: int, kind: str, body: bytes) -> None:
        self.send_response(code)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        if self.path not in ("/health", "/v1/models"):
            return self._send(404, "text/plain", b"not found")
        self._send(200 if _ready.is_set() else 503, "application/json", b'{"data": [{"id": "gemma"}]}')

    def do_POST(self) -> None:
        # a web page open in a browser must not be able to use this: only plain JSON from this PC's own programs
        if self.headers.get("Origin") or self.headers.get("Content-Type") != "application/json":
            return self._send(403, "text/plain", b"refused")
        if not _ready.is_set():
            return self._send(503, "text/plain", b"still loading")
        try:
            data = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
            if self.path == "/hear":
                return self._send(200, "application/json", json.dumps({"text": _hear(data["audio"])}).encode())
            if self.path == "/quit":
                self._send(200, "application/json", b"{}")
                if _engine is not None:
                    _engine.kill()
                threading.Timer(0.3, os._exit, (3,)).start()
                return None
            if self.path == "/drop":
                _dropped[data["id"]] = time.time()
                for old in list(_dropped)[:-50]:
                    _dropped.pop(old, None)
                return self._send(200, "application/json", b"{}")
            if self.path == "/v1/chat/completions":
                return self._relay(data)
            self._send(404, "text/plain", b"not found")
        except Exception as exc:
            _log("ERROR", repr(exc))
            self._send(500, "text/plain", repr(exc).encode())

    def _relay(self, data: dict) -> None:
        rid, t, pieces = data.get("id", ""), time.time(), 0
        if rid and rid in _dropped:
            return self._send(200, "text/event-stream", b"data: [DONE]\n\n")
        try:
            upstream = _ask(data)
        except urllib.error.HTTPError as exc:  # the app looks for "context" to say the chat has grown too long
            return self._send(exc.code, "text/plain", exc.read())
        with upstream:  # closing it makes llama.cpp stop writing
            try:
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                for line in upstream:
                    if rid and rid in _dropped:
                        self.wfile.write(b"data: [DONE]\n\n")
                        break
                    if line.startswith(b"data:"):
                        pieces += 1
                        self.wfile.write(line.strip() + b"\n\n")
                        self.wfile.flush()
            except OSError:  # the app hung up: you said something newer
                pass
        _log(f"reply written in {time.time() - t:.1f}s")


if __name__ == "__main__":
    server = ThreadingHTTPServer(("127.0.0.1", PORT), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    _load()
