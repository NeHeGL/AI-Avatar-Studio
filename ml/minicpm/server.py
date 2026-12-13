"""The MiniCPM-o 4.5 engine: one model that hears you, writes the replies and speaks them in the person's voice.

It runs in its own Python environment (ml/minicpm/.venv) and answers on this PC only:
  GET  /health, /v1/models    200 once the model is loaded
  POST /v1/chat/completions   the reply text, in the same streaming form as the other chat brain; "image" (data URL) lets it look
  POST /hear                  {"audio": base64 WAV} -> {"text": the words said in it}
  POST /speak                 {"text": ..., "ref": path of the voice recording} -> WAV of that text in that voice
"""
from __future__ import annotations

import base64
import io
import json
import os
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HERE = Path(__file__).resolve().parent
# MiniCPM's own voice is only loaded when it is asked for: the app normally speaks with Qwen3-TTS, and needs the memory for it
SPEAKS = os.environ.get("AVATAR_MINICPM_VOICE", "").strip().lower() == "minicpm"
# 8 or 4: compress the language model as it loads, to take less graphics memory (16, the default: as downloaded)
BITS = int(os.environ.get("AVATAR_MINICPM_BITS") or 16)
# OpenBMB's own 4-bit download (openbmb/MiniCPM-o-4_5-GPTQ), used for 4-bit when it is there
READY_4BIT = HERE / "model-4bit"
PORT = int(os.environ.get("AVATAR_MINICPM_PORT", "8773"))
SPEAK_AS = "Say exactly what you are asked to say. Add nothing."
HEAR_AS = "Write down exactly what is said in this audio, in the language spoken. Output only those words."

_lock = threading.Lock()  # one model: it writes or speaks, never both at once
_model = None
_refs: dict[tuple[str, float], object] = {}


def _log(*a) -> None:
    print("[minicpm]", *a, flush=True)


def _load() -> None:
    global _model
    import numpy as np
    import torch
    from transformers import AutoModel

    t = time.time()
    how, folder = {}, HERE / "model"
    if BITS == 4 and (READY_4BIT / "config.json").exists():
        how, folder = {"device_map": "cuda:0"}, READY_4BIT  # already compressed: its config says how to load it
    elif BITS in (4, 8):
        from transformers import BitsAndBytesConfig

        # only the language model is compressed: the parts that hear, see and speak are small and lose more by it
        keep = ["vpm", "resampler", "apm", "audio_projection_layer", "audio_avg_pooler", "tts", "lm_head"]
        how = {"device_map": "cuda:0", "quantization_config": BitsAndBytesConfig(
            load_in_4bit=BITS == 4, load_in_8bit=BITS == 8, llm_int8_skip_modules=keep,
            bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16)}
    model = AutoModel.from_pretrained(str(folder), trust_remote_code=True, attn_implementation="sdpa",
                                      torch_dtype=torch.bfloat16, init_vision=True, init_audio=True, init_tts=SPEAKS, **how).eval()
    if not how:
        model = model.cuda()
    if SPEAKS:
        model.init_tts()
    # the first reply after loading takes many times longer than the rest: do that one now, before anyone is waiting
    model.chat(msgs=[{"role": "user", "content": ["Say hello."]}], max_new_tokens=8, enable_thinking=False, generate_audio=False)
    if SPEAKS:
        # the same for the first sentence spoken (14 s cold, 2 s after): one throwaway word, copying a second of hiss
        hiss = np.random.default_rng(0).standard_normal(16000).astype(np.float32) * 0.01
        fd, out = tempfile.mkstemp(suffix=".wav")
        os.close(fd)
        model.chat(msgs=[{"role": "system", "content": ["Clone the voice in the provided audio prompt.", hiss, SPEAK_AS]},
                         {"role": "user", "content": ["Say this: Hello."]}], do_sample=False, max_new_tokens=24, use_tts_template=True,
                   enable_thinking=False, generate_audio=True, output_audio_path=out)
        os.unlink(out)
    _model = model
    _log(f"ready in {time.time() - t:.0f}s, {BITS}-bit from {folder.name}, graphics memory {torch.cuda.memory_allocated() / 2**30:.1f} GB")


def _free() -> None:
    """Hand scratch memory back to the card: the face renderer needs it, and a full card slows everything many times over."""
    import torch

    torch.cuda.empty_cache()


def _write(messages: list[dict], temperature: float, max_tokens: int, image: str | None = None) -> str:
    msgs = [{"role": m["role"], "content": [m["content"]]} for m in messages]
    if image and msgs[-1]["role"] == "user":  # what the camera shows goes with the newest message
        from PIL import Image

        msgs[-1]["content"].insert(0, Image.open(io.BytesIO(base64.b64decode(image.split(",", 1)[-1]))).convert("RGB"))
    with _lock:
        t = time.time()
        said = _model.chat(msgs=msgs, do_sample=True, temperature=temperature, max_new_tokens=max_tokens,
                           enable_thinking=False, use_tts_template=False, generate_audio=False, max_slice_nums=1)
        _free()
    _log(f"reply written in {time.time() - t:.1f}s")
    return said if isinstance(said, str) else "".join(said)


def _hear(audio: str) -> str:
    import librosa

    x = librosa.load(io.BytesIO(base64.b64decode(audio)), sr=16000, mono=True)[0]
    with _lock:
        t = time.time()
        said = _model.chat(msgs=[{"role": "user", "content": [x, HEAR_AS]}], do_sample=False, max_new_tokens=200,
                           enable_thinking=False, use_tts_template=False, generate_audio=False)
        _free()
    said = (said if isinstance(said, str) else "".join(said)).replace("<unk>", "").strip()  # silence and noise come back as <unk>
    _log(f"heard {len(x) / 16000:.1f}s of audio in {time.time() - t:.1f}s")
    return said


def _ref_audio(path: str):
    import librosa

    key = (path, os.path.getmtime(path))
    if key not in _refs:
        _refs.clear()
        _refs[key] = librosa.load(path, sr=16000, mono=True)[0]
    return _refs[key]


def _speak(text: str, ref: str) -> bytes:
    system = {"role": "system", "content": ["Clone the voice in the provided audio prompt.", _ref_audio(ref), SPEAK_AS]}
    words = len(text.split())
    fd, out = tempfile.mkstemp(suffix=".wav")
    os.close(fd)
    try:
        with _lock:
            t = time.time()
            # the sound maker keeps the first voice it was ever given (the warm-up's hiss, or the last person): make it listen again
            _model.tts.audio_tokenizer.cache = None
            _model.chat(msgs=[system, {"role": "user", "content": [f"Say this: {text}"]}], do_sample=False,
                        max_new_tokens=min(200, 20 + 4 * words), use_tts_template=True, enable_thinking=False,
                        generate_audio=True, output_audio_path=out)
            _free()
        _log(f"spoke {words} words in {time.time() - t:.1f}s")
        return Path(out).read_bytes()
    finally:
        os.unlink(out)


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a) -> None:  # one line per reply is logged above; the request log is noise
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
        self._send(200 if _model is not None else 503, "application/json", b'{"data": [{"id": "minicpm"}]}')

    def do_POST(self) -> None:
        # a web page open in a browser must not be able to use this: only plain JSON from this PC's own programs
        if self.headers.get("Origin") or self.headers.get("Content-Type") != "application/json":
            return self._send(403, "text/plain", b"refused")
        if _model is None:
            return self._send(503, "text/plain", b"still loading")
        try:
            data = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
            if self.path == "/hear":
                return self._send(200, "application/json", json.dumps({"text": _hear(data["audio"])}).encode())
            if self.path == "/speak":
                return self._send(200, "audio/wav", _speak(data["text"], data["ref"]))
            if self.path == "/v1/chat/completions":
                said = _write(data["messages"], data.get("temperature", 0.7), data.get("max_tokens", 280), data.get("image"))
                chunk = json.dumps({"choices": [{"delta": {"content": said}}]})
                return self._send(200, "text/event-stream", f"data: {chunk}\n\ndata: [DONE]\n\n".encode())
            self._send(404, "text/plain", b"not found")
        except Exception as exc:
            _log("ERROR", repr(exc))
            self._send(500, "text/plain", repr(exc).encode())


if __name__ == "__main__":
    server = ThreadingHTTPServer(("127.0.0.1", PORT), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    _load()
    threading.Event().wait()
