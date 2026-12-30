"""The MiniCPM-o 4.5 engine: one model that hears you, sees you and writes the replies.

It runs in its own Python environment (ml/minicpm/.venv) and answers on this PC only:
  GET  /health, /v1/models    200 once the model is loaded
  POST /v1/chat/completions   the reply text, in the same streaming form as the other chat brain; "image" (data URL) lets it look
  POST /hear                  {"audio": base64 WAV} -> {"text": the words said in it}
  POST /drop                  {"id": ...}: that reply is no longer wanted
"""
from __future__ import annotations

import base64
import io
import itertools
import re
import json
import os
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HERE = Path(__file__).resolve().parent
# 8 or 4: compress the language model as it loads, to take less graphics memory (8 is the default; 16: as downloaded)
BITS = int(os.environ.get("AVATAR_MINICPM_BITS") or 8)
PORT = int(os.environ.get("AVATAR_MINICPM_PORT", "8773"))
HEAR_AS = "Write down exactly what is said in this audio, in the language spoken. Output only those words."

_lock = threading.Lock()  # one model: one reply is written at a time
# Hearing goes first: you should not wait for the end of what it is saying to be heard. The writing pauses between two words meanwhile.
_ear = threading.Lock()  # one thing heard at a time
_wanted, _writing, _paused, _stop = (threading.Event() for _ in range(4))  # to be heard, a reply being written, it has paused, drop it


_dropped: dict[str, float] = {}  # replies the app no longer wants, by their id
_current = ""  # the id of the reply being written


def _between_words(model) -> None:
    """Have the model check, after each word it writes, whether to wait (something to hear) or stop (nobody is listening)."""
    import torch
    from transformers import StoppingCriteria, StoppingCriteriaList

    class Between(StoppingCriteria):
        def __call__(self, input_ids, scores, **kwargs):
            if _wanted.is_set():
                _paused.set()
                while _wanted.is_set():
                    time.sleep(0.02)
                _paused.clear()
            return torch.full((input_ids.shape[0],), _stop.is_set() or _current in _dropped, dtype=torch.bool, device=input_ids.device)

    generate = model.llm.generate

    def checked(*args, **kwargs):
        if kwargs.get("streamer") is not None:  # only replies are written word by word
            kwargs["stopping_criteria"] = StoppingCriteriaList([Between()])
        return generate(*args, **kwargs)

    model.llm.generate = checked
_model = None


def _log(*a) -> None:
    print("[minicpm]", *a, flush=True)


def _from(folder: Path, **how):
    import torch
    from transformers import AutoModel

    return AutoModel.from_pretrained(str(folder), trust_remote_code=True, attn_implementation="sdpa", torch_dtype=torch.bfloat16,
                                     init_vision=True, init_audio=True, init_tts=False, **how).eval()


def _compressed():
    """The full model, compressed to BITS as it loads (16: as it is)."""
    import torch

    if BITS not in (4, 8):
        return _from(HERE / "model").cuda()
    from transformers import BitsAndBytesConfig

    # only the language model is compressed: the parts that hear, see and speak are small and lose more by it
    keep = ["vpm", "resampler", "apm", "audio_projection_layer", "audio_avg_pooler", "tts", "lm_head"]
    return _from(HERE / "model", device_map="cuda:0", quantization_config=BitsAndBytesConfig(
        load_in_4bit=BITS == 4, load_in_8bit=BITS == 8, llm_int8_skip_modules=keep,
        bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16))


def _load() -> None:
    global _model
    import torch

    t = time.time()
    model = _compressed()
    # the first reply after loading takes many times longer than the rest: do that one now, before anyone is waiting
    model.chat(msgs=[{"role": "user", "content": ["Say hello."]}], max_new_tokens=8, enable_thinking=False, generate_audio=False)
    _between_words(model)
    _model = model
    _log(f"ready in {time.time() - t:.0f}s, {BITS}-bit, graphics memory {torch.cuda.memory_allocated() / 2**30:.1f} GB")


def _free() -> None:
    """Hand scratch memory back to the card: the face renderer needs it, and a full card slows everything many times over."""
    import torch

    torch.cuda.empty_cache()


_MARKS = re.compile(r"<\|[^>]*\|>|</?think>|<unk>")  # the model's own punctuation, not words


def _write(messages: list[dict], temperature: float, max_tokens: int, image: str | None = None, rid: str = ""):
    """The reply, piece by piece as it is written."""
    msgs = [{"role": m["role"], "content": [m["content"]]} for m in messages]
    if image and msgs[-1]["role"] == "user":  # what the camera shows goes with the newest message
        from PIL import Image

        msgs[-1]["content"].insert(0, Image.open(io.BytesIO(base64.b64decode(image.split(",", 1)[-1]))).convert("RGB"))
    global _current
    with _lock:
        if rid in _dropped:
            return  # given up on while it waited
        _current = rid
        with _ear:  # not while something is being heard
            _stop.clear()
            _paused.clear()
            _writing.set()
        t = time.time()
        first = None
        try:
            pieces = _model.chat(msgs=msgs, do_sample=True, temperature=temperature, max_new_tokens=max_tokens, stream=True,
                                 enable_thinking=False, use_tts_template=False, generate_audio=False, max_slice_nums=1)
            pieces.timeout = 120  # if writing dies, do not wait for ever
            try:
                for piece in pieces:
                    piece = _MARKS.sub("", piece)
                    if piece:
                        first = first or time.time() - t
                        yield piece
            except GeneratorExit:  # the listener left early: have the model stop, and keep the lock until it has
                _stop.set()
                for _ in pieces:
                    pass
                raise
            finally:  # (the words must not be read again once they have ended: the model's stream would then wait for ever)
                _free()
        finally:
            _writing.clear()
    _log(f"reply written in {time.time() - t:.1f}s, first words after {first or 0:.1f}s")


def _hear(audio: str) -> str:
    import librosa
    import numpy as np

    x = librosa.load(io.BytesIO(base64.b64decode(audio)), sr=16000, mono=True)[0]
    # A moment of silence on the end: without it the model does not notice the words have stopped and runs on, several times slower.
    x = np.concatenate([x, np.zeros(8000, dtype=x.dtype)])
    with _ear:
        t = time.time()
        _wanted.set()
        try:
            while _writing.is_set() and not _paused.is_set():
                time.sleep(0.02)
            said = _model.chat(msgs=[{"role": "user", "content": [x, HEAR_AS]}], do_sample=False, max_new_tokens=200,
                               enable_thinking=False, use_tts_template=False, generate_audio=False)
            _free()
        finally:
            _wanted.clear()
    said = (said if isinstance(said, str) else "".join(said)).replace("<unk>", "").strip()  # silence and noise come back as <unk>
    _log(f"heard {(len(x) - 8000) / 16000:.1f}s of audio in {time.time() - t:.1f}s")
    if "<|" in said:  # a label from its training audio ("Answer: <|SOA|>119_EmoV_DB_sam_disgust...<|EOA|>"), not words anyone said
        return ""
    if "does not contain any speech" in said.lower():  # its own notes about noise, not something the person said
        return ""
    return re.sub(r"\bno speech( was)? detected\b[.!]?", "", said, flags=re.I).strip()


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a) -> None:  # one line per reply is logged above; the request log is noise
        pass

    def _send(self, code: int, kind: str, body: bytes) -> None:
        self.send_response(code)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _stream(self, pieces) -> None:
        first = next(pieces, "")  # a failure before any words is still reported as one
        try:
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            for piece in itertools.chain([first], pieces):
                chunk = json.dumps({"choices": [{"delta": {"content": piece}}]})
                self.wfile.write(f"data: {chunk}\n\n".encode())
                self.wfile.flush()
            self.wfile.write(b"data: [DONE]\n\n")
        except OSError:  # the app hung up: you said something newer
            pass
        finally:
            pieces.close()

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
            if self.path == "/quit":  # to be loaded again in other bits: start_all.py starts a new one, with the app's new setting
                self._send(200, "application/json", b"{}")
                threading.Timer(0.3, os._exit, (3,)).start()
                return None
            if self.path == "/drop":
                _dropped[data["id"]] = time.time()
                for old in list(_dropped)[:-50]:
                    _dropped.pop(old, None)
                return self._send(200, "application/json", b"{}")
            if self.path == "/v1/chat/completions":
                return self._stream(_write(data["messages"], data.get("temperature", 0.7), data.get("max_tokens", 280), data.get("image"), data.get("id", "")))
            self._send(404, "text/plain", b"not found")
        except Exception as exc:
            _log("ERROR", repr(exc))
            self._send(500, "text/plain", repr(exc).encode())


if __name__ == "__main__":
    server = ThreadingHTTPServer(("127.0.0.1", PORT), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    _load()
    threading.Event().wait()
