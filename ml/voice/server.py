"""Local voice service: text + reference clip -> speech, with Qwen3-TTS run by faster-qwen3-tts. One take per request; the app does the
checking and the retakes. Nothing leaves this machine."""
from __future__ import annotations

import io
import json
import os
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

PORT = int(os.environ.get("AVATAR_VOICE_PORT", "8774"))
REPO = os.environ.get("AVATAR_QWEN_MODEL", "Qwen/Qwen3-TTS-12Hz-1.7B-Base")
_model = None
_prompts: dict = {}  # (clip, when it was written) -> what the model learned from it
_lock = threading.Lock()


def _prompt(ref: str, ref_text: str):
    key = (ref, os.path.getmtime(ref))
    if key not in _prompts:
        import numpy as np
        import soundfile as sf

        _prompts.clear()
        # The voice carries on from where the clip stops. A clip that stops mid-talk has its last words said again at the start of
        # replies, so it is given a pause, and its words a full stop.
        x, sr = sf.read(ref, dtype="float32", always_2d=True)
        audio = (np.concatenate([x.mean(axis=1), np.zeros(sr // 2, np.float32)]), sr)
        if ref_text and ref_text[-1] not in ".!?":
            ref_text += "."
        # with no words for the clip (a language the listener does not know) the voice is learned from its sound alone
        _prompts[key] = _model.model.create_voice_clone_prompt(ref_audio=audio, ref_text=ref_text or None, x_vector_only_mode=not ref_text)
    return _prompts[key]


def _take(text: str, ref: str, ref_text: str, max_new_tokens: int) -> tuple[bytes, float | None]:
    import numpy as np
    import soundfile as sf
    import torch

    with _lock:
        t = time.time()
        prompt = _prompt(ref, ref_text)
        wavs, sr = _model.generate_voice_clone(text=text, language="English", voice_clone_prompt=prompt, max_new_tokens=max_new_tokens)
        x = np.asarray(wavs[0], dtype=np.float32)
        like = None
        try:  # how much it sounds like the clip it was learned from
            y = x
            if sr != 24000:
                import librosa

                y = librosa.resample(x, orig_sr=sr, target_sr=24000)
            mine = _model.model.model.extract_speaker_embedding(audio=y, sr=24000).float().flatten()
            theirs = prompt[0].ref_spk_embedding.float().flatten().to(mine.device)
            like = float(torch.nn.functional.cosine_similarity(mine, theirs, dim=0))
        except Exception as exc:
            print("[voice] likeness not measured:", exc, flush=True)
    print(f"[voice] {len(x) / sr:.1f}s of speech in {time.time() - t:.1f}s", flush=True)
    out = io.BytesIO()
    sf.write(out, x, sr, format="WAV", subtype="FLOAT")
    return out.getvalue(), like


def _load() -> None:
    global _model
    import numpy as np
    import soundfile as sf
    import torch
    from faster_qwen3_tts import FasterQwen3TTS

    t = time.time()
    _model = FasterQwen3TTS.from_pretrained(REPO, device="cuda", dtype=torch.bfloat16)
    with tempfile.TemporaryDirectory() as d:  # the one-time setup of the fast path, done now rather than on the first reply
        ref = str(Path(d) / "warm.wav")
        s = np.arange(48000) / 24000
        sf.write(ref, (0.1 * np.sin(2 * np.pi * 140 * s) * np.hanning(len(s))).astype(np.float32), 24000)
        _take("Okay, I am ready.", ref, "Okay.", 60)
    print(f"[voice] ready in {time.time() - t:.0f}s", flush=True)


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a) -> None:
        pass

    def _send(self, code: int, kind: str, body: bytes, like: float | None = None) -> None:
        self.send_response(code)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        if like is not None:
            self.send_header("X-Likeness", f"{like:.4f}")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        if self.path != "/health":
            return self._send(404, "text/plain", b"not found")
        self._send(200 if _ready.is_set() else 503, "text/plain", b"ok")

    def do_POST(self) -> None:
        # a web page open in a browser must not be able to use this: only plain JSON from this PC's own programs
        if self.headers.get("Origin") or self.headers.get("Content-Type") != "application/json":
            return self._send(403, "text/plain", b"refused")
        if not _ready.is_set():
            return self._send(503, "text/plain", b"still loading")
        try:
            d = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
            if self.path != "/take":
                return self._send(404, "text/plain", b"not found")
            wav, like = _take(d["text"], d["ref"], d["ref_text"], int(d["max_new_tokens"]))
            self._send(200, "audio/wav", wav, like)
        except Exception as exc:
            print("[voice] ERROR", repr(exc), flush=True)
            self._send(500, "text/plain", repr(exc).encode())


_ready = threading.Event()

if __name__ == "__main__":
    server = ThreadingHTTPServer(("127.0.0.1", PORT), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    _load()
    _ready.set()
    threading.Event().wait()
