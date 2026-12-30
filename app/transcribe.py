"""Writes down what a voice sample says, in whatever language it is in. The voice model copies a voice closely only when it has the words
along with the sound. This is apart from listening to the person who is talking (MiniCPM, or Parakeet, which knows only English).
Whisper small, on the processor: no graphics memory. Used once per sample, then let go."""
from __future__ import annotations

import threading

from app.storage import DATA_ROOT

REPO, REV = "openai/whisper-small", "973afd24965f72e36ca33b3055d56a652f456b4d"
FILES = ["*.json", "*.txt", "model.safetensors"]
_DIR = DATA_ROOT / "voice_models" / "whisper-small"

_lock = threading.Lock()


def _fetch() -> None:
    from huggingface_hub import snapshot_download

    if not (_DIR / "model.safetensors").exists():
        snapshot_download(REPO, revision=REV, local_dir=str(_DIR), allow_patterns=FILES)


def ready() -> bool:
    return (_DIR / "model.safetensors").exists()


def download(report) -> None:
    """For the installer: get the model, saying how far it is ("download", percent)."""
    done = threading.Event()

    def watch() -> None:
        while not done.wait(1.0):
            size = sum(f.stat().st_size for f in _DIR.rglob("*") if f.is_file()) if _DIR.exists() else 0
            report("download", min(99, int(100 * size / 970_000_000)))

    threading.Thread(target=watch, daemon=True).start()
    try:
        with _lock:
            _fetch()
    finally:
        done.set()


def words(x, sr: int) -> str:
    """What is said in a recording (mono float samples at 16 kHz), or "" when it cannot be told."""
    try:
        with _lock:
            _fetch()
            from transformers import pipeline

            hear = pipeline("automatic-speech-recognition", model=str(_DIR), device="cpu")
            said = hear({"raw": x, "sampling_rate": sr}, chunk_length_s=28, generate_kwargs={"task": "transcribe"})
        return said["text"].strip()
    except Exception as exc:  # the voice can still be copied from its sound alone
        print(f"[transcribe] could not write down the sample: {exc}", flush=True)
        return ""
