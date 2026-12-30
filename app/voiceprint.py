"""Who is speaking. A voice signature is 256 numbers made from a recording (WeSpeaker ResNet34, ONNX, about 26 MB, fetched once). It runs
on the processor and takes no graphics memory. No recording is kept."""
from __future__ import annotations

import threading
import urllib.request

from app.storage import DATA_ROOT

_URL = "https://huggingface.co/Wespeaker/wespeaker-voxceleb-resnet34-LM/resolve/main/voxceleb_resnet34_LM.onnx"
MIN_SECONDS = 1.2  # less speech than this says too little about who it is

_lock = threading.Lock()
_net = None
_loading = False


def _load() -> None:
    global _net, _loading
    try:
        import onnxruntime as ort

        path = DATA_ROOT / "voice_models" / "speaker.onnx"
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            part = path.with_suffix(".part")
            urllib.request.urlretrieve(_URL, part)
            part.replace(path)
        _net = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        print("[voiceprint] voice recognition ready", flush=True)
    except Exception as exc:  # recognising voices is a bonus: the chat goes on without it
        print(f"[voiceprint] voice recognition unavailable: {exc}", flush=True)
    finally:
        _loading = False


def prepare() -> None:
    global _loading
    with _lock:
        if _net is None and not _loading:
            _loading = True
            threading.Thread(target=_load, daemon=True).start()


def signature(x, sr: int) -> list[float] | None:
    """The voice signature of a recording (mono float samples at 16 kHz), or None when it is too short or the model is not there."""
    prepare()
    if _net is None or sr != 16000 or len(x) < sr * MIN_SECONDS:
        return None
    try:
        import librosa
        import numpy as np
        import torch
        import torchaudio.compliance.kaldi as kaldi

        x = librosa.effects.trim(np.asarray(x, dtype=np.float32), top_db=30)[0]  # the quiet around the words says nothing
        if len(x) < sr * MIN_SECONDS:
            return None
        f = kaldi.fbank(torch.from_numpy(np.asarray(x, dtype=np.float32)).unsqueeze(0) * 32768, num_mel_bins=80, frame_length=25,
                        frame_shift=10, dither=0.0, sample_frequency=sr, window_type="hamming")
        v = _net.run(None, {"feats": (f - f.mean(0)).unsqueeze(0).numpy()})[0][0]
        return (v / np.linalg.norm(v)).tolist()
    except Exception as exc:
        print(f"[voiceprint] could not read the voice: {exc}", flush=True)
        return None
