"""Model weights mapped read-only from .safetensors files, so loading a model onto the GPU costs almost no system RAM.

The usual loaders read every tensor into RAM first and only then copy it to the graphics card: measured on Windows, the voice model's
load briefly took +3.7 GB of RAM (its whole 3.9 GB file) and the video model's +6 GB (a 6.1 GB fp32 file). A read-only mapping charges
almost nothing: its pages are file cache that Windows drops and re-reads as needed. Mapped tensors must never be written in place.

Used by the app (voice) and by the video renderer, which runs in the same Python environment.
"""
from __future__ import annotations

import contextlib
import json
import mmap
import struct
import warnings
from pathlib import Path

import torch

DTYPES = {"BF16": torch.bfloat16, "F16": torch.float16, "F32": torch.float32, "I64": torch.int64, "I32": torch.int32, "U8": torch.uint8, "BOOL": torch.bool}
NAMES = {v: k for k, v in DTYPES.items()}


def _header(f: Path) -> tuple[int, dict, dict | None]:
    with open(f, "rb") as fh:
        size = struct.unpack("<Q", fh.read(8))[0]
        header = json.loads(fh.read(size))
    meta = header.pop("__metadata__", None)
    return 8 + size, header, meta


def mapped_state(f: Path) -> dict[str, torch.Tensor]:
    """Every tensor in one .safetensors file as a CPU tensor backed by a read-only file mapping (instant, no RAM charged)."""
    start, header, _ = _header(Path(f))
    with open(f, "rb") as fh:
        buf = memoryview(mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ))
    state = {}
    for name, meta in header.items():
        a, b = meta["data_offsets"]
        with warnings.catch_warnings():  # "non-writable buffer": intended, it is never written
            warnings.simplefilter("ignore", UserWarning)
            t = torch.frombuffer(buf[start + a:start + b], dtype=DTYPES[meta["dtype"]]) if b > a else torch.empty(0, dtype=DTYPES[meta["dtype"]])
        state[name] = t.view(meta["shape"])
    return state


def bf16_copy(src: Path, dst: Path) -> Path:
    """Write a bf16 copy of a float32 .safetensors file, one tensor at a time (RAM use stays at the largest single tensor).
    Rounds exactly like model.to(torch.bfloat16), so a model that is cast to bf16 after loading gets bit-identical weights."""
    if dst.exists():
        return dst
    state = mapped_state(src)
    _, _, meta = _header(src)
    header, off = {}, 0
    for name, t in state.items():
        dt = torch.bfloat16 if t.dtype == torch.float32 else t.dtype
        n = t.numel() * torch.empty(0, dtype=dt).element_size()
        header[name] = {"dtype": NAMES[dt], "shape": list(t.shape), "data_offsets": [off, off + n]}
        off += n
    if meta:
        header["__metadata__"] = meta
    raw = json.dumps(header, separators=(",", ":")).encode()
    raw += b" " * (-len(raw) % 8)  # the data must start 8-byte aligned
    tmp = dst.with_suffix(".partial")
    with open(tmp, "wb") as out:
        out.write(struct.pack("<Q", len(raw)) + raw)
        for t in state.values():
            out.write((t.to(torch.bfloat16) if t.dtype == torch.float32 else t).contiguous().view(torch.uint8).numpy().tobytes())
    del state
    tmp.replace(dst)
    return dst


def load_diffusers_mapped(model_cls, folder: Path, weights: Path):
    """Build a diffusers ModelMixin from `folder`'s config with weights mapped from `weights` (parameters are not allocated twice)."""
    from accelerate import init_empty_weights

    with init_empty_weights():  # parameters on "meta"; buffers are built normally
        model = model_cls.from_config(model_cls.load_config(folder))
    model.load_state_dict(mapped_state(weights), strict=True, assign=True)
    return model.eval().requires_grad_(False)


class _Slice:
    def __init__(self, t: torch.Tensor, device):
        self.t, self.device = t, device

    def __getitem__(self, idx):
        return self.t[idx].to(self.device)

    def get_shape(self):
        return list(self.t.shape)

    def get_dtype(self):
        return NAMES[self.t.dtype]


class _MappedSafeOpen:
    """Stands in for safetensors.safe_open. The real one maps the file copy-on-write (UntypedStorage.from_file(shared=False)), which
    Windows charges to RAM in full for as long as the file is open."""

    def __init__(self, filename, framework="pt", device="cpu"):
        self.path = Path(filename)
        self.state = mapped_state(self.path)
        self.device = f"cuda:{device}" if isinstance(device, int) else device

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.state = {}

    def keys(self):
        return list(self.state)

    def metadata(self):
        return _header(self.path)[2]

    def get_slice(self, name):
        return _Slice(self.state[name], self.device)

    def get_tensor(self, name):
        return self.state[name].to(self.device)


@contextlib.contextmanager
def transformers_mapped():
    """While active, transformers' from_pretrained reads .safetensors through a read-only mapping. Only for loads that put the model
    on the GPU (device_map="cuda..."): there every tensor is copied to the card, so the mapped CPU tensors are only ever read."""
    from transformers import modeling_utils

    orig = modeling_utils.safe_open
    modeling_utils.safe_open = _MappedSafeOpen
    try:
        yield
    finally:
        modeling_utils.safe_open = orig
