"""Who is talking: known by face, by voice, or by the name they give. Everyone who has said their name gets an id, a face signature and their own notes:
data/people/<name>_<id>.json = {"id", "name", "faces": [[128 numbers], ...], "voices": [[256 numbers], ...], "notes": ["..."]}. No pictures or
recordings are kept, and nothing is stored for anybody who never gave a name. Voice signatures come from voiceprint.py. Deleting a file makes the avatar forget that person. Faces are found (YuNet) and compared (SFace) with OpenCV on the
processor, so this takes no graphics memory.
"""
from __future__ import annotations

import base64
import json
import re
import threading
import urllib.request
import uuid

from app.storage import DATA_ROOT

SAME = 0.40  # cosine likeness at or above this is the same person (OpenCV's own figure is 0.363; a little stricter here)
OTHER = 0.25  # below this it is clearly somebody else; in between, a bad angle of whoever was there is not treated as a stranger
MAX_FACES = 6
# voices, measured on 19 speakers with 1.5 s of speech or more: the same voice is typically 0.6 alike, two different ones seldom above 0.31
VOICE_SURE = 0.50  # this is them
VOICE_ASK = 0.35  # sounds like them: worth asking
VOICE_OTHER = 0.25  # clearly somebody else
MAX_VOICES = 8
_ZOO = "https://github.com/opencv/opencv_zoo/raw/main/models/"
_MODELS = {"yunet.onnx": "face_detection_yunet/face_detection_yunet_2023mar.onnx",
           "sface.onnx": "face_recognition_sface/face_recognition_sface_2021dec.onnx"}

_lock = threading.RLock()
_nets = None
_loading = False


def _dir():
    return DATA_ROOT / "people"


def _load() -> None:
    """Fetch the two small face models once (about 37 MB) and open them."""
    global _nets, _loading
    try:
        import cv2

        folder = DATA_ROOT / "face_models"
        folder.mkdir(parents=True, exist_ok=True)
        for name, url in _MODELS.items():
            if not (folder / name).exists():
                part = folder / (name + ".part")
                urllib.request.urlretrieve(_ZOO + url, part)
                part.replace(folder / name)
        _nets = (cv2.FaceDetectorYN.create(str(folder / "yunet.onnx"), "", (320, 320), 0.8),
                 cv2.FaceRecognizerSF.create(str(folder / "sface.onnx"), ""))
        print("[people] face recognition ready", flush=True)
    except Exception as exc:  # recognising people is a bonus: the chat goes on without it
        print(f"[people] face recognition unavailable: {exc}", flush=True)
    finally:
        _loading = False


def prepare() -> None:
    global _loading
    with _lock:
        if _nets is None and not _loading:
            _loading = True
            threading.Thread(target=_load, daemon=True).start()


def signature(image: str) -> list[float] | None:
    """The face signature of the largest face in a camera still (data URL), or None."""
    prepare()
    if _nets is None or not image:
        return None
    import cv2
    import numpy as np

    img = cv2.imdecode(np.frombuffer(base64.b64decode(image.split(",", 1)[-1]), np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        return None
    find, recognise = _nets
    with _lock:
        find.setInputSize((img.shape[1], img.shape[0]))
        faces = find.detect(img)[1]
        if faces is None:
            return None
        face = max(faces, key=lambda f: f[2] * f[3])
        if face[2] < 60:  # too far away to tell people apart
            return None
        v = recognise.feature(recognise.alignCrop(img, face)).flatten()
    return (v / np.linalg.norm(v)).tolist()


def _files(pid: str) -> list:
    """This person's file, whatever name is on it."""
    return [f for f in _dir().glob("*.json") if f.stem.rsplit("_", 1)[-1] == pid]


def get(pid: str | None) -> dict | None:
    if not pid:
        return None
    try:
        return json.loads(_files(pid)[0].read_text(encoding="utf-8"))
    except (OSError, ValueError, IndexError):
        return None


def _save(p: dict) -> None:
    _dir().mkdir(parents=True, exist_ok=True)
    tmp = _dir() / f"{p['id']}.tmp"
    tmp.write_text(json.dumps(p), encoding="utf-8")
    slug = re.sub(r"[^\w-]+", "_", p["name"].lower()).strip("_") or "person"
    target = _dir() / f"{slug}_{p['id']}.json"
    old = [f for f in _files(p["id"]) if f.name != target.name]
    tmp.replace(target)
    for f in old:  # the name was corrected
        f.unlink()


def _all() -> list[dict]:
    return [p for p in (get(f.stem.rsplit("_", 1)[-1]) for f in _dir().glob("*.json")) if p]


def _like(p: dict, sig: list[float]) -> float:
    return max((sum(a * b for a, b in zip(f, sig)) for f in p["faces"]), default=0.0)


def match(sig: list[float]) -> tuple[str | None, float]:
    """(id of the most alike known person, likeness)."""
    best = max(_all(), key=lambda p: _like(p, sig), default=None)
    return (best["id"], _like(best, sig)) if best else (None, 0.0)


def identify(sig: list[float]) -> str | None:
    pid, score = match(sig)
    if score < SAME:
        return None
    with _lock:
        p = get(pid)
        if score < 0.6 and len(p["faces"]) < MAX_FACES:  # a new angle or light: remember it too
            p["faces"].append(sig)
            _save(p)
    return pid


def voice_like(p: dict, sig: list[float]) -> float | None:
    """How alike this voice is to the person's, or None when their voice has not been heard before."""
    return max((sum(a * b for a, b in zip(v, sig)) for v in p.get("voices") or []), default=None)


def match_voice(sig: list[float]) -> tuple[str | None, float]:
    """(id of the most alike known voice, likeness)."""
    scored = [(voice_like(p, sig), p["id"]) for p in _all()]
    best = max((s for s in scored if s[0] is not None), default=None)
    return (best[1], best[0]) if best else (None, 0.0)


def add_voice(pid: str, sig: list[float], confirmed: bool = False) -> None:
    """Remember how this person sounds. A voice unlike the one on record is left out, unless they have confirmed who they are."""
    with _lock:
        p = get(pid)
        if p is None:
            return
        like = voice_like(p, sig)
        if like is not None and (like < VOICE_ASK and not confirmed or like > 0.8):  # somebody else, or nothing new to learn from it
            return
        p["voices"] = ((p.get("voices") or []) + [sig])[-MAX_VOICES:]
        _save(p)


def claimed(said: str) -> str | None:
    """The id of somebody on record, voice and all, whose name these words give as the speaker's own ("I'm Sam", or just "Sam")."""
    for p in _all():
        if p.get("voices"):
            n = re.escape(p["name"].split()[0])
            if re.search(rf"\b(i'?m|i am|my name is|my name's|it'?s|this is|call me)\s+{n}\b|^\W*(hi|hey|hello)?\W*{n}(\s+here)?\W*$", said, re.I):
                return p["id"]
    return None


def another(name: str, sig: list[float] | None) -> str:
    """A second person with a name already on record gets a record of their own. Returns the id."""
    with _lock:
        p = {"id": uuid.uuid4().hex[:12], "name": name, "faces": [sig] if sig is not None else [], "notes": []}
        _save(p)
    return p["id"]


def named(name: str, sig: list[float] | None, pid: str | None) -> str | None:
    """The person said their name. `pid`: who they were recognised as (then this corrects the name). Otherwise the face, when the camera
    has one, joins the record of that name, or a new record. Returns the id."""
    name = " ".join(name.split())[:60]
    if not name:
        return pid
    with _lock:
        p = get(pid)
        if p is None:
            p = next((q for q in _all() if q["name"].lower() == name.lower()), None) or {"id": uuid.uuid4().hex[:12], "faces": [], "notes": []}
            if sig is not None:
                p["faces"] = (p["faces"] + [sig])[-MAX_FACES:]
        old = p.get("name")
        if old and old != name:
            p["notes"] = [re.sub(rf"\b{re.escape(old)}\b", lambda _: name, n) for n in p["notes"]]
        p["name"] = name
        _save(p)
    return p["id"]


def listing() -> list[dict]:
    """Everybody on record with the notes about them, for the person to read and put right."""
    return [{"id": p["id"], "name": p["name"], "notes": p["notes"]} for p in sorted(_all(), key=lambda p: p["name"].lower())]


def set_notes(pid: str, lines: list[str]) -> None:
    """The person edited their notes: one fact per line, blank lines and exact repeats dropped."""
    with _lock:
        p = get(pid)
        if p is not None:
            p["notes"] = list(dict.fromkeys(" ".join(l.split())[:200] for l in lines if l.strip()))[-500:]
            _save(p)


def forget(pid: str) -> None:
    """Delete everything about this person: notes, face and voice signatures."""
    with _lock:
        if get(pid) is not None:
            for f in _files(pid):
                f.unlink(missing_ok=True)


def change_notes(pid: str, remove: list[str], add: list[str]) -> list[str]:
    """Take out replaced notes and add new ones. Returns what was really added."""
    with _lock:
        p = get(pid)
        if p is None:
            return []
        notes = [n for n in p["notes"] if n not in remove]
        added = [a for a in add if a.lower() not in {n.lower() for n in notes}]
        p["notes"] = (notes + added)[-500:]
        _save(p)
    return added
