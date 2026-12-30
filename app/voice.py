"""Hearing and speaking: MiniCPM listens to the recording; the voice service speaks in the avatar's voice, and each take is checked."""
from __future__ import annotations

import base64
import io
import json
import os
import re
import threading
import urllib.request
from pathlib import Path

import numpy as np

from app import transcribe as _transcribe
from app.llm import MINICPM_URL, _log
from app.pronounce import _for_voice
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from app.chat import Session


SR_IN = 16000
_lock = threading.Lock()  # one GPU job at a time
VOICE_URL = f"http://127.0.0.1:{os.environ.get('AVATAR_VOICE_PORT', '8774')}"
TOKENS_PER_SEC = 12  # the voice model's codec: a take is capped by its length so a runaway can never talk forever
_state = {"ears": None, "voice_key": None, "loading": False}


def _wav_bytes(samples: np.ndarray, sr: int) -> bytes:
    import soundfile as sf

    buf = io.BytesIO()
    sf.write(buf, samples.astype(np.float32), sr, format="WAV", subtype="PCM_16")
    return buf.getvalue()


def _load_any_audio(path: Path) -> tuple[np.ndarray, int]:
    """Mono float32 from wav/ogg/mp3/webm (webm/opus via PyAV when libsndfile can't read it)."""
    import soundfile as sf

    try:
        data, sr = sf.read(str(path), always_2d=True)
        return data.mean(axis=1).astype(np.float32), sr
    except Exception:
        import av

        chunks, sr = [], 16000
        with av.open(str(path)) as c:
            st = c.streams.audio[0]
            sr = st.rate
            for fr in c.decode(st):
                a = fr.to_ndarray()
                chunks.append(a.mean(axis=0) if a.ndim > 1 and a.shape[0] <= 8 else a.reshape(-1))
        x = np.concatenate(chunks).astype(np.float32)
        if x.dtype.kind in "iu" or np.abs(x).max() > 1.5:
            x = x / 32768.0
        return x, sr


class _MiniCPMEars:
    """The MiniCPM engine writes down what it hears, so no separate speech model is loaded. Called like the others."""

    def __call__(self, inp, **kw):
        import soundfile as sf

        wav = io.BytesIO()
        sf.write(wav, inp["raw"], inp["sampling_rate"], format="WAV")
        req = urllib.request.Request(MINICPM_URL + "/hear", method="POST", headers={"Content-Type": "application/json"},
                                     data=json.dumps({"audio": base64.b64encode(wav.getvalue()).decode()}).encode())
        with urllib.request.urlopen(req, timeout=120) as r:
            return json.loads(r.read())


def _models() -> None:
    """The ears: MiniCPM, asked over its local service."""
    if _state["ears"] is None:
        _state["ears"] = _MiniCPMEars()


def _active_rms_db(x: np.ndarray, sr: int) -> float:
    """Loudness of the speech itself (silence between words ignored), in dBFS."""
    n = max(1, int(sr * 0.05))
    fr = x[: len(x) // n * n].reshape(-1, n)
    e = np.sqrt((fr ** 2).mean(axis=1))
    act = e[e > max(e.max() * 0.1, 1e-5)]
    return float(20 * np.log10(np.sqrt((act ** 2).mean()) + 1e-9)) if len(act) else -60.0


def _level_to(x: np.ndarray, sr: int, target_db: float = -18.0, peak: float = 0.97) -> np.ndarray:
    """Bring speech to a comfortable, consistent loudness, with a soft limiter so peaks never clip."""
    g = 10 ** ((target_db - _active_rms_db(x, sr)) / 20)
    y = x * min(g, 40.0)
    over = np.abs(y) > peak
    if over.any():
        y = np.where(over, np.sign(y) * (peak + (1 - peak) * np.tanh((np.abs(y) - peak) / (1 - peak))), y)
    return y.astype(np.float32)


def _written_words(ref_wav: Path) -> str:
    """The words of the one recording the reference was made from, when they were written beside it (<recording>.txt, as a demo has)."""
    try:
        sources = json.loads(ref_wav.with_suffix(".json").read_text(encoding="utf-8"))["sources"]
        return (ref_wav.parent / sources[0]).with_suffix(".txt").read_text(encoding="utf-8").strip() if len(sources) == 1 else ""
    except (OSError, ValueError, KeyError, IndexError):
        return ""


def _ref_text(ref_wav: Path) -> str:
    """What the reference clip says (Qwen needs the words that are spoken in it). Written down once, in any language, then kept next to
    the clip."""
    txt = ref_wav.with_suffix(".txt")
    if txt.exists() and txt.stat().st_mtime >= ref_wav.stat().st_mtime and txt.read_text(encoding="utf-8").strip():
        return txt.read_text(encoding="utf-8").strip()
    text = _written_words(ref_wav)
    if not text:
        import scipy.signal as sps

        x, sr = _load_any_audio(ref_wav)
        x = sps.resample_poly(np.asarray(x, dtype=np.float32), SR_IN, sr) if sr != SR_IN else np.asarray(x, dtype=np.float32)
        text = _transcribe.words(x, SR_IN)
    if text:  # nothing is not kept: it is tried again next time
        txt.write_text(text, encoding="utf-8")
    return text


def _use_voice(key: str, ref_wav: Path) -> None:
    """Learn this person's voice from their reference clip (once; kept until another person's voice is used)."""
    if _state["voice_key"] != key:
        _state["voice_prompt"] = (str(ref_wav), _ref_text(ref_wav))
        _state["voice_key"] = key
        _state["likeness_seen"] = []  # what takes of this voice score, kept while it is the one in use
        x, sr = _load_any_audio(ref_wav)
        mp = _median_pitch(np.asarray(x, dtype=np.float32), sr)
        # the pitch a take of this person may have when nothing else is set: the voice model now and then drifts to a generic voice (a take
        # at 269 Hz for someone who speaks at 219 Hz was "not her voice at all"; one at 160 Hz for someone at 202 Hz "sounded like a dude"),
        # and such a take is made again. +-15%: 95% of her real takes fell inside it (77 measured), the off ones did not.
        _state["auto_pitch"] = [mp * 0.85, mp * 1.15] if mp else None


def _voice_profile(canonical_name: str) -> dict:
    """Optional per-person voice settings (data/profiles/<person>/voice/profile.json): {
    "flow": true (no commas after short phrases, so they run together), "max_tries", "pitch_hz": [low, high] (the pitch a take must sit in)}."""
    try:
        from app.storage import voice_dir

        f = voice_dir(canonical_name) / "profile.json"
        if f.exists():
            return json.loads(f.read_text(encoding="utf-8"))
    except Exception as exc:
        _log("voice profile not read:", exc)
    return {}


def _flow(text: str) -> str:
    """For people who run short phrases together ("Yeah, Gary, Sam here."): drop a comma that follows a phrase of 4 words or fewer.
    The cloner treats every comma as a pause, which breaks such phrases into pieces."""
    out = []
    for sent in re.split(r"(?<=[.!?])\s+", text):
        parts = sent.split(",")
        buf, clause = parts[0], len(parts[0].split())
        for nxt in parts[1:]:
            if clause <= 4:  # a short phrase: run it into the next one
                buf += " " + nxt.lstrip()
                clause += len(nxt.split())
            else:
                buf += "," + nxt
                clause = len(nxt.split())
        out.append(re.sub(r"\s+", " ", buf).strip())
    return " ".join(out)


def _has_voice(x: np.ndarray, sr: int) -> bool:
    """Whether a recording holds a human voice anywhere: a pitch, held for a moment without fading. Typing, rain, clicks and knocks are
    never handed to the listening model (which invents words for them). A key can ring at a pitch, but it dies away at once; a vowel holds."""
    try:
        import parselmouth

        pitch = parselmouth.Sound(x.astype(np.float64), sampling_frequency=sr).to_pitch_ac(
            time_step=0.01, pitch_floor=70, pitch_ceiling=450, voicing_threshold=0.45)
        loud = np.array([10 * np.log10(np.mean(x[max(0, int(t * sr) - 80) : int(t * sr) + 80] ** 2) + 1e-12) for t in pitch.xs()])
        voiced = np.concatenate([[0], pitch.selected_array["frequency"] > 0, [0]]).astype(np.int8)
        for a, b in zip(np.flatnonzero(np.diff(voiced) == 1), np.flatnonzero(np.diff(voiced) == -1)):
            held = 0
            for level in loud[a:b]:
                held = held + 1 if level >= loud[a:b].max() - 6 else 0
                if held >= 6:  # 60 ms within 6 dB of its loudest
                    return True
        return False
    except Exception:
        return True  # cannot tell: let it be heard


def _median_pitch(x: np.ndarray, sr: int) -> float | None:
    try:
        import parselmouth

        snd = parselmouth.Sound(x.astype(np.float64), sampling_frequency=sr)
        f = snd.to_pitch_ac(time_step=0.02, pitch_floor=60, pitch_ceiling=300).selected_array["frequency"]
        f = f[f > 0]
        return float(np.median(f)) if len(f) > 5 else None
    except Exception:
        return None
# How close a take must be to the person's reference clip, as measured by the voice model's own speaker encoder (1.0 = identical).
# Measured on real takes: good ones scored 0.93 to 0.99 for every person tried; two takes that sounded like a random other voice scored 0.922 and 0.927.
PITCH_HOPELESS = 0.20  # this far beyond the allowed range, a take is made again
VOICE_LIKENESS_MIN = 0.93
# A take well below what this person's takes usually score is made again too: one at 0.954 for a voice that usually gets 0.984 "sounded very
# odd", as did one at 0.944 for another that usually gets 0.975. Measured per voice, since some voices score lower all round.
LIKENESS_DROP = 0.02


def _likeness_floor() -> float:
    seen = _state.get("likeness_seen") or []
    if len(seen) < 5:  # too few to know what is usual
        return VOICE_LIKENESS_MIN
    return max(VOICE_LIKENESS_MIN, sorted(seen)[len(seen) // 2] - LIKENESS_DROP)


def _likeness() -> float | None:
    """How much the last take sounds like the reference clip (1.0 = identical), as the voice service measured it. None never blocks a take."""
    return _state.get("likeness")


def _take(spoken: str, max_seconds: float) -> tuple[np.ndarray, int]:
    """One take of the voice, made by the voice service. It stops at max_seconds, so a runaway cannot talk forever."""
    import soundfile as sf

    ref, ref_text = _state["voice_prompt"]
    body = json.dumps({"text": spoken, "ref": str(Path(ref).resolve()), "ref_text": ref_text,
                       "max_new_tokens": int(max(2.0, max_seconds) * TOKENS_PER_SEC)}).encode()
    req = urllib.request.Request(VOICE_URL + "/take", data=body, method="POST", headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=180) as r:
        like, data = r.headers.get("X-Likeness"), r.read()
    _state["likeness"] = float(like) if like else None
    x, sr = sf.read(io.BytesIO(data), dtype="float32")
    return x, int(sr)


class _Cancelled(Exception):
    """The reply this voice was being made for was cut off (you said something new, or closed the chat): stop, nobody is listening to it."""


def _speak(sess: Session, text: str, cancel: "threading.Event | None" = None) -> bytes:
    prof = getattr(sess, "voice_profile", None) or {}
    spoken = _for_voice(sess, text)
    if prof.get("flow"):
        spoken = _flow(spoken)
    tries = int(prof.get("max_tries", 0))
    n_words = max(1, len(spoken.split()))
    # only a poor take is made again. A short line is cheap to redo and the likeliest to come out high; redoing a long one is a long silence
    tries = max(tries, 8 if n_words <= 10 else 2)  # the loop stops at the first good one
    lo_s, hi_s = n_words * 0.12, n_words * 0.9 + 2.0  # a take far outside this is a ramble or a cut-off
    with _lock:
        if cancel is not None and cancel.is_set():
            raise _Cancelled()  # it waited for its turn while you cut the reply off: do not make it
        _use_voice(sess.key, sess.ref_wav)  # type: ignore[attr-defined]
        window = prof.get("pitch_hz") or _state.get("auto_pitch")
        return _speak_takes(spoken, tries, n_words, lo_s, hi_s, window, cancel)


def _speak_takes(spoken: str, tries: int, n_words: int, lo_s: float, hi_s: float, window, cancel) -> bytes:
    best = None  # (how good, samples, sample rate, pitch, higher or lower than usual)
    for attempt in range(tries):
        x, sr = _take(spoken, hi_s)
        if cancel is not None and cancel.is_set():
            raise _Cancelled()
        dur = len(x) / sr
        ok = lo_s <= dur < hi_s - 0.3  # a take that ran into the cap was cut off
        mp = _median_pitch(x, sr) if ok else None
        off = bool(ok and window and mp is not None and not window[0] <= mp <= window[1])
        if off and not window[0] * (1 - PITCH_HOPELESS) <= mp <= window[1] * (1 + PITCH_HOPELESS):
            ok = False  # so far off that it is another voice
            _log(f"voice take rejected: pitch {mp:.0f} Hz far outside {window[0]:.0f}-{window[1]:.0f} (try {attempt + 1})")
        elif not ok:
            _log(f"voice take rejected: {dur:.1f}s for {n_words} words (try {attempt + 1})")
        sim = _likeness() if dur > 0.3 else None
        floor = _likeness_floor()
        if sim is not None:
            _state["likeness_seen"] = [*(_state.get("likeness_seen") or []), sim][-30:]
        if ok and sim is not None and sim < floor:
            ok = False
            _log(f"voice take rejected: does not sound like the person (likeness {sim:.3f}, needs {floor:.3f}) (try {attempt + 1})")
        _log(f"voice take {attempt + 1}/{tries}: {('high or low' if off else 'ok') if ok else 'rejected'}, {dur:.1f}s, pitch {mp:.0f} Hz" if mp else f"voice take {attempt + 1}/{tries}: {'ok' if ok else 'rejected'}, {dur:.1f}s",
             f"likeness {sim:.3f}" if sim is not None else "")
        # keep the best take so far: passed the checks, then in the person's usual pitch, then most like them. Among takes that all miss
        # the pitch, likeness decides: the one a shade closer in pitch was often the one that sounded least like the person
        rank = (ok, not off, sim if sim is not None else 0.0)
        if best is None or rank > best[0]:
            best = (rank, x, sr, mp, off)
        if ok and not off:
            break
    rank, x, sr, mp, off = best
    if not rank[0]:
        _log("no take passed the voice checks; using the one closest to the person's voice")
    elif off:  # used as it is: moving the pitch afterwards sounds processed
        _log(f"every take was higher or lower than usual; using the one most like the person, {mp:.0f} Hz")
    return _wav_bytes(_level_to(x, sr), sr)
