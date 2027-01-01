"""Spoken conversation with a profile's avatar: hear -> reply -> cloned voice -> talking face, streamed sentence by sentence.

The models run as local services that start_all.py starts: MiniCPM (hearing, sight, replies), Qwen3-TTS (voice) and FlashHead (face).
The parts are in llm, voice, prompts, memory, pronounce and speech_text.
"""
from __future__ import annotations

import base64
import io
import json
import os
import queue
import threading
import time
import urllib.request
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from app import people as _people
from app.llm import LLM_MODE, MINICPM_URL, _llm_drop, _llm_stream, _log
from app import hardware
from app import transcribe as _transcribe
from app import voiceprint as _voiceprint
from app.memory import _answer_guess, _compose_prompt, _listen, _look, _schedule_learning, _stop_notes
from app.prompts import GREETING_NUDGE, _intro_marker, _introduced_this_run, _nudge_prompt, _persona_brief
from app.pronounce import _entered_text, _fix_names, _gather_pronunciations
from app.speech_text import _TAG, _clean, _is_echo, _is_phantom, _sentences, _split_mood, tidy_stream
from app.voice import SR_IN, VOICE_URL, _Cancelled, _load_any_audio, _lock, _models, _speak, _state, _use_voice, _voice_profile, _has_voice


_partial_lock = threading.Lock()  # hearing does not wait behind the voice
_sessions: dict[str, "Session"] = {}
_owner = {"token": None}  # only the newest chat window may talk
VIDEO_URL = os.environ.get("AVATAR_VIDEO_URL", "http://127.0.0.1:8771")
_warm = {"started": False, "brain": False}


def _probe(url: str, timeout: float = 1.5) -> bool:
    try:
        with urllib.request.urlopen(url, timeout=timeout) as r:
            return 200 <= r.status < 300
    except Exception:
        return False


def _warm_brain() -> None:
    """Wait for the chat brain to answer, then send it one tiny request so its first real reply is fast."""
    deadline = time.time() + 4 * 3600  # the first run may be downloading the model
    while time.time() < deadline:
        if _probe(MINICPM_URL + "/health"):
            try:
                for _ in _llm_stream("Reply with one word.", [{"role": "user", "content": "hi"}]):
                    break
            except Exception as exc:
                _log("brain warm-up:", exc)
            _warm["brain"] = True
            _log("chat brain ready")
            return
        time.sleep(1.0)


def warmup() -> dict:
    """Start loading everything in the background (brain, speech, voice); the page watches ready()."""
    if not _warm["started"]:
        _warm["started"] = True
        threading.Thread(target=_warm_brain, daemon=True).start()
        def _load():
            with _lock:
                _models()

        threading.Thread(target=_load, daemon=True).start()
    return ready()


def _names(gemma: bool) -> tuple[str, str]:
    """(what thinks, what listens), as the screen names them."""
    return ("Gemma 4 26B", "Parakeet") if gemma else ("MiniCPM-o 4.5", "MiniCPM-o 4.5")


def mode() -> dict:
    """Whether the chat brain is in Max Quality, whether this graphics card has a bigger step than normal to offer, and how a download the
    button started is getting on."""
    from installer import EXTRA

    top, normal = hardware.minicpm_bits("16"), hardware.minicpm_bits("8")
    bits = os.environ.get("AVATAR_MINICPM_BITS") or normal
    gemma = hardware.use_gemma(bits)
    brain, ears = _names(gemma)
    return {"available": top != normal, "max": gemma if hardware.card32() else top != normal and bits == top, "bits": int(bits),
            "label": "Gemma" if gemma else f"{bits}-bit", "brain": brain, "ears": ears, "ready": _warm["brain"],
            "download": dict(EXTRA) if EXTRA["state"] in ("download", "failed") else None}


def set_max(on: bool, download: bool = False) -> dict:
    """Load the other chat brain, or the same one bigger or smaller. Only that one model restarts: the app, the chat and the other models
    carry on. On a 32 GB card a model that is not here yet is downloaded first, only once the person has said yes (`download`)."""
    import installer

    want, had = hardware.minicpm_bits("16" if on else "8"), os.environ.get("AVATAR_MINICPM_BITS")
    if hardware.card32():
        need = "gemma" if on and not installer.gemma_ready() else "minicpm" if not on and not installer.minicpm_ready() else ""
        if need:
            if download:
                installer.fetch_extra(need, lambda: set_max(on))
                return mode()
            return {**mode(), "ask": {"model": "Gemma 4 26B" if need == "gemma" else "MiniCPM-o 4.5", "gb": 16 if need == "gemma" else 19}}
    if want == (had or hardware.minicpm_bits("8")):
        return mode()
    os.environ["AVATAR_MINICPM_BITS"] = want  # start_all.py, which this app runs inside, hands it to the new one
    try:
        req = urllib.request.Request(MINICPM_URL + "/quit", data=b"{}", headers={"Content-Type": "application/json"})
        urllib.request.urlopen(req, timeout=10).close()
    except Exception as exc:
        _log("could not restart the chat brain:", exc)
        if had is None:
            os.environ.pop("AVATAR_MINICPM_BITS")
        else:
            os.environ["AVATAR_MINICPM_BITS"] = had
        return mode()
    hardware.save_max(on)  # the next start comes up the same way
    _warm["brain"] = False

    def again():
        time.sleep(3.0)  # the old one is still answering for a moment
        _warm_brain()

    threading.Thread(target=again, daemon=True).start()
    return mode()


def _cloning(voice: str, setup: dict) -> str:
    """The voice is up once Whisper is here too, so its download shows on the same bar. One that failed does not hold the app back: the
    voice can be copied from its sound alone."""
    now = setup.get("voice", {}).get("state", "wait")
    return voice if voice != "ok" or _transcribe.ready() or now == "failed" else now if now == "download" else "wait"


def ready() -> dict:
    """What is ready to talk: each of brain / speech / voice / video is 'ok' or 'wait' (or how the installer is getting on)."""
    try:
        from installer import STATUS as setup
    except Exception:
        setup = {}

    def state(url: str, key: str) -> str:
        if _probe(url + "/health"):
            return "ok"
        now = setup.get(key, {}).get("state", "wait")
        return now if now in ("download", "setup", "failed") else "wait"

    parts = {"brain": "ok" if _warm["brain"] else state(MINICPM_URL, "brain") if not _probe(MINICPM_URL + "/health") else "wait",
             "speech": state(MINICPM_URL, "brain"), "voice": _cloning(state(VOICE_URL, "voice"), setup), "video": state(VIDEO_URL, "video")}
    gemma = hardware.card32() and os.environ.get("AVATAR_MINICPM_BITS") == "16"  # also while it is still downloading
    brain, ears = _names(gemma)
    pct = {k: setup.get("brain" if k == "speech" else k, {}).get("pct", 0) for k in parts}
    return {**parts, "names": {"brain": brain, "voice": "Qwen3-TTS + Whisper", "speech": ears}, "pct": pct,
            "all": all(v == "ok" for v in parts.values()), "started": _warm["started"]}


class Session:
    def __init__(self, canonical_name: str, display_name: str, notes: str, brief: dict | None = None):
        self.name = display_name
        self.canonical = canonical_name
        self.notes = notes
        self.history: list[dict] = []
        self.brief = brief or {}
        self.busy = False  # a reply is being made right now (the note-taking waits for it)
        self.learn_pending: list[tuple[str, str]] = []  # (what the avatar had said, what the person answered), not yet read for facts
        self.learn_retries = 0
        self.curious: list[str] = []  # follow-up questions it wants to ask when there is a natural moment (see _nudge_prompt)
        self.cut_said: list[str] = []  # the sentences handed over for a reply that was stopped early (see turn_stream's `played`)
        self.turn_lock = threading.Lock()  # one reply at a time (see turn_stream)
        self.person: str | None = None  # id of the recognised person in front of the camera (see people.py)
        self.face: list[float] | None = None  # the face signature of somebody not yet known, until they say their name
        self.guess: str | None = None  # an unsure match, to be asked about ("Are you ...?")
        self.asked = False
        self.seen: list[float] | None = None  # the latest face signature, known or not
        self.misses = 0  # looks in a row that did not match anybody well enough
        self.told = False  # `person` is known because they said their name with no face to go by
        self.asked_name = False  # with no camera, it has been told to ask who this is
        self.held: list[str] = []  # facts said by somebody who has not given a name yet
        self.voice_now: list[float] | None = None  # voice signature of what was just heard
        self.unheard: list[list[float]] = []  # voice signatures of somebody not yet named
        self.voice_misses = 0  # things said in a row in a voice unlike the person's
        self.stranger: str | None = None  # id of the one the camera knows while somebody else is doing the talking
        self.doubt = False  # this was not said in the person's voice: no notes are taken from it
        self.by_voice = False  # `guess` came from how they sound
        self.claim: str | None = None  # id of the person they say they are, until their voice has been heard
        self.dispute: str | None = None  # they gave a name but sound nothing like it, and have been asked about it
        self.trusted = False  # they say the odd voice is really theirs: taken at their word for this chat
        self.line = ""  # words to say as they are, in place of the model's reply
        self.greeted: set[str] = set()  # who has been greeted by name in this chat
        _people.prepare()
        _voiceprint.prepare()
        entered = notes
        try:
            from app.storage import get_working_profile

            entered = _entered_text(get_working_profile(canonical_name)) or notes
        except Exception as exc:
            _log("could not read the profile entries:", exc)
        self.pron, self.back = _gather_pronunciations(canonical_name, entered)


def _voice_reference(canonical_name: str) -> tuple[str, Path | None, str, str]:
    from app.storage import DATA_ROOT, get_working_profile
    from app.walkthrough import profile_summary

    prof = get_working_profile(canonical_name)
    s = profile_summary(prof)
    url = s.get("avatar_voice_url") or ""
    path = DATA_ROOT / url.removeprefix("/data/") if url.startswith("/data/") else None
    notes = (getattr(prof, "facts", None) and getattr(prof.facts, "notes", "")) or ""
    return s.get("display_name") or canonical_name, path if path and path.exists() else None, notes, s.get("canonical_name", canonical_name)


def start(canonical_name: str) -> dict:
    from app.storage import profile_dir

    if not profile_dir(canonical_name).is_dir():  # asking about someone who is not there must not create them
        return {"status": "error", "message": "There is nobody by that name yet."}
    display, ref, notes, key = _voice_reference(canonical_name)
    if ref is None:
        from app.storage import voice_dir as _vd
        from app.voice_prep import _recordings, PINNED

        _d = _vd(key)
        if not (_d.is_dir() and (( _d / PINNED).exists() or _recordings(_d))):  # clips dropped into the folder count too
            return {"status": "error", "message": f"{display} has no voice recording yet, so there is nothing to clone."}
    if not (_probe(MINICPM_URL + "/health") and _probe(VOICE_URL + "/health")):
        warmup()
        return {"status": "error", "message": "The models are still loading. Give them a moment and try again."}
    with _lock:
        _models()
        from app.storage import voice_dir

        ref_wav = voice_dir(key) / "_ref.wav"
        ref_wav.parent.mkdir(parents=True, exist_ok=True)
        built = None
        for old in ref_wav.parent.glob("_ref*"):  # the working copy is made afresh each time, from the recordings as they are now
            old.unlink(missing_ok=True)
        try:  # the best clean speech from ALL their recordings, not just the first seconds of one
            from app.voice_prep import build_reference

            built = build_reference(ref_wav.parent, _load_any_audio)
        except Exception as exc:
            _log("could not prepare the voice reference:", exc)
        if built:
            _log(f"voice reference: {'pinned reference.wav' if built['pinned'] else 'built' if built['rebuilt'] else 'kept'} ({built['seconds']:.1f}s from {built['speech_seconds']:.1f}s of speech, {len(built['sources'])} file(s))")
            if built["rebuilt"] or built["pinned"]:
                _state["voice_key"] = None  # a changed clip must be re-learned even for the same person
            ref_wav = built["path"]
        else:
            if ref is None:
                return {"status": "error", "message": f"{display}'s voice clips have no clear speech in them."}
            x, sr = _load_any_audio(ref)
            import soundfile as sf

            ref_wav = ref_wav.with_name("_ref_raw.wav")  # never over _ref.wav: that name is the cleaned clip, whose record says how long it is
            sf.write(str(ref_wav), x, sr)
        _use_voice(key, ref_wav)
    brief: dict = {}
    try:
        from app.storage import get_working_profile

        brief = _persona_brief(canonical_name, _entered_text(get_working_profile(canonical_name)) or notes)
    except Exception as exc:
        _log("could not read how this person comes across:", exc)
    _log(f"manner: {brief}")
    _sessions[canonical_name] = Session(canonical_name, display, notes, brief)
    _sessions[canonical_name].ref_wav = ref_wav  # type: ignore[attr-defined]
    _sessions[canonical_name].key = key  # type: ignore[attr-defined]
    _sessions[canonical_name].voice_profile = _voice_profile(canonical_name)  # type: ignore[attr-defined]
    token = uuid.uuid4().hex
    _owner["token"] = token  # any older window is now superseded
    _log(f"chat mode={LLM_MODE}")
    return {
        "status": "ok",
        "display_name": display,
        "token": token,
        "llm_name": mode()["brain"],
        "llm_mode": LLM_MODE,
        "voice_name": "Qwen3-TTS 1.7B",
        "ears_name": mode()["ears"],
    }


def _reply_video_url(canonical_name: str, wav_bytes: bytes, **join) -> str:
    """Talking video of this sentence from the local FlashHead render service; "" on any problem (the page then keeps the still picture
    while the voice plays). It is made from the same prepared photo as the waiting animations, so the framing never jumps."""
    try:
        import urllib.parse
        import urllib.request

        from app.storage import cache_dir
        from app.walkthrough import media_url

        user_dir = cache_dir(canonical_name)
        source = user_dir / "face" / "source.jpg"
        try:  # a picture the video engine redraws badly (cartoons, drawings): voice only, over the still picture
            if json.loads((user_dir / "face" / "options.json").read_text(encoding="utf-8")).get("talking_video") is False:
                return ""
        except Exception:
            pass
        if not source.exists():
            return ""
        talk_dir = user_dir / "talk"
        talk_dir.mkdir(parents=True, exist_ok=True)
        for old in talk_dir.glob("reply_*"):  # keep only recent replies
            if time.time() - old.stat().st_mtime > 600:
                old.unlink(missing_ok=True)
        out = talk_dir / f"reply_{uuid.uuid4().hex[:10]}.mp4"
        join["stream"] = int(os.environ.get("AVATAR_STREAM_VIDEO", "on").strip().lower() not in ("off", "0", "no"))
        url = os.environ.get("AVATAR_VIDEO_URL", "http://127.0.0.1:8771") + "/render?" + urllib.parse.urlencode({"source": str(source), "out": str(out), **join})
        t0 = time.time()
        req = urllib.request.Request(url, data=wav_bytes, method="POST", headers={"Content-Type": "audio/wav"})
        with urllib.request.urlopen(req, timeout=180) as r:
            done = json.loads(r.read())
        if not done.get("ok") or not out.exists():
            return ""
        _log(f"reply video {out.name} {'started' if done.get('streaming') else 'made'} in {time.time() - t0:.1f}s")
        if done.get("streaming"):  # still being written: served as it grows
            return f"/api/reply-video/{urllib.parse.quote(user_dir.parent.name)}/{out.name}"
        return media_url(str(out))
    except Exception as exc:
        _log("reply video skipped:", exc)
        return ""


def _talk_video_url(canonical_name: str, wav_bytes: bytes, **join) -> str:
    """Video for this sentence from the local FlashHead render service; "" if turned off (AVATAR_REPLY_VIDEO=off) or on any problem."""
    if os.environ.get("AVATAR_REPLY_VIDEO", "on").strip().lower() in ("off", "0", "no", "none"):
        return ""
    return _reply_video_url(canonical_name, wav_bytes, **join)


def _ev(**kw) -> bytes:
    return (json.dumps(kw) + "\n").encode()


def _not_words(sess, text: str, x: np.ndarray) -> str:
    """Why what was heard is not something the person said ("noise" or "echo"), or "" when it is."""
    if _is_phantom(text, loud=float(np.sqrt((x ** 2).mean())) >= 0.03 and len(x) >= SR_IN * 1.0, seconds=len(x) / SR_IN):
        return "noise"
    if _is_echo(sess, text):
        _log(f"ignored an echo of the avatar's own voice: {text!r}")
        return "echo"
    return ""


def hear_now(canonical_name: str, audio_b64: str) -> dict:
    """What the person said, heard at once (it does not wait behind the voice, like the live words), so it shows in the conversation
    straight away and an older reply can be dropped for it. {"text": ...} or {"ignored": reason}."""
    import soundfile as sf

    sess, ears = _sessions.get(canonical_name), _state.get("ears")
    if sess is None or ears is None:
        return {"ignored": "not ready"}
    x, _sr = sf.read(io.BytesIO(base64.b64decode(audio_b64.split(",", 1)[-1])), dtype="float32", always_2d=True)
    x = x.mean(axis=1)
    if len(x) < SR_IN * 0.4 or float(np.sqrt((x ** 2).mean())) < 0.004:
        return {"ignored": "too quiet"}
    if not _has_voice(x, SR_IN):
        _log(f"not a voice: {len(x) / SR_IN:.1f}s of sound ignored")
        return {"ignored": "no voice"}
    t0 = time.time()
    with _partial_lock:
        text = ears({"raw": x, "sampling_rate": SR_IN}, chunk_length_s=28, generate_kwargs={"language": "en", "task": "transcribe"})["text"].strip()
    _log(f"heard {text!r} in {time.time() - t0:.2f}s")
    reason = _not_words(sess, text, x)
    if reason:
        return {"ignored": reason}
    sess.voice_now = _voiceprint.signature(x, SR_IN)
    return {"text": text}


AGAIN = "\n\nYou were about to repeat something you have already said. Answer what was just said, in new words."
MAX_SAID = 4000  # characters of one message


def turn_stream(canonical_name: str, text: str | None, token: str | None = None, nudge: int | None = None,
                cancel: "threading.Event | None" = None, played: int | None = None, image: str | None = None, redo: bool = False):
    """One reply. Replies of a conversation run strictly one after another: a new one waits until the one it replaces has finished
    putting what it said into the history (a fraction of a second once it is stopped), so the two never edit the history at once."""
    if token != _owner["token"]:
        yield _ev(type="superseded")
        return
    sess = _sessions.get(canonical_name)
    if sess is None:
        yield _ev(type="error", message="Chat not started for this profile.")
        return
    got = sess.turn_lock.acquire(timeout=30)
    if not got:
        _log("the previous reply did not finish in time; going on")
    try:
        if cancel is not None and cancel.is_set():
            return  # dropped while it waited its turn: there is no one to answer
        sess.image = image
        text = text[:MAX_SAID] if text else text  # a pasted book would hold up the model for minutes
        _look(sess, image)
        if text and not nudge:
            _listen(sess, text)
        yield from _turn(sess, canonical_name, text, nudge, cancel, played, redo)
    finally:
        if got:
            sess.turn_lock.release()


def _stopped(sess, said: list[str]) -> None:
    """A reply was stopped (you said something newer, or closed the chat): keep what was handed to the page in the history, and remember
    it, so the next turn can keep only the part you really heard (see `played`)."""
    if said:
        sess.history.append({"role": "assistant", "content": " ".join(said)})
    sess.cut_said = list(said)
    _log(f"reply stopped after {len(said)} chunk(s)")


def _forget_last_line(sess) -> None:
    """The person says their last line was heard wrong: take it out, with the reply to it, and take no notes from it."""
    said = [i for i, m in enumerate(sess.history) if m["role"] == "user" and not m["content"].startswith("(")]
    if not said:
        return
    wrong = sess.history[said[-1]]["content"]
    del sess.history[said[-1]:]
    sess.learn_pending[:] = [x for x in sess.learn_pending if x[1] != wrong[:600]]


def _turn(sess, canonical_name: str, text: str | None, nudge: int | None, cancel: "threading.Event | None", played: int | None, redo: bool = False):
    last = sess.history[-1] if sess.history else None
    if sess.cut_said and played is not None and last and last["role"] == "assistant" and last["content"] == " ".join(sess.cut_said):
        # the last reply was stopped early and the page played only `played` of the sentences it had been handed: keep just those, so the
        # model does not think it said (or asked) something the person never heard; none heard means it said nothing
        if played > 0:
            last["content"] = " ".join(sess.cut_said[:played])
        else:
            sess.history.pop()
    sess.cut_said = []
    if redo:
        _forget_last_line(sess)
    sess.busy = True
    _stop_notes()
    prev_avatar = ""  # what it had just said before this turn, so a short answer ("June fifth") can be understood
    said: list[str] = []  # what has been handed to the page so far (tagged)
    chain = uuid.uuid4().hex[:8]  # names this reply: to the model, and to the renderer, which carries the face on from sentence to sentence
    cancel = cancel or threading.Event()  # set when the page hangs up (you said something new, or closed the chat): no more voice or video is made for it
    try:
        if nudge:
            text = None
        if not text and not nudge:
            yield _ev(type="done")
            return
        if nudge:
            # a private note to the model; it is not shown as something the person said
            ask_now = sess.curious.pop(0) if sess.curious and nudge != GREETING_NUDGE else ""  # something it is curious about goes first
            note = _nudge_prompt(nudge, canonical_name, sess.name, ask_now)
            known = _people.get(sess.person)
            if known and nudge == GREETING_NUDGE:
                note += f" You recognise who is there: say hello to {known['name']} by name."
            llm_history = sess.history + [{"role": "user", "content": note}]
        else:
            _log(f"answering {text!r}")
            _answer_guess(sess, text)
            if sess.history and sess.history[-1]["role"] == "assistant":
                prev_avatar = _TAG.sub("", sess.history[-1]["content"]).strip()
            if sess.history and sess.history[-1]["role"] == "user":
                sess.history.pop()  # the reply to it was dropped before it said anything: this message repeats it, plus what was added
            sess.history.append({"role": "user", "content": text})
            llm_history = sess.history
        query = f"{text or ''} {prev_avatar}" if text else " ".join(m["content"] for m in sess.history[-2:] if m["role"] == "user")
        # with no camera the chat opens by asking who is there, in these words (the model is not asked to write it)
        hello = ""
        if nudge == GREETING_NUDGE and not getattr(sess, "image", None) and not sess.person:
            hello = f"[happy] Hi, I'm {sess.name}. [interested] Who am I talking to today?"
            sess.asked_name = True
        elif text and not nudge and getattr(sess, "line", ""):
            hello, sess.line = sess.line, ""
        system, llm_history = _compose_prompt(sess, canonical_name, query, llm_history)
        t0 = time.time()
        # Overlap the work: the language model keeps writing while earlier sentences get their voice and video.
        jobs: "queue.Queue" = queue.Queue()

        def render_sentence(sent: str, mood: str, before, index: int, after: dict):
            if cancel.is_set():
                return sent, b"", "", mood, False
            t_a = time.time()
            try:
                wav = _speak(sess, sent, cancel)
            except _Cancelled:
                return sent, b"", "", mood, False
            if before is not None:  # videos are made in the order they are said: each one starts where the one before ended
                before.exception()
            # The video ends differently if another sentence follows. The first one does not wait long to find out, so it starts sooner:
            # if the reply is still being written by now, more is coming.
            known = after["known"].wait(0.3 if index == 0 else None)
            more = after["more"] if known else True
            t_b = time.time()
            if cancel.is_set():  # dropped while its voice was being made
                return sent, b"", "", mood, False
            vid = _talk_video_url(canonical_name, wav, chain=chain, index=index, more=int(more))
            _log(f"timing: sentence ready at +{t_a - t0:.1f}s | voice {t_b - t_a:.1f}s | video {time.time() - t_b:.1f}s | {sent[:40]!r}")
            return sent, wav, vid, mood, more

        def produce():
            try:
                with ThreadPoolExecutor(max_workers=2) as pool:
                    mood = "neutral"
                    before, index, last = None, 0, None

                    # people who run short phrases together ("flow") keep longer chunks, so their phrases are not cut apart
                    sizes = dict(first_min=30, first_max=60, later_min=50, later_max=110) if (getattr(sess, "voice_profile", None) or {}).get("flow") else {}
                    for attempt in (0, 1):  # a reply that only repeats earlier ones is not said: it is asked for once more
                        written = (w for w in [hello]) if hello else _llm_stream(
                            system + (AGAIN if attempt else ""), llm_history, temperature=1.0 if attempt else None,
                            image=getattr(sess, "image", None), rid=chain)
                        known = _people.get(sess.person)
                        tidied = tidy_stream(written, [m["content"] for m in llm_history if m["role"] == "assistant"],
                                             bool(nudge) or getattr(sess, "may_ask", True), known["name"] if known and nudge != GREETING_NUDGE else "", keep_repeats=bool(attempt))
                        try:
                            for sent in _sentences(tidied, **sizes):
                                if cancel.is_set():
                                    break
                                sent, mood = _split_mood(sent, mood)
                                sent = _fix_names(sess, _clean(sent))
                                if not sent:
                                    continue
                                if last:
                                    last["more"] = True
                                    last["known"].set()
                                last = {"known": threading.Event(), "more": False}
                                before = pool.submit(render_sentence, sent, mood, before, index, last)
                                index += 1
                                jobs.put(before)
                        finally:
                            written.close()  # if nobody is listening any more, the model stops writing
                            if last:
                                last["known"].set()
                        if index or cancel.is_set():
                            break
            except Exception as exc:
                jobs.put(exc)
            finally:
                jobs.put(None)

        threading.Thread(target=produce, daemon=True).start()
        while True:
            try:
                item = jobs.get(timeout=0.15)
            except queue.Empty:
                if cancel.is_set():  # you hung up while the next part was still being made: stop waiting for it
                    _stopped(sess, said)
                    return
                continue
            if item is None:
                break
            if isinstance(item, Exception):
                raise item
            sent, wav, video_url, mood, more = item.result()  # in order: sentence 2 never overtakes sentence 1
            said.append(f"[{mood}] {sent}")  # the tags stay in the history so the model keeps using them
            sess.__dict__.setdefault("recent_said", []).append((time.time(), sent))
            del sess.recent_said[:-12]
            yield _ev(type="say", text=sent, mood=mood, audio=base64.b64encode(wav).decode(), video_url=video_url, more=more)
            _log(f"said {sent!r} (+{time.time() - t0:.1f}s)")
        if not said and not cancel.is_set():
            # the model gave nothing to say: tell the page (it used to just go back to "your turn", with no reply and no explanation)
            _log("the chat model returned an empty reply")
            yield _ev(type="error", message="I lost my train of thought. Could you say that again?")
            return
        if nudge == GREETING_NUDGE and said:
            _introduced_this_run.add(canonical_name)
            m = _intro_marker(canonical_name)
            m.parent.mkdir(parents=True, exist_ok=True)
            m.write_text("introduced", encoding="utf-8")  # remembers that the very first meeting has happened
        if nudge:
            sess.history.append({"role": "user", "content": "(the person has just opened the chat)" if nudge == GREETING_NUDGE else "(neither of you said anything for a while)"})
        sess.history.append({"role": "assistant", "content": " ".join(said)})  # tagged
        sess.cut_said = list(said)  # the page may still drop sentences it has not played (see `played`)
        if text and not nudge and not getattr(sess, "doubt", False):
            _schedule_learning(sess, prev_avatar, text)
        yield _ev(type="done")
    except GeneratorExit:
        # the page hung up (you said something new, or closed the chat). Stop making voice and video for it, and keep what was actually handed over in the
        # history, so the next answer knows where the conversation got to.
        cancel.set()
        _stopped(sess, said)
        if text and not nudge and not getattr(sess, "doubt", False):
            _schedule_learning(sess, prev_avatar, text)
        raise
    except Exception as exc:  # surface to the page instead of a silent hang
        cancel.set()
        _log("ERROR", repr(exc))
        if getattr(exc, "code", None) == 503 or isinstance(exc, ConnectionError):  # a service restarting itself
            yield _ev(type="error", message="The voice is restarting. Give it a moment and say that again.")
        else:
            yield _ev(type="error", message=str(exc) if isinstance(exc, RuntimeError) else f"{type(exc).__name__}: {exc}")
    finally:
        if cancel.is_set():
            _llm_drop(chain)
        sess.busy = False
