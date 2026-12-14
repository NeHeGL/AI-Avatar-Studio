"""What the avatar remembers: who is at the camera, what goes into a reply's prompt, and notes taken from what was said."""
from __future__ import annotations

import difflib
import re
import threading
import uuid

from app import learned as _learned, people as _people, recall as _recall
from app.llm import LLM_CTX, LLM_NUM_PREDICT, _llm_drop, _llm_stream, _log
from app.prompts import NO_SIGHT, SIGHT, _build_system, reply_move
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from app.chat import Session


_YES = re.compile(r"^\W*(yes|yeah|yep|yup|i am|that's me|it's me|correct|sure)\b", re.I)
_NO = re.compile(r"^\W*(no|nope|nah|not)\b", re.I)


def _answer_guess(sess: "Session", text: str) -> None:
    """The reply to "Are you {name}?". A yes joins this view of the face to that person, so next time there is no need to ask."""
    p = _people.get(sess.guess) if sess.asked else None
    if not p:
        return
    if _YES.search(text) and sess.face:
        _people.named(p["name"], sess.face, None)
        sess.person, sess.face, sess.guess, sess.asked = p["id"], None, None, False
        _log(f"confirmed: this is {p['name']}")
    elif _NO.search(text):
        sess.guess, sess.asked = None, False


def _look(sess: "Session", image: str | None) -> None:
    """Who is at the camera now. No face in the picture changes nothing; no camera means it does not know who is there."""
    if not image:
        sess.person, sess.face, sess.guess, sess.asked = None, None, None, False
        return
    try:
        sig = _people.signature(image)
        if sig is None:
            return
        pid = _people.identify(sig)
        if pid:
            sess.person, sess.face = pid, None
        elif sess.person is None or _people.match(sig)[1] < _people.OTHER:
            sess.person, sess.face = None, sig
            near, score = _people.match(sig)  # somewhat alike: worth asking rather than guessing
            sess.guess, sess.asked = (near if score >= 0.30 else None), False
    except Exception as exc:
        _log("could not look for a known face:", exc)


def _who_prompt(sess: "Session", query: str, budget: int) -> str:
    p = _people.get(sess.person)
    if p:
        first = sess.person not in sess.greeted
        sess.greeted.add(sess.person)
        text = (f"WHO IS WITH YOU: you recognise their face. It is {p['name']}." +
                (f" Greet them by name now (\"Hi {p['name']}\")." if first else " Use their name now and then, not in every reply."))
        notes = _recall.select(p["notes"], query, budget, prefer_recent=True)
        if notes:
            text += f"\nWhat you remember about {p['name']}:\n- " + "\n- ".join(notes)
        return text
    guess = _people.get(sess.guess)
    if sess.face and guess:
        sess.asked = True
        return (f"WHO IS WITH YOU: this looks like {guess['name']}, but you are not sure. Unless they have just answered, ask \"Are you "
                f"{guess['name']}?\" Ask once.")
    if sess.face:
        return ("WHO IS WITH YOU: a face you do not know. Unless they have just told you their name, ask who they are, in a friendly few words. "
                "Ask once; if they do not say, carry on.")
    return ""


def _asked_again(history: list[dict]) -> list[dict]:
    """Leave out earlier rounds of what is being asked now. Shown its old answer to the same question, the model copies it word for word,
    so a weak first answer ("Hollywood career, huh?") came back every time it was asked again."""
    if not history or history[-1]["role"] != "user":
        return history
    words = lambda t: " ".join(re.findall(r"[a-z0-9']+", t.lower()))  # noqa: E731
    sentences = lambda m: [w for w in map(words, re.split(r"[.?!]+", m["content"])) if len(w.split()) >= 4]  # noqa: E731
    now, asked, out, skipping = words(history[-1]["content"]), sentences(history[-1]), [], False
    for m in history[:-1]:
        if m["role"] == "user":
            # the same question, also with something said around it ("And another thing. Tell me about ...")
            skipping = any(a in now or any(b in a or difflib.SequenceMatcher(None, a, b).ratio() > 0.85 for b in asked) for a in sentences(m))
        if not skipping:
            out.append(m)
    return out + history[-1:]


# a question, or being asked to do something: it gets a straight answer, with no note pulling the reply somewhere else
_REQUEST = re.compile(r"\?|^\W*(?:(?:ok(?:ay)?|so|well|hey|and|now)\W+)*(?:please|can|could|would|will|what|why|how|who|when|where|which|do|does|did|are|is|have|"
                      r"tell|sing|say|give|show|describe|explain|read|count|pretend|let'?s|i (?:want|need|would like|'d like) you to)\b", re.IGNORECASE)


# asking about what it sees. With the camera off it is reminded at that very question: earlier talk in the chat may have described things
_SIGHT_ASK = re.compile(r"\b(?:(?:can|do) you see|what (?:can|do) you see|can you tell what|look at (?:me|this)|what am i (?:wearing|holding|doing)|how do i look)\b", re.IGNORECASE)
_BLIND = "(Your camera is off: you cannot see anything right now. Say so, and do not describe anything. Do not mention this note.)"


def _is_request(said: str) -> bool:
    return bool(_REQUEST.search(said))


def _compose_prompt(sess: "Session", canonical_name: str, query: str, history: list[dict]) -> tuple[str, list[dict]]:
    """The system prompt and the conversation for THIS reply, fitted into the chat model's window. Facts and AI Learned of any length are searched
    for what matters to `query` (on the processor, no graphics memory); short ones go in whole. The conversation gets what is left, oldest first to go."""
    fixed = _build_system(sess.name, "", sess.brief, [])
    room = LLM_CTX - _recall.tokens_est(fixed) - LLM_NUM_PREDICT - 200  # 200: the chat format's own markers and a safety margin
    learned_budget = max(150, min(450, room // 5))
    facts_budget = max(250, min(1100, room - learned_budget - 700))  # the conversation keeps at least about 700 tokens
    # notes that fit go in exactly as written; longer ones are searched for what matters to this message
    facts = sess.notes if _recall.tokens_est(sess.notes) <= facts_budget else chr(10).join(_recall.select(_recall.split_chunks(sess.notes), query, facts_budget, core_words=100))
    learned = _recall.select(_learned.read(canonical_name), query, learned_budget, prefer_recent=True)
    who = _who_prompt(sess, query, learned_budget)
    if sess.person or sess.face:  # notes about "the person I'm talking to" were about whoever it was then, not necessarily who is here now
        learned = [l for l in learned if not l.startswith("The person I'm talking to")]
    system = _build_system(sess.name, facts, sess.brief, learned)
    if who:
        system += "\n" + who
    if getattr(sess, "image", None):
        system = system.replace(NO_SIGHT, SIGHT)
    history_budget = LLM_CTX - _recall.tokens_est(system) - LLM_NUM_PREDICT - 200
    history = _recall.fit_history(_asked_again(history), history_budget)
    sess.may_ask = True
    said = history[-1]["content"] if history and history[-1]["role"] == "user" else "("
    # the notes that open a chat or break a silence (in brackets) already say what to do. A question to the avatar is left to be answered
    if not said.startswith("("):
        image = getattr(sess, "image", None)
        note, sess.may_ask = ("", False) if _is_request(said) else reply_move(bool(image))
        if not image and _SIGHT_ASK.search(said):
            note = _BLIND
        if who and "ask" in who.split("WHO IS WITH YOU", 1)[-1]:
            sess.may_ask = True  # it has been told to ask who this is
        elif note:
            history = history[:-1] + [{"role": "user", "content": f"{said}\n{note}"}]
    return system, history# ---- what it learns on its own: read what the person said for lasting facts, a few seconds after the reply, never while a reply is being made
LEARN_DELAY_S = 4.0
_learn_lock = threading.Lock()


_asking = ""  # the id of the note-taking request the model has now
_interrupted: set[str] = set()


class _Interrupted(Exception):
    """A reply was wanted while notes were being taken: the reply goes first, the notes are taken afterwards."""


def _stop_notes() -> None:
    """There is a reply to write: the model gives up any note it is taking (you would wait for it otherwise)."""
    rid = _asking
    if rid:
        _interrupted.add(rid)
        _llm_drop(rid)


def _ask_notes(system: str, user: str) -> str:
    global _asking
    _asking = rid = "notes-" + uuid.uuid4().hex[:8]
    try:
        said = "".join(_llm_stream(system, [{"role": "user", "content": user}], temperature=0.1, max_tokens=250, rid=rid))
    finally:
        _asking = ""
    if rid in _interrupted:
        _interrupted.discard(rid)
        raise _Interrupted()
    return said


def _schedule_learning(sess: "Session", prev_avatar: str, said: str) -> None:
    sess.learn_pending.append((prev_avatar[-300:], said[:600], sess.person, sess.face))
    del sess.learn_pending[:-4]
    _learn_later(sess, LEARN_DELAY_S)


def _learn_later(sess: "Session", delay: float) -> None:
    t = threading.Timer(delay, _learn_now, (sess,))
    t.daemon = True
    t.start()


def _learn_now(sess: "Session") -> None:
    if sess.busy and sess.learn_retries < 12:  # a new reply is being made: wait, so taking notes never slows it down
        sess.learn_retries += 1
        _learn_later(sess, 3.0)
        return
    sess.learn_retries = 0
    if not _learn_lock.acquire(blocking=False):
        return
    try:
        pending, sess.learn_pending = sess.learn_pending[:], []
        if not pending:
            return
        try:
            # one person at a time: what somebody else said stays for the next round
            pid, face = pending[-1][2], pending[-1][3]
            mine = [(a, p) for a, p, who, _f in pending if who == pid]
            if len(mine) < len(pending):
                sess.learn_pending = [x for x in pending if x[2] != pid] + sess.learn_pending
                _learn_later(sess, 1.0)
            person = _people.get(pid)
            who = person["name"] if person else ""
            query = " ".join(p for _a, p in mine)
            known_facts = "\n".join(_recall.select(_recall.split_chunks(sess.notes), query, 600, core_words=60))
            own = person["notes"][-25:] if person else []
            known_learned = _recall.select(_learned.read(sess.canonical), query, 350, prefer_recent=True)
            name, facts, gone = _learned.extract(_ask_notes, sess.name, known_facts, known_learned + own, mine, who)
            if name:
                new_id = _people.named(name, face, pid)
                if new_id:
                    if new_id != pid:
                        _log(f"now knows this face as {name}")
                        sess.greeted.add(new_id)
                        if sess.face is face:
                            sess.person, sess.face = new_id, None
                    pid = new_id
                    facts = [f.replace("The person I'm talking to", name) for f in facts]
            person = _people.get(pid)
            # with a known person, only facts about the avatar go in its own notes; the rest belongs to that person
            theirs = [f for f in facts if person and not f.startswith(sess.name)]
            added = _people.change_notes(pid, gone, theirs) if person else []
            _learned.note_news(sess.canonical, added)
            # this avatar's own notes hold only what is about the avatar: without knowing who is talking, a note about them would be filed
            # where the other avatars cannot see it, and against whoever sits there next
            added += _learned.add(sess.canonical, [f for f in facts if f.startswith(sess.name)], gone)
            if gone:
                _log(f"replaced: {gone}")
            _log(f"noted {len(added)} new thing(s): {added}" if added else "nothing new to note")
            if added:
                try:  # what it would now like to know: asked later, when it is quiet
                    qs = _learned.curious(_ask_notes, sess.name, added, known_learned)
                    sess.curious = (sess.curious + [q for q in qs if q not in sess.curious])[-4:]
                    if qs:
                        _log(f"wants to ask: {qs}")
                except Exception as exc:
                    _log("could not think of questions:", exc)
        except _Interrupted:
            sess.learn_pending = [x for x in pending if x[2] == pid] + sess.learn_pending
            _learn_later(sess, LEARN_DELAY_S)
        except Exception as exc:  # taking notes is a bonus: never let it break the chat
            _log("could not take notes:", exc)
    finally:
        _learn_lock.release()
