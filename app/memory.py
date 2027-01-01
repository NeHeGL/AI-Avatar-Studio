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
    by_voice = getattr(sess, "by_voice", False)
    if _YES.search(text) and (sess.face or by_voice):
        if sess.face:
            _people.named(p["name"], sess.face, None)
        for v in getattr(sess, "unheard", []):
            _people.add_voice(p["id"], v, confirmed=True)
        sess.told = sess.face is None
        sess.person, sess.face, sess.guess, sess.asked, sess.by_voice, sess.unheard = p["id"], None, None, False, False, []
        _log(f"confirmed: this is {p['name']}")
    elif _NO.search(text):
        sess.guess, sess.asked, sess.by_voice, sess.asked_name = None, False, False, False


_SAME_ONE = re.compile(r"\b(it'?s me|that'?s me|it is me|the same|really me|i am me)\b", re.I)
_SECOND_ONE = re.compile(r"\b(different|another|other one|new one)\b", re.I)


def _settle_dispute(sess: "Session", text: str) -> None:
    """The answer to "Are you a different {name}?". A yes starts their own record; "no, it's me" is believed for this chat, but the odd
    voice is not saved."""
    p, sess.dispute = _people.get(sess.dispute), None
    if not p:
        return
    same = _NO.search(text) or _SAME_ONE.search(text)
    if not same and (_YES.search(text) or _SECOND_ONE.search(text)):
        sess.person, sess.told, sess.face = _people.another(p["name"], sess.face), sess.face is None, None
        for v in sess.unheard:
            _people.add_voice(sess.person, v)
        sess.unheard = []
        _log(f"a second {p['name']}: given a record of their own")
    elif same:
        sess.person, sess.told, sess.trusted = p["id"], True, True


def _check_claim(sess: "Session", sig: list[float] | None) -> bool:
    """Do they sound like who they say they are? True when not, with the words to say so ready."""
    p = _people.get(sess.claim)
    if not p or sig is None:
        return False  # too little said to tell: the next thing they say is checked
    sess.claim = None
    like = _people.voice_like(p, sig)
    if like is not None and like < _people.VOICE_OTHER:
        sess.person, sess.told, sess.dispute, sess.doubt, sess.unheard = None, False, p["id"], True, [sig]
        sess.line = f"[puzzled] Hmm, you don't sound like {p['name']}. [interested] Are you a different {p['name']}?"
        _log(f"does not sound like {p['name']}")
        return True
    sess.person, sess.told, sess.face = p["id"], sess.face is None, None
    return False


def _listen(sess: "Session", text: str = "") -> None:
    """Check the voice of what was just said against who it is thought to be, and, with no face to go by, work out who it is."""
    sig, sess.voice_now = getattr(sess, "voice_now", None), None
    sess.doubt = False
    if getattr(sess, "dispute", None):
        _settle_dispute(sess, text)
        return
    camera = bool(getattr(sess, "image", None))
    if not (camera and sess.person and not getattr(sess, "told", False)):  # a face it knows needs no name to vouch for it
        sess.claim = _people.claimed(text) or getattr(sess, "claim", None)
        if _check_claim(sess, sig):
            return
    if sig is None or getattr(sess, "trusted", False):
        return
    camera = bool(getattr(sess, "image", None))
    pid, score = _people.match_voice(sig)
    seen = _people.get(getattr(sess, "stranger", None))
    if seen and (_people.voice_like(seen, sig) or 0.0) >= _people.VOICE_ASK:  # the one the camera knows is talking again
        sess.person, sess.told, sess.face, sess.stranger, sess.unheard, sess.held = seen["id"], False, None, None, [], []
    p = _people.get(sess.person)
    if p:
        like = _people.voice_like(p, sig)
        if like is None or like >= _people.VOICE_ASK:
            _people.add_voice(p["id"], sig)
            sess.voice_misses = 0
            return
        other = pid != p["id"] and score >= _people.VOICE_SURE  # it is clearly somebody we know
        if camera and other:  # the camera shows one person, but somebody else we know is talking
            sess.person, sess.told, sess.stranger, sess.voice_misses, sess.held = pid, True, p["id"], 0, []
            return
        if not other and like >= _people.VOICE_OTHER:
            return
        sess.voice_misses += 1
        sess.doubt = True
        _log(f"that did not sound like {p['name']}")
        if camera:
            if like < _people.VOICE_OTHER or sess.voice_misses >= 2:  # somebody else is talking, whoever the camera shows
                sess.person, sess.told, sess.stranger, sess.held, sess.unheard = None, False, p["id"], [], [sig]
                sess.voice_misses, sess.doubt = 0, False  # what they say is theirs: a name in it gets them a record
                sess.line = f"[puzzled] Hang on, that doesn't sound like {p['name']}. [interested] Who's talking?"
            return
        if not (other or sess.voice_misses >= 2):
            return  # one odd moment is not a new person
        sess.person, sess.told, sess.held, sess.asked_name, sess.doubt, sess.voice_misses = None, False, [], False, False, 0
    known = score >= _people.VOICE_ASK
    if camera:
        if known and sess.face and not sess.guess:  # a face it does not know, with a voice it does
            sess.guess, sess.asked, sess.by_voice, sess.unheard = pid, False, True, [sig]
        else:
            sess.unheard = (sess.unheard + [sig])[-4:]
    elif score >= _people.VOICE_SURE:
        sess.person, sess.told, sess.guess, sess.asked, sess.by_voice, sess.unheard = pid, True, None, False, False, []
        _people.add_voice(pid, sig)
    else:
        sess.unheard = (sess.unheard + [sig])[-4:]
        if known and sess.guess != pid:
            sess.guess, sess.asked, sess.by_voice = pid, False, True


def _look(sess: "Session", image: str | None) -> None:
    """Who is at the camera now. No face in the picture changes nothing; no camera means it does not know who is there."""
    if not image:
        if not getattr(sess, "told", False):  # a name they gave holds for the chat; a face seen earlier does not
            sess.person = None
        sess.face, sess.seen = None, None
        if not getattr(sess, "by_voice", False):
            sess.guess, sess.asked = None, False
        return
    try:
        sig = _people.signature(image)
        if sig is None:
            return
        if getattr(sess, "stranger", None):  # a face that passes for the one not talking says nothing about who is
            near, score = _people.match(sig)
            if near == sess.stranger and score >= _people.SAME:
                sess.seen = sig
                return
        pid = _people.identify(sig)
        before, sess.seen, sess.told = sess.seen, sig, False
        somebody_else = before is not None and sum(a * b for a, b in zip(before, sig)) < _people.OTHER
        if somebody_else or (pid and sess.person and pid != sess.person):
            sess.held, sess.unheard = [], []  # what the last one said is not about this one
        # somewhat like the last person for a look or two is a bad angle; for longer, it is somebody who looks like them (their child)
        sess.misses = 0 if pid else getattr(sess, "misses", 0) + 1
        if pid:
            sess.person, sess.face = pid, None
        elif sess.person is None or sess.misses >= 3 or _people.match(sig)[1] < _people.OTHER:
            sess.person, sess.face = None, sig
            near, score = _people.match(sig)  # somewhat alike: worth asking rather than guessing
            near = near if score >= 0.30 else None
            if near or not getattr(sess, "by_voice", False):  # a guess already asked about stays asked, so a "yes" counts
                sess.asked = sess.asked and near == sess.guess
                sess.guess, sess.by_voice = near, False
    except Exception as exc:
        _log("could not look for a known face:", exc)


def _who_prompt(sess: "Session", query: str, budget: int) -> str:
    p = _people.get(sess.person)
    if p:
        first = sess.person not in sess.greeted
        sess.greeted.add(sess.person)
        how = "you know them by name or voice" if getattr(sess, "told", False) else "you recognise their face"
        text = (f"WHO IS WITH YOU: {how}. It is {p['name']}." +
                (f" Greet them by name now (\"Hi {p['name']}\")." if first else " Use their name now and then, not in every reply."))
        notes = _recall.select(p["notes"], query, budget, prefer_recent=True)
        if notes:
            text += " You already know all of this, so do not ask them about it as if you did not."
            text += (f"\nWhat {p['name']} has told you about THEIR OWN life (these are {p['name']}'s memories, not yours; to them say "
                     f"\"your\", never \"my\"):\n- " + "\n- ".join(notes))
        return text
    guess = _people.get(sess.guess)
    if guess and (sess.face or getattr(sess, "by_voice", False)):
        sess.asked = True
        return (f"WHO IS WITH YOU: this seems to be {guess['name']}, but you are not sure. Unless they have just answered, ask \"Are you "
                f"{guess['name']}?\" Ask once.")
    if sess.face:
        return ("WHO IS WITH YOU: a face you do not know. Unless they have just told you their name, ask who they are, in a friendly few words. "
                "Ask once; if they do not say, carry on.")
    if not getattr(sess, "image", None) and not getattr(sess, "asked_name", True):
        sess.asked_name = True
        return ("WHO IS WITH YOU: you do not know, your camera is off. Unless they have just told you their name, ask who you are talking "
                "to, in a friendly few words. Ask once; if they do not say, carry on.")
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


# talk that hurts: no joke or tease is pushed on it, and it stays gentle for a few exchanges. The reply model gets words and a picture, not the tone
_HEAVY = re.compile(r"\b(miss(ing)? (you|him|her|them|my|having|dad|mom)|died|dead|death|passed away|funeral|grave|cancer|hospital|sad|lonely|"
                    r"crying|cried|depress\w+|hurts|(hard|rough|bad) (day|time|week|year)|worried|scared|anxious|griev\w+|grief|lost my)\b", re.IGNORECASE)
_TENDER = ("(This is a tender moment for them. Be warm, quiet and sincere: answer what they feel and let them talk. No jokes, no teasing, "
           "no remarks about how they look or their room. Do not mention this note.)")


def _is_tender(history: list[dict]) -> bool:
    """Something in the last few things they said hurts. Notes in brackets are the program's words, not theirs."""
    theirs = [h["content"] for h in history if h["role"] == "user" and not h["content"].startswith("(")]
    return any(_HEAVY.search(t) for t in theirs[-3:])


# "you have a dog named Rex too?": left alone, the small model goes along with its own slip and says yes
_MIXUP = ("({name} is part of THEIR life, not yours. If you spoke of it as yours, that was a slip: say you got mixed up, and that it is "
          "theirs. Do not mention this note.)")


def _their_name_as_yours(sess: "Session", said: str) -> str:
    """A name from their own notes ("Rex") that they are asking the avatar about as if it were the avatar's too, else ""."""
    p = _people.get(sess.person)
    if not p or not re.search(r"\b(you have|you had|you got|you've got|do you|did you|your)\b", said, re.IGNORECASE):
        return ""
    theirs = {w for n in p["notes"] for w in re.findall(r"(?<=[a-z,] )[A-Z][a-z]{2,}", n)} - set(p["name"].split())
    return next((w for w in sorted(theirs) if re.search(rf"\b{w}\b", said)), "")


# "he works at a garage", answering a question about their brother: the small model hears "you work at a garage?"
_RELATIVE = re.compile(r"\b(brother|sister|mom|mum|mother|dad|father|son|daughter|wife|husband|girlfriend|boyfriend|partner|friend|boss|grandma|grandpa)\b", re.I)
_SOMEONE_ELSE = "(\"{word}\" means their {who}, not them and not you. Answer about their {who}. Do not mention this note.)"


def _about_someone_else(history: list[dict], said: str) -> str:
    """The note for "he ..." or "she ..." when the talk just before was about a relative or friend, else ""."""
    m = re.match(r"\W*(?:(?:oh|well|yeah|yes|no|um|uh)\W+)*(he|she)\b", said, re.I)
    for h in reversed(history[-4:-1]) if m else []:
        found = _RELATIVE.findall(h["content"].split("\n(")[0])
        if found:
            return _SOMEONE_ELSE.format(word=m.group(1).capitalize(), who=found[-1].lower())
    return ""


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
    # old notes about "the person I'm talking to" were about whoever it was then, not necessarily who is here now
    learned = [l for l in learned if not l.startswith("The person I'm talking to")]
    system = _build_system(sess.name, facts, sess.brief, learned)
    if who:
        system += "\n" + who
    if getattr(sess, "image", None):
        system = system.replace(NO_SIGHT, SIGHT)
    history_budget = LLM_CTX - _recall.tokens_est(system) - LLM_NUM_PREDICT - 200
    history = _recall.fit_history(_asked_again(history), history_budget)
    tender = _is_tender(history)
    sess.may_ask = True
    said = history[-1]["content"] if history and history[-1]["role"] == "user" else "("
    # the notes that open a chat or break a silence (in brackets) already say what to do. A question to the avatar is left to be answered
    name = "" if said.startswith("(") else _their_name_as_yours(sess, said)
    if name or (tender and history and history[-1]["role"] == "user"):  # tender also covers questions and the nudges that break a silence
        sess.may_ask = False
        history = history[:-1] + [{"role": "user", "content": f"{said}\n{_MIXUP.format(name=name) if name else _TENDER}"}]
    elif not said.startswith("("):
        image = getattr(sess, "image", None)
        note, sess.may_ask = ("", False) if _is_request(said) else reply_move(bool(image))
        note = _about_someone_else(history, said) or note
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
                # a name nothing like the one on record is somebody else (a child taken for a parent), not a correction of the spelling
                other = bool(person) and difflib.SequenceMatcher(None, name.lower(), who.lower()).ratio() < 0.6
                if other:
                    facts = [re.sub(rf"\b{re.escape(who)}\b", lambda _: name, f) for f in facts]
                    gone, face = [], getattr(sess, "seen", None)
                new_id = _people.named(name, face, None if other else pid)
                if new_id:
                    if new_id != pid:
                        _log(f"now knows this face as {name}")
                        sess.greeted.add(new_id)
                        if other or sess.face is face:
                            sess.person, sess.face = new_id, None
                            sess.told = face is None
                    for v in getattr(sess, "unheard", []):  # how they sounded before they gave their name
                        _people.add_voice(new_id, v)
                    sess.unheard = []
                    pid = new_id
                    facts = [f.replace("The person I'm talking to", name) for f in facts]
            person = _people.get(pid)
            # with a known person, only facts about the avatar go in its own notes; the rest belongs to that person
            theirs = [f for f in facts if not f.startswith(sess.name)]
            if person:  # with what they said before giving their name
                theirs = [f.replace("The person I'm talking to", person["name"]) for f in getattr(sess, "held", []) + theirs]
                sess.held = []
            else:  # kept until the name is known
                sess.held = (getattr(sess, "held", []) + theirs)[-20:]
                theirs = []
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
                    now = _people.get(pid)  # with everything known about them, so it does not ask what it has been told
                    qs = _learned.curious(_ask_notes, sess.name, added, known_learned + (now["notes"] if now else []))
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
