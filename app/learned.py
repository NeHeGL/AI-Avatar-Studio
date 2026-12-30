"""What the avatar picks up on its own while talking: data/profiles/<name>/facts/learned.txt, one short fact per line.

Facts (what the person wrote) is the source of truth; this file is what the avatar noted in conversation, such as a birthday it was told or
something the person it talks to likes. The person can read and edit it. If the two ever disagree, Facts wins (the prompt says so, and a new
fact that contradicts Facts is never saved).
"""
from __future__ import annotations

import difflib
import json
import re
import threading
from pathlib import Path

MAX_LINES = 2000  # the whole file is searched before each reply and only the matching lines go into the prompt (see recall.py), so it can grow large
MAX_LINE_CHARS = 200
MAX_NEW_PER_TURN = 6

_lock = threading.Lock()
_news: dict[str, list[str]] = {}  # facts noted since the page last asked, so it can say "Noted: ..."


def path(name: str) -> Path:
    from app.storage import profile_dir

    return profile_dir(name) / "facts" / "learned.txt"


def _key(name: str) -> str:
    """The same person under any spelling of the name ("Jane Doe", "jane_doe") is one key."""
    from app.storage import profile_dir

    return profile_dir(name).name


def read(name: str) -> list[str]:
    try:
        return [l.strip() for l in path(name).read_text(encoding="utf-8").splitlines() if l.strip()]
    except OSError:
        return []


def write(name: str, lines: list[str]) -> list[str]:
    """Replace the whole file (the person edited it). Blank lines and exact repeats are dropped."""
    seen: set[str] = set()
    out: list[str] = []
    for l in lines:
        l = " ".join(str(l).split())[:MAX_LINE_CHARS]
        k = _norm(l)
        if l and k not in seen:
            seen.add(k)
            out.append(l)
    p = path(name)
    with _lock:
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("\n".join(out[-MAX_LINES:]) + ("\n" if out else ""), encoding="utf-8")
    return out[-MAX_LINES:]


def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", s.lower()).strip()


def add(name: str, facts: list[str], remove: list[str] | tuple = ()) -> list[str]:
    """Add new facts (skipping ones already there) and take out the lines in `remove`, which they replace. Returns the ones really added."""
    with _lock:
        had = read(name)
        have = [l for l in had if l not in remove]
        seen = {_norm(l) for l in have}
        added: list[str] = []
        for f in facts:
            f = " ".join(str(f).split())[:MAX_LINE_CHARS]
            if f and _norm(f) not in seen:
                seen.add(_norm(f))
                added.append(f)
        if added or len(have) != len(had):
            p = path(name)
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text("\n".join((have + added)[-MAX_LINES:]) + "\n", encoding="utf-8")
    note_news(name, added)
    return added


def note_news(name: str, added: list[str]) -> None:
    if added:
        with _lock:
            _news.setdefault(_key(name), []).extend(added)


def take_news(name: str) -> list[str]:
    with _lock:
        return _news.pop(_key(name), [])


_SYSTEM = (
    "You keep notes for an avatar. You read a short piece of conversation between the avatar and the person talking to it and keep only what a "
    "good friend would still remember weeks later. You answer with JSON only."
)
# signs that the person is putting something right. Deliberately narrow: a plain "no" or "not" is in much ordinary talk
_CORRECTION = re.compile(r"^\s*no\b|\b(wrong|actually|forget|spelled|spelt|i meant|correction|that's not|not anymore|no longer|moved|quit)\b|"
                         r"\b[a-z](?:[ \-.]+[a-z]\b){2,}", re.I)
_FILLER = set("the a an and or of to in on at is are was were has have had be been does did do not can with his her their he she they "
              "likes like loves love named name called person talking since little".split())


_SPELLED = re.compile(r"\b[A-Za-z](?:[ \-.]+[A-Za-z]\b){2,}")


def _join_spelled(text: str) -> str:
    """"B U S T E R" or "N-A-L-A" becomes "Buster (spelled out)", so the model copies the spelling exactly."""
    return _SPELLED.sub(lambda m: re.sub(r"[^A-Za-z]", "", m.group(0)).capitalize() + " (spelled out)", text)


def extract(ask, display: str, facts: str, learned: list[str], dialogue: list[tuple[str, str]], who: str = "") -> tuple[str, list[str], list[str]]:
    """Ask the chat model what to keep from this conversation. `ask(system, user)` returns the model's text; `dialogue` is [(avatar said,
    person said), ...]; `who` is the person's name when they are recognised. Returns (their name if they just said it, new notes, old notes
    that the new ones replace)."""
    said = " ".join(p for _a, p in dialogue)
    dialogue = [(a, _join_spelled(p)) for a, p in dialogue]
    convo = "\n".join(f'The avatar said: "{a}"\nThe person said: "{p}"' if a else f'The person said: "{p}"' for a, p in dialogue)
    noted = learned[-40:]
    subject = who or "The person I'm talking to"
    prompt = (
        f"The avatar plays {display}. " + (f"The person talking is {who}.\n\n" if who else "It does not know who is talking.\n\n") +
        f"WHAT THE AVATAR KNOWS (this is the truth, it outranks anything else):\n{facts.strip()[:2500] or '(nothing written)'}\n\n"
        f"NOTES SO FAR, numbered:\n{chr(10).join(f'{i}. {l}' for i, l in enumerate(noted, 1)) or '(nothing yet)'}\n\n"
        f"THE CONVERSATION:\n{convo}\n\n"
        'Answer with exactly this JSON: {"name": "", "add": [], "remove": []}\n'
        '- "name": the person\'s own name, ONLY if they said who they are in this conversation ("I\'m Sam", "my name is Sam", or answering '
        '"who are you?"). Otherwise "".\n'
        f'- "add": at most {MAX_NEW_PER_TURN} short sentences with lasting facts the PERSON stated: family, friends, pets, job, where they live, '
        f'birthday, history, real likes and dislikes, and WHAT SOMETHING OF THEIRS IS when they explain it (a nickname, their own word for a thing, what an object is). Start each with who it is about: "{subject}" for the person, "{display}" when they tell '
        "you about the life of the avatar. When the person says \"you\" or \"your\", they mean the avatar. One fact per sentence, so two pets are two sentences. NEVER note: what they are doing or holding right now, moods, plans for today, requests to the "
        "avatar, jokes, games, small talk, questions, news or facts about other famous people, or anything already known or noted. "
        "Most messages hold nothing worth keeping: then [].\n"
        '- "remove": numbers of the notes that are now wrong because the person corrected or updated them (a name heard wrong and then spelled '
        'out, a changed job). Put the corrected note in "add". A word marked (spelled out) is exactly right: copy its letters, and remove every note that has the earlier, misheard version of it.\n'
        "- Never add anything that CONTRADICTS what the avatar knows."
    )
    name, add, remove = parse_notes(ask(_SYSTEM, prompt))
    add = [f for f in (_whose(a, said, subject, display) for a in add) if f]
    # a name must come from their own words (spoken or spelled out), never from the notes
    if name and name.split()[0].lower() not in said.lower() and name.split()[0].lower() not in re.sub(r"(?<=\b\w)[ \-.]+(?=\w\b)", "", said.lower()):
        name = ""
    # the model is free with "remove" and will throw away notes that have nothing to do with what was said, so a note goes only when the
    # person was putting something right AND a new note is about the same thing
    gone = [noted[i - 1] for i in remove if 0 < i <= len(noted)]
    if not _CORRECTION.search(said):
        gone = []
    elif not re.search(r"\bforget\b", said, re.I):
        about = [_topic(x, who, display) for x in add]
        gone = [l for l in gone if any(_topic(l, who, display) & t for t in about)]
    gone += [l for l in _misheard(said, add, noted) if l not in gone]
    add = [a for a in add if not re.search(r"\b(is named|name is) " + re.escape(name or who or "\0") + r"\b", a, re.I)]
    return name, add, gone


_TO_AVATAR = re.compile(r"\b(you|your|yours|you're|you've)\b", re.I)
_OF_SELF = re.compile(r"\b(i|i'm|i've|i'd|my|me|mine|we|our)\b", re.I)


def _whose(fact: str, said: str, subject: str, display: str) -> str:
    """Put right a note filed under the person when they were talking about the avatar: "you have brown eyes" says nothing about their eyes.
    A small model gets this wrong, so it is checked against their own words. Returns "" for something they only asked."""
    if subject == display or not fact.startswith(subject):
        return fact
    words = _topic(fact, subject, display)
    hits = [s for s in re.findall(r"[^.?!]+[.?!]*", said) if words & _topic(s)]
    about = [re.sub(r"\bi (think|guess|mean|said|see|like|love)(?= (that )?(you|your)\b)", "", s, flags=re.I) for s in hits]
    if not about or not all(_TO_AVATAR.search(s) and not _OF_SELF.search(s) for s in about):
        return fact
    return "" if all(s.rstrip().endswith("?") for s in hits) else display + fact[len(subject):]


def _topic(line: str, *names: str) -> set[str]:
    """The words that say what a note is about."""
    skip = _FILLER | {w for n in names for w in n.lower().split()}
    return {w.rstrip("s") for w in re.findall(r"[a-z]{3,}", line.lower()) if w not in skip}


def _misheard(said: str, add: list[str], noted: list[str]) -> list[str]:
    """Notes holding a near miss of a word the person spelled out ("Busker" when they spell BUSTER). Only when a new note has the word
    spelled properly, so nothing is lost without a replacement."""
    spelled = {re.sub(r"[^a-z]", "", m.group(0).lower()) for m in _SPELLED.finditer(said)}
    spelled = {w for w in spelled if any(re.search(rf"\b{w}\b", a, re.I) for a in add)}
    return [l for l in noted if any(x != w and difflib.SequenceMatcher(None, x, w).ratio() >= 0.75
                                    for x in re.findall(r"[a-z]{3,}", l.lower()) for w in spelled)]


def parse_notes(raw: str) -> tuple[str, list[str], list[int]]:
    m = re.search(r"\{.*\}", raw, re.S)
    try:
        d = json.loads(m.group(0)) if m else {}
    except ValueError:
        d = {}
    name = d.get("name")
    name = " ".join(name.split()) if isinstance(name, str) and len(name.split()) <= 4 else ""
    add = parse(json.dumps(d.get("add") or []))
    remove = [int(n) for n in d.get("remove") or [] if str(n).isdigit()]
    return name, add, remove[:6]


def parse(raw: str) -> list[str]:
    m = re.search(r"\[.*\]", raw, re.S)
    if not m:
        return []
    try:
        items = json.loads(m.group(0))
    except ValueError:
        return []
    out = []
    for it in items if isinstance(items, list) else []:
        s = " ".join(str(it).split()).strip(" -•\"")
        if 6 <= len(s) <= MAX_LINE_CHARS:
            out.append(s)
    return out[:MAX_NEW_PER_TURN]


def curious(ask, display: str, new_facts: list[str], learned: list[str]) -> list[str]:
    """Follow-up questions the avatar would naturally wonder about after learning `new_facts`: what the new fact implies but does not say
    (a singer: what kind of music? a dog: its name? a trip: where?). Each is one short question spoken by the avatar to the person."""
    if not new_facts:
        return []
    prompt = (
        f"The avatar plays {display}. It has just learned:\n" + "\n".join("- " + f for f in new_facts) + "\n\n"
        f"WHAT IT ALREADY KNOWS:\n{chr(10).join('- ' + l for l in learned[-60:]) or '(nothing else)'}\n\n"
        "Think about what is NOT yet known but follows naturally from the new thing, the way a curious friend would wonder. "
        "Write up to 2 short questions the avatar could ask the person to find out more. Each is one plain sentence, spoken by the avatar in the "
        "first person to the person (\"What kind of music do you sing?\", \"What is your dog called?\"). If the new fact is about the avatar itself "
        f"(about {display}), the avatar can play along and ask the person what they imagine (\"So what kind of songs do I sing?\"). "
        "Never ask for something already known above. Answer with ONLY a JSON list of strings, [] if nothing is worth asking."
    )
    out = parse(ask(_SYSTEM, prompt))
    return [q for q in out if q.endswith("?")][:2]
