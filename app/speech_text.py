"""Plain text work on what was heard and what will be said: noise and echo detection, cutting a reply into sentences and moods."""
from __future__ import annotations

import difflib
import os
import re
import time


# Things speech models "hear" in silence or noise.
PHANTOMS = {
    "you", "thank you", "thanks", "thank you.", "thanks for watching", "thank you for watching", "bye", "bye.",
    "okay", "ok", "oh", "uh", "um", "hmm", "mm", "mmm", "mhm", "the", "so", "yeah", "i'm sorry", "bye-bye", ".", "...",
}


def _is_phantom(text: str, loud: bool = False, seconds: float = 0.0) -> bool:
    """Speech models invent text from silence or noise: a stock phrase, or the same short sentence repeated over and over.
    loud=True means the recording has the level of real speech: then a repeated phrase is a PERSON repeating it ("hello world" ten times),
    not an invention, so only the stock phrases and nonsense are rejected."""
    norm = lambda t: t.lower().strip(" .!?,")  # noqa: E731
    stock = {norm(p) for p in PHANTOMS}
    if len(text) < 2 or norm(text) in stock or norm(text) in ("a", "an", "the", "and"):
        return True
    if seconds > 1.0 and len(re.findall(r"[a-z']+", text.lower())) / seconds > 5.5:
        return True  # nobody speaks that fast: the listening model is looping ("you you you you...")
    parts = [norm(x) for x in re.split(r"[.!?]+", text) if norm(x)]
    if parts and all(x in stock for x in parts):
        return True  # only stock phrases, however loud ("Thank you. Thank you. Bye-bye.")
    if len(parts) >= 4 and len(set(parts)) == 1 and len(parts[0].split()) == 1:
        return True  # one word said over and over, however loud ("Nice. Nice. Nice. Nice.")
    if loud:
        return False
    if len(parts) >= 3 and len(set(parts)) <= max(1, len(parts) // 4):  # one phrase repeated
        return True
    words = re.findall(r"[a-z']+", text.lower())
    return len(words) >= 8 and len(set(words)) <= 3
SENT_END = re.compile(r"(?<=[.!?])\s+")
_ABBREV = re.compile(r"\b(?:Dr|Mr|Mrs|Ms|Prof|St|Sr|Jr|vs|etc|No|a\.m|p\.m|e\.g|i\.e|[A-HJ-Z])\.$")  # [A-HJ-Z]: an initial, as in "Franklin D. Roosevelt" or "U.S."
CLAUSE_END = re.compile(r"[,;:—–]\s|[—–](?=[A-Za-z])")  # (a dash is often written with no spaces)
_CONJ = re.compile(r"\s(?=(?:and|but|because|when|while|which|then|if|where|although|though|before|after|until|unless)\b)", re.I)


# a chunk must never END on one of these: the sentence is obviously unfinished there ("... one of the" / "... going to")
_DANGLING = {"a", "an", "the", "to", "of", "in", "on", "at", "for", "with", "from", "by", "my", "your", "his", "her", "our", "their", "its",
             "i", "we", "you", "he", "she", "they", "it", "is", "are", "was", "were", "be", "been", "am", "do", "did", "does", "have", "has",
             "had", "not", "no", "very", "just", "really", "so", "that", "this", "these", "those", "some", "any", "than", "as", "into", "about"}


def _sentences(tokens, first_min=14, first_max=38, later_min=34, later_max=80):
    """Split a token stream into speakable chunks, sized for a voice that works slower than real time.

    The FIRST chunk is short, so the first sound comes early: it ends at a natural pause (comma, dash, sentence end) once it has `first_min`
    characters, or, if the sentence runs on, before a joining word ("and", "but", "because"...) once it passes `first_max`. Later chunks
    are medium (`later_min`..`later_max`): a long chunk leaves a long silence while its voice is made, and every chunk is its own video, so
    they are not made too short either. Lengths ignore the [mood] tags. Chunks only ever end at a natural pause, so the voice sounds the same."""
    vis = lambda t: len(_TAG.sub("", t).strip())

    def cut(buf: str, first: bool):
        """Index to cut `buf` at (the text before it is spoken now), or None to wait for more words."""
        lo, hi = (first_min, first_max) if first else (later_min, later_max)
        end_min = 14 if first else 18  # a sentence end is the most natural place to cut, so it needs less text than a comma does
        ends = [m.end() for m in SENT_END.finditer(buf) if vis(buf[: m.start()]) >= end_min and not _ABBREV.search(buf[: m.start()].strip())]
        if ends and vis(buf[: ends[0]]) <= hi:
            return ends[0]
        # no sentence end yet, or a long sentence: cut it up, as one long piece is a long silence while its voice and face are made
        for m in CLAUSE_END.finditer(buf):  # a comma / dash: a natural pause, if the text before it is long enough and the sentence is not about to end
            if vis(buf[: m.end()]) >= lo and not _ABBREV.search(buf[: m.end()].strip()):
                rest = buf[m.end():]
                if not SENT_END.search(rest) or vis(rest) > 12:
                    return m.end()
        if vis(buf) >= hi:  # no pause yet and the sentence runs on: break before a joining word, else wait
            for m in reversed(list(_CONJ.finditer(buf))):
                left = _TAG.sub("", buf[: m.start()]).strip()
                last = re.sub(r"[^a-z']", "", left.split()[-1].lower()) if left.split() else ""
                joiner = buf[m.end():].split(None, 1)[0].lower() if buf[m.end():].split() else ""
                # "or" is never a break (it joins the things in a list: "rocks or fossils"); "and" only after a full clause, never a short phrase
                if joiner == "and" and len(left.split()) < 8:
                    continue
                if vis(left) >= lo and last not in _DANGLING and (not ends or m.start() < ends[0] - 25):
                    return m.start() + 1
        return ends[0] if ends else None

    buf, first = "", True
    for tok in tokens:
        buf += tok
        while True:
            at = cut(buf, first)
            if at is None:
                break
            piece, buf = buf[:at].strip(), buf[at:].lstrip()
            if piece:
                yield piece
            first = False
    if buf.strip():
        yield buf.strip()
EMOTIONS = ("happy", "amused", "surprised", "interested", "puzzled", "concerned", "thoughtful", "playful", "neutral")
_TAG = re.compile(r"\[\s*([A-Za-z]+)\s*\]\s*")


def _split_mood(sent: str, last: str = "neutral") -> tuple[str, str]:
    """The reply model starts each sentence with a mood tag like [amused]. Returns (sentence without tags, mood).
    If the tag is missing, a few cheap cues guess it, otherwise the previous mood carries on."""
    mood = ""
    for m in _TAG.finditer(sent):
        if m.group(1).lower() in EMOTIONS:
            mood = m.group(1).lower()
            break
    text = _TAG.sub("", sent).strip()
    if not mood:
        low = text.lower()
        if re.search(r"\b(ha(ha)+|lol|funny|hilarious|joke)\b", low):
            mood = "amused"
        elif re.search(r"\b(wow|no way|seriously|what the|oh my|really\?)", low) or low.endswith("?!"):
            mood = "surprised"
        elif re.search(r"\b(sorry|sad|unfortunately|that sucks|i'm afraid)\b", low):
            mood = "concerned"
        elif re.search(r"\b(hmm+|let me think|i guess|maybe)\b", low):
            mood = "thoughtful"
        elif text.endswith("?"):
            mood = "interested"
        else:
            mood = last
    return text, mood


def _echo_words(s: str) -> list[str]:
    """Words for comparing speech with speech: lower case, no punctuation, contractions spelled out ("I'm" = "i am")."""
    s = s.lower().replace("’", "'")
    for a, b in (("won't", "will not"), ("can't", "can not"), ("n't", " not"), ("'m", " am"), ("'re", " are"), ("'ve", " have"),
                 ("'ll", " will"), ("'d", " would"), ("'s", " is")):
        s = s.replace(a, b)
    return re.sub(r"[^a-z0-9 ]+", " ", s).split()


def _is_echo(sess, heard: str) -> bool:
    """True if what the microphone 'heard' is the avatar's own recent speech coming back through the speakers.

    The microphone is ignored while it talks, so this only catches the tail of its voice fading out of the room. Its words are
    transcribed accurately and we know every sentence it made: a long, nearly exact repeat of them is its echo. (A short reply that
    repeats its words is a person answering, so it is kept.) A short phrase must match in one unbroken run: "What would you make?" is not an
    echo of "What kind of things would you make?". And what is heard a second time is a person saying it again: an echo does not come back."""

    now = time.time()
    recent = [t for ts, t in getattr(sess, "recent_said", []) if now - ts < 90]
    h = _echo_words(heard)
    if not recent:
        return False
    spans = [_echo_words(r) for r in recent]
    spans += [sum(spans[i:i + 3], []) for i in range(len(spans))]  # a phrase may run across two sentences
    if len(h) < 3:
        return False
    before, when = getattr(sess, "last_echo", (None, 0.0))
    if h == before and now - when < 60:
        return False
    need = 0.85 * len(h)
    for r in spans:
        sm = difflib.SequenceMatcher(None, h, r, autojunk=False)
        blocks = sm.get_matching_blocks()
        matched = sum(b.size for b in blocks)
        longest = max((b.size for b in blocks), default=0)
        if matched >= need and longest >= (need if len(h) < 7 else 3):
            sess.last_echo = (h, now)
            return True
    return False


# what the model sometimes writes as something it does, not says: "*smiles*", "(chuckles softly)"
_ACTION = (r"(?:laughs?|laughing|chuckles?|chuckling|smiles?|smiling|grins?|grinning|sighs?|winks?|winking|nods?|nodding|pauses?|pausing"
           r"|shrugs?|giggles?|gasps?|clears (?:my |their )?throat|leans? (?:in|back|closer|forward))")
_STAGE = re.compile(rf"\*\s*{_ACTION}\b[^*]{{0,60}}\*|\(\s*(?:{_ACTION}\b|note\s*:)[^)]{{0,200}}\)", re.I)
_EMOJI = re.compile("[\U0001F000-\U0001FAFF\u2600-\u27BF\uFE0F\u200D]")


def _clean(text: str) -> str:
    """The text as it should be spoken: without stage directions, tags, markup and emoji. Words in brackets are still said."""
    text = _STAGE.sub("", text)
    text = re.sub(r"(?:^|(?<=[.!?]\s))Note:.*$", "", text)  # the model talking about its own reply
    text = re.sub(r"\[[^\[\]]{0,40}\]", "", text)
    text = _EMOJI.sub("", re.sub(r"[*_#`>()\[\]]+", "", text))
    return re.sub(r"\s{2,}", " ", text.replace("\n", " ")).strip()


# How much of the first sentence is enough to start saying it, up to a comma. Shorter starts sooner, but then there is a gap mid-sentence
# while the voice and face for the rest are made.
OPENING = int(os.environ.get("AVATAR_OPENING") or 32)
_ASKS = re.compile(r"(?:\[\w+\]\s*)*(?:so |and |but )?(?:what|how|why|where|who|when|which|do|does|did|are|is|am|have|has|can|could|would|will)\b", re.I)


def _opening_end(buf: str) -> int | None:
    """Where the opening words of a sentence still being written end (at a comma or dash), or None."""
    for m in CLAUSE_END.finditer(buf):
        head = buf[: m.end()]
        if SENT_END.search(head):
            return None  # the sentence is whole already
        if len(_TAG.sub("", head).strip()) >= OPENING and len(buf) - m.end() >= 12 and not _ABBREV.search(head.strip()):
            return m.end()
    return None


def _whole_sentences(tokens, opening=None):
    """The sentences as they are completed. `opening(words, rest)`, if given, is offered the FIRST sentence clause by clause while it is
    still being written; each time it takes one (returns True), it is yielded as ("part", words) and only what follows is left."""
    buf = ""
    for tok in tokens:
        buf += tok
        while opening:
            at = _opening_end(buf)
            if at is None:
                if SENT_END.search(buf):
                    opening = None
                break
            head = buf[:at].strip()
            if not opening(head, buf[at:]):
                opening = None
                break
            yield ("part", head)
            buf = buf[at:]
        start = 0
        for m in SENT_END.finditer(buf):
            if not _ABBREV.search(buf[start : m.start()].strip()):
                yield buf[start : m.start()].strip()
                start = m.end()
        buf = buf[start:]
    if buf.strip():
        yield buf.strip()


def tidy_stream(tokens, earlier: list[str], may_ask: bool, name: str, keep_repeats: bool = True):
    """The reply sentence by sentence as it is written, without: sentences already said in this chat (it likes to bring up the same
    shelf again); unless it may ask, a question stuck on the end (it turns talk into an interview); your name tacked on.
    A reply that would be left with a scrap keeps them
    (with keep_repeats off, one that is nothing but repeats gives nothing at all, so that it can be asked for again)."""
    words = lambda t: re.findall(r"[a-z0-9']+", _TAG.sub("", t).lower())  # noqa: E731
    said = " ".join(words(" ".join(earlier)))
    out, repeats, questions = [], [], []

    def take(sentence):
        if name:
            sentence = drop_extra_name(sentence, name, earlier[-(NAME_EVERY - 1) :] + [" ".join(out)])
        out.append(sentence)
        return sentence + " "

    started = False  # part of the sentence being read has been handed on already: the rest of it must follow

    def opening(head: str, rest: str) -> bool:
        w = words(head)
        if len(w) >= 3 and " ".join(w) in said:  # it may be starting a sentence it has said before: wait for the whole of it
            return False
        if not may_ask and _ASKS.match(head):
            return False
        if name and rest.lower().startswith(name.split()[0].lower()):
            return False  # your name is coming: it is judged with the words before it
        return True

    for sentence in _whole_sentences(tokens, opening):
        if isinstance(sentence, tuple):
            started = True
            yield take(sentence[1])
            continue
        if started:
            started = False
            yield take(sentence)
            continue
        w = words(sentence)
        if len(w) >= 5 and " ".join(w) in said:
            repeats.append(sentence)
        elif not may_ask and sentence.endswith("?"):
            questions.append(sentence)  # kept only if something else follows it
        else:
            for held in questions + [sentence]:
                yield take(held)
            questions = []
    if len(words(" ".join(out))) < 4:
        for held in (repeats if (keep_repeats or out) and len(words(" ".join(out + questions))) < 4 else []) + questions:
            yield take(held)


NAME_EVERY = 8  # replies: how long it goes without saying your name before it may again


def drop_extra_name(reply: str, name: str, earlier: list[str]) -> str:
    """The reply without your name tacked onto it ("..., Jeff."), unless it has not said it for a while; then once. A name that is part of
    what is said ("your name is Jeff") is left alone."""
    first = (name or "").split()
    if not first:
        return reply
    n = rf"{re.escape(first[0])}(?:\s+{re.escape(first[-1])})?"
    allowed = 0 if any(re.search(rf"\b{re.escape(first[0])}\b", t, re.IGNORECASE) for t in earlier[-NAME_EVERY:]) else 1

    # "Jeff, ..." at the start of a sentence, "Well Jeff, ...", and "..., Jeff." / "..., Jeff, ..."
    pattern = rf"(?P<keep>(?:^|(?<=[.!?] ))(?:\[\w+\]\s*)?){n}\s*,\s*|(?P<keep2>\b(?:well|hey|oh|so|yes|no|thanks|sure|hi|hello))\s*,?\s+{n}(?=\s*[,.!?])|\s*,\s*{n}(?=\s*[,.!?]|\s*$)"

    def pick(m):
        nonlocal allowed
        if allowed:
            allowed -= 1
            return m.group(0)
        return m.group("keep") if m.group("keep") is not None else (m.group("keep2") or "")

    out = re.sub(pattern, pick, reply, flags=re.IGNORECASE)
    return re.sub(r"(^|[.!?] )([a-z])", lambda m: m.group(1) + m.group(2).upper(), out)
