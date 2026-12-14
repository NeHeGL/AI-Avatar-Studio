"""What is said aloud, checked without any model: nothing lost, nothing read out that is not speech.

  ml\\.venv\\Scripts\\python.exe tests\\text.py
"""
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from app.speech_text import _clean, _sentences, _split_mood, drop_extra_name, tidy_stream  # noqa: E402


def spoken(reply: str, earlier=(), may_ask=True, name="") -> list[str]:
    """The chunks the voice would be given for this reply, fed in a few characters at a time as the model writes it."""
    pieces = (reply[i : i + 3] for i in range(0, len(reply), 3))
    chunks = [_clean(_split_mood(c)[0]) for c in _sentences(tidy_stream(pieces, list(earlier), may_ask, name))]
    return [c for c in chunks if c]


def check(got, want):
    assert got == want, f"got {got!r}, wanted {want!r}"


for text, want in [
    ("I like it (a lot) you know.", "I like it a lot you know."),
    ("Please take note: the bridge is out.", "Please take note: the bridge is out."),
    ("Sure. Note: I am an AI.", "Sure."),
    ("*smiles* Hi.", "Hi."),
    ("(chuckles softly) That works.", "That works."),
    ("**Bold** words", "Bold words"),
    ("[laughs softly] Oh \U0001f60a nice.", "Oh nice."),
]:
    check(_clean(text), want)

check(spoken("[happy] Franklin D. Roosevelt here. [neutral] I paid 3.50 dollars."), ["Franklin D. Roosevelt here.", "I paid 3.50 dollars."])
check(" | ".join(spoken("We met for dinner at 5 p.m. today, you see.")).count("p.m. |"), 0)
sentence = "In a big bowl, combine two cups of flour and a teaspoon of salt, then stir in the yeast mixture plus some melted butter or olive oil if you want soft bread. Done."
chunks = spoken(sentence)
check(" ".join(chunks).split(), sentence.split())
assert max(map(len, chunks)) <= 100, chunks  # a long sentence is said in parts, not made as one long piece
check(spoken("That is a really lovely thing to hear, what about you?", may_ask=False), ["That is a really lovely thing to hear,", "what about you?"])
check(spoken("you start with warm water—about a cup of it—and stir."), ["you start with warm water—", "about a cup of it—and stir."])
again = "Nine years old is a little senior pup."
check(list(tidy_stream([again], [again], True, "", keep_repeats=False)), [])  # nothing but a repeat: asked for again
check(spoken(again, earlier=[again]), [again])  # and if it repeats itself twice, that is better than silence
check(spoken("I like that a lot. What about you?", may_ask=False), ["I like that a lot."])
check(spoken("What are you holding there?", may_ask=False), ["What are you holding there?"])
check(spoken("I saw that shelf behind you. The weather is lovely today.", earlier=["I saw that shelf behind you."]), ["The weather is lovely today."])
check(drop_extra_name("I know, Jeff.", "Jeff Molofee", ["Hello Jeff."]), "I know.")
check(drop_extra_name("Your name is Jeff.", "Jeff Molofee", ["Hello Jeff."]), "Your name is Jeff.")
words = lambda t: re.findall(r"[a-z0-9]+", t.lower())  # noqa: E731
long = "Well, here is the thing: we went out, we saw the boats, and then we came home because it was getting late and dark. Yes. No."
check(words(" ".join(spoken(long))), words(long))
from app.storage import PROFILES_DIR, profile_dir  # noqa: E402

for name in ("../../secrets", "..", "a/b\\c", "C:\\Windows", "  ", "jane doe."):
    check(profile_dir(name).parent, PROFILES_DIR)
check(profile_dir("Franklin D. Roosevelt").name, "franklin_d._roosevelt")
import numpy as np  # noqa: E402

from app.voice import _has_voice  # noqa: E402

t = np.arange(16000) / 16000
check(_has_voice((0.1 * sum(np.sin(2 * np.pi * 140 * k * t) / k for k in (1, 2, 3))).astype(np.float32), 16000), True)  # a held vowel
clicks = np.zeros(48000, np.float32)
for at in range(1000, 46000, 3000):  # typing: short ringing knocks
    clicks[at : at + 960] += (0.4 * np.sin(2 * np.pi * 300 * t[:960]) * np.exp(-t[:960] / 0.012)).astype(np.float32)
check(_has_voice(clicks, 16000), False)
check(_has_voice(np.random.default_rng(0).normal(0, 0.05, 48000).astype(np.float32), 16000), False)  # rain
from app import storage  # noqa: E402

for before in (r"C:\old place\data\profiles\jane\photo\a.jpg", "data/profiles/jane/photo/a.jpg"):
    check(storage._stored(before), "data/profiles/jane/photo/a.jpg")
    check(Path(storage._local(before)), PROFILES_DIR / "jane" / "photo" / "a.jpg")
check(storage._local("/data/profiles/jane/photo/a.jpg"), "/data/profiles/jane/photo/a.jpg")  # a web address is not a file path
print("PASS: text")
