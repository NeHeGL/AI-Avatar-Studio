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
print("PASS: text")
