"""Names said the way the person's notes ask for them."""
from __future__ import annotations

import re

from app.llm import _log
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from app.chat import Session


# Spellings the voice reads wrongly when sounded out, and what it reads right (tested: "mall" came out "mal", "mahl" comes out "mall")
_RESPELL = {"mall": "mahl", "mal": "mahl", "o": "oh", "ah": "ah", "uh": "uh"}


def _sounded(words: list[str]) -> str:
    """"mall o fee" -> "Mahl-oh-fee": syllables joined with hyphens (smooth, not three separate words), vowels spelled for the voice."""
    return "-".join(_RESPELL.get(w.lower(), w.lower()) for w in words).capitalize()


def _pronunciations(display_name: str, notes: str) -> tuple[dict[str, str], list[tuple["re.Pattern", str]]]:
    """Names the voice would get wrong, from the person's notes ("last name is pronounced: smith eth", "john doe (pronounced jon)").
    Returns (name -> a spelling the voice reads smoothly, patterns that turn a sounded-out spelling the model might write back into the name)."""
    pron: dict[str, str] = {}
    back: list[tuple[re.Pattern, str]] = []
    last = display_name.split()[-1] if display_name.split() else ""
    for line in notes.splitlines():
        m = re.search(r"(?:last|family) ?name\s+(?:is |was |are |were )?(?:pronounced|said|sounds like|spoken)(?: like| as)?:?\s*(.+)$", line, re.I)
        if m and last:
            words = re.findall(r"[A-Za-z']+", m.group(1))
            if words:
                pron[last] = _sounded(words)  # "mall o fee" -> "Mahl-oh-fee"
                if len(words) > 1:
                    back.append((re.compile(r"[\s\-\.]*".join(re.escape(w) for w in words), re.I), last))
            continue
        m = re.match(r"\s*(?:[A-Za-z' ]+:\s*)?([A-Za-z']+)\s+[A-Za-z']+\s*\(pronounced\s+([^)]+)\)", line, re.I)  # "brother: john doe (pronounced jon)"
        if m:
            pron[m.group(1)] = m.group(2).strip()
            continue
        m = re.match(r"\s*([A-Za-z' ]+?)\s+(?:is|are|was|were)\s+(?:pronounced|said|sounds like)(?: like| as)?:?\s*(.+)$", line, re.I)
        if m:
            pron[m.group(1).strip()] = _sounded(re.findall(r"[A-Za-z']+", m.group(2)))
    return pron, back


def _entered_text(prof) -> str:
    """Everything a person typed into their profile: the notes, the extra name field, and any preference text."""
    facts = getattr(prof, "facts", None)
    parts = [getattr(facts, "notes", "") or "", getattr(facts, "display_name", "") or ""]
    for v in (getattr(facts, "preferences", None) or {}).values():
        if isinstance(v, str):
            parts.append(v)
    return "\n".join(p for p in parts if p)


def _gather_pronunciations(canonical_name: str, notes: str) -> tuple[dict[str, str], list[tuple["re.Pattern", str]]]:
    """How names are said, read BEFORE the avatar speaks (so its introduction already says them right): first from the other saved
    profiles (a family shares a surname, so one person's note about it also helps another's avatar), then from this person's own entries,
    which win."""
    pron: dict[str, str] = {}
    back: list[tuple["re.Pattern", str]] = []
    try:
        from app.models import UserProfile
        from app.storage import _saved_files

        for f in _saved_files():
            try:
                other = UserProfile.model_validate_json(f.read_text(encoding="utf-8"))
            except Exception:
                continue
            if other.canonical_name.strip().lower() == canonical_name.strip().lower():
                continue
            pr, bk = _pronunciations(other.canonical_name, _entered_text(other))
            pron.update(pr)
            back += bk
    except Exception as exc:
        _log("pronunciation scan of other profiles failed:", exc)
    pr, bk = _pronunciations(canonical_name, notes)
    pron.update(pr)
    back += bk
    return pron, back


def _fix_names(sess: "Session", text: str) -> str:
    """What the model wrote, with any sounded-out spelling of a name turned back into the name."""
    for pat, name in sess.back:
        text = pat.sub(name, text)
    return text


def _for_voice(sess: "Session", text: str) -> str:
    """The text as the voice should read it: names respelled the way they are said."""
    for name, say in sess.pron.items():
        text = re.sub(rf"\b{re.escape(name)}\b", say, text, flags=re.I)
    return text
