from __future__ import annotations

import json
import re
import shutil
from pathlib import Path

from app.models import UserProfile

DATA_ROOT = Path(__file__).resolve().parent.parent / "data"
# One folder per person: data/profiles/<name>/{photo,voice,facts}, the same three things the app shows, plus cache/
#   photo/      the person's face photos
#   voice/      voice recordings, the reference clip and per-person voice settings
#   facts/      what the avatar knows about the person: profile.json (saved), draft.json (being edited), learned.txt (what it noted itself)
#   cache/      made by the app from the above (animation clips, talking-reply videos); safe to delete, it is rebuilt
PROFILES_DIR = DATA_ROOT / "profiles"
# Old flat layout (data/users, data/drafts, data/media): only read by migrate_legacy_layout()
USERS_DIR = DATA_ROOT / "users"
DRAFTS_DIR = DATA_ROOT / "drafts"
MEDIA_DIR = DATA_ROOT / "media"


def normalize_name_key(name: str) -> str:
    cleaned = re.sub(r"\s+", " ", name.strip().lower())
    return cleaned


def folder_name(name: str) -> str:
    """Folder for a person: the normalized name with spaces as underscores ("jane doe" -> "jane_doe")."""
    # A name is never a path: without this, one with "../" in it would read and write outside the people folder.
    safe = re.sub(r'[\\/:*?"<>|\x00-\x1f]+', "", normalize_name_key(name)).strip(" .")
    return safe.replace(" ", "_") or "_"


def profile_dir(name: str) -> Path:
    return PROFILES_DIR / folder_name(name)


def photo_dir(name: str) -> Path:
    return profile_dir(name) / "photo"


def cache_dir(name: str) -> Path:
    return profile_dir(name) / "cache"


def voice_dir(name: str) -> Path:
    return profile_dir(name) / "voice"


def profile_path(key: str) -> Path:
    return profile_dir(key) / "facts" / "profile.json"


def draft_path(key: str) -> Path:
    return profile_dir(key) / "facts" / "draft.json"


def _saved_files() -> list[Path]:
    return sorted(PROFILES_DIR.glob("*/facts/profile.json")) if PROFILES_DIR.exists() else []


def find_by_display_or_canonical(name: str) -> UserProfile | None:
    """Saved profiles only (data/profiles/<name>/facts/profile.json). Drafts do not count as existing users."""
    key = normalize_name_key(name)
    direct = profile_path(key)
    if direct.exists():
        profile = read_profile(direct)
        if profile.saved:
            return profile
        return None
    for path in _saved_files():
        profile = read_profile(path)
        if not profile.saved:
            continue
        if normalize_name_key(profile.display_name or profile.canonical_name) == key:
            return profile
        if normalize_name_key(profile.canonical_name) == key:
            return profile
    return None


def list_saved_names() -> list[str]:
    """Display names of saved profiles (not drafts), sorted for the name dropdown."""
    names: list[str] = []
    for path in _saved_files():
        try:
            profile = read_profile(path)
        except Exception:
            continue
        if profile.saved:
            names.append(profile.display_name or profile.canonical_name)
    return sorted(set(names), key=str.lower)


def load_draft(name: str) -> UserProfile | None:
    path = draft_path(normalize_name_key(name))
    if not path.exists():
        return None
    return read_profile(path)


_WRITE_LOCK = __import__("threading").RLock()


# Profile files name their photos and recordings relative to the app folder ("data/profiles/..."), so the folder can be moved, renamed
# or copied to another PC. In memory they are this PC's full paths.
_IN_PROFILES = re.compile(r"(?:^|[\\/])data[\\/]profiles[\\/](.+)$")


def _stored(s: str) -> str:
    """A path as it is written in a profile. Also accepts a full path from anywhere the app has lived before. (Web addresses, which
    start "/data/", are left alone.)"""
    found = _IN_PROFILES.search(s)
    if found and re.match(r"[A-Za-z]:[\\/]|data[\\/]|/(?!data/)", s):
        return "data/profiles/" + found.group(1).replace("\\", "/")
    return s


def _local(s: str) -> str:
    s = _stored(s)
    return str(PROFILES_DIR / s[len("data/profiles/"):]) if s.startswith("data/profiles/") else s


def _each(value, change):
    if isinstance(value, dict):
        return {k: _each(v, change) for k, v in value.items()}
    if isinstance(value, list):
        return [_each(v, change) for v in value]
    return change(value) if isinstance(value, str) else value


def read_profile(path: Path) -> UserProfile:
    return UserProfile.model_validate(_each(json.loads(path.read_text(encoding="utf-8")), _local))


def _profile_text(profile: UserProfile) -> str:
    return json.dumps(_each(profile.model_dump(mode="json"), _stored), indent=2, ensure_ascii=False)


def _write_safely(path: Path, text: str) -> None:
    """Write a profile file so it can never be left half written, and keep the previous version next to it (name.json.bak) so a
    bad save or a wrong click can always be undone. On Windows another request reading the file for an instant can make the final
    swap fail, so it retries briefly and, as a last resort, writes the file directly (still keeping the .bak)."""
    import os
    import time
    import uuid

    with _WRITE_LOCK:
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists() and path.stat().st_size > 20:
            try:
                (path.parent / (path.name + ".bak")).write_bytes(path.read_bytes())
            except OSError:
                pass
        tmp = path.with_suffix(path.suffix + f".{uuid.uuid4().hex[:6]}.tmp")
        tmp.write_text(text, encoding="utf-8")
        try:
            for attempt in range(12):
                try:
                    os.replace(tmp, path)
                    return
                except PermissionError:
                    time.sleep(0.03 * (attempt + 1))
            path.write_text(text, encoding="utf-8")  # last resort
        finally:
            tmp.unlink(missing_ok=True)


def save_draft(profile: UserProfile) -> UserProfile:
    key = normalize_name_key(profile.canonical_name)
    draft_path(key).parent.mkdir(parents=True, exist_ok=True)
    profile.saved = False
    profile.touch()
    _write_safely(draft_path(key), _profile_text(profile))
    return profile


def delete_draft(name: str) -> None:
    path = draft_path(normalize_name_key(name))
    if path.exists():
        path.unlink()


def get_working_profile(full_name: str) -> UserProfile:
    """Draft if present; otherwise clone saved profile into draft for editing."""
    draft = load_draft(full_name)
    if draft:
        return draft
    saved = find_by_display_or_canonical(full_name)
    if saved:
        working = saved.model_copy(deep=True)
        working.saved = False
        return save_draft(working)
    return get_or_create_draft(full_name)


def delete_saved_profile(full_name: str) -> bool:
    """Delete a profile completely: its saved profile, any draft, and its whole folder (facts, photo, voice, cache)."""
    import shutil

    key = normalize_name_key(full_name)
    deleted = False
    path = profile_path(key)
    if path.exists():
        path.unlink()
        deleted = True
    delete_draft(full_name)
    folder = profile_dir(key)
    if deleted and folder.is_dir() and PROFILES_DIR.resolve() in folder.resolve().parents:  # only ever inside data/profiles
        shutil.rmtree(folder, ignore_errors=True)
    return deleted


def get_or_create_draft(full_name: str) -> UserProfile:
    existing = load_draft(full_name)
    if existing:
        return existing
    profile = UserProfile(
        canonical_name=full_name.strip(),
        display_name=full_name.strip(),
        saved=False,
    )
    return save_draft(profile)


def save_profile(profile: UserProfile) -> UserProfile:
    from app.profile_logic import reconcile_profile

    key = normalize_name_key(profile.canonical_name)
    profile_path(key).parent.mkdir(parents=True, exist_ok=True)
    profile = reconcile_profile(profile)
    profile.saved = True
    profile.touch()
    _write_safely(profile_path(key), _profile_text(profile))
    return profile


def add_demo() -> None:
    """A first start with nobody in it gets the demo person (demo/), so there is someone to talk to. Once only: deleted stays deleted."""
    demo, done = DATA_ROOT.parent / "demo", DATA_ROOT / ".demo_added"
    if done.exists() or not demo.is_dir():
        return
    DATA_ROOT.mkdir(parents=True, exist_ok=True)
    if not (PROFILES_DIR.is_dir() and any(d.is_dir() for d in PROFILES_DIR.iterdir())):
        for person in (d for d in demo.iterdir() if d.is_dir()):
            shutil.copytree(person, PROFILES_DIR / person.name, dirs_exist_ok=True)
    done.write_text("", encoding="utf-8")


_READMES = {
    "profiles": "# Avatar profiles\n\nWho you can talk to. Each folder is one avatar: its facts, voice, photo and face clips.\n\n"
                "What an avatar is told about itself lives here. What it learns about you is in ../people.\nFranklin D. Roosevelt is the demo avatar, with notes about his own life (copied from demo/ on a first start).\n",
    "people": "# People\n\nWho the avatars have been talking to. Each file is one person: their name, their face and voice signatures (numbers, not "
              "pictures or recordings)\nand the notes taken about them. Every avatar shares these.\n\nDelete a file and that person is forgotten.\n",
}


def add_readmes() -> None:
    """A note in each data folder saying what it holds. One that is already there is left as it is."""
    for folder, text in _READMES.items():
        path = DATA_ROOT / folder / "README.md"
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text, encoding="utf-8")


def purge_unsaved_user_files() -> None:
    """Turn mistaken early saves (a profile.json not marked saved) into drafts."""
    for path in _saved_files():
        profile = read_profile(path)
        if profile.saved:
            continue
        save_draft(profile)
        path.unlink()


def commit_draft(full_name: str) -> UserProfile | None:
    draft = load_draft(full_name)
    if not draft:
        return None
    saved = save_profile(draft)
    delete_draft(full_name)
    return saved


def migrate_legacy_layout() -> None:
    """Move the old flat folders (users/, drafts/, media/) into data/profiles/<name>/{photo,voice,facts,cache}.

    Moves only, never deletes content. File paths stored inside the profile JSON are repointed to the new place."""
    import shutil

    def mv(src: Path, dst: Path) -> None:
        if src.exists() and not dst.exists():
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(src), str(dst))

    _migrate_facts_folder()  # the folder that holds the profile used to be called knowledge/; every step below uses the new name
    if PROFILES_DIR.exists():  # earlier layout: the facts folder was called "data"
        for d in sorted(PROFILES_DIR.iterdir()):
            if d.is_dir() and (d / "data").is_dir() and not (d / "facts").exists():
                (d / "data").rename(d / "facts")
    if PROFILES_DIR.exists():  # first-generation layout used spaces in the folder names
        for d in sorted(PROFILES_DIR.iterdir()):
            if d.is_dir() and " " in d.name:
                new = PROFILES_DIR / d.name.replace(" ", "_")
                if not new.exists():
                    d.rename(new)
                    for jf in new.glob("facts/*.json"):
                        text = jf.read_text(encoding="utf-8")
                        for sep in ("\\\\", "/"):
                            text = text.replace(f"profiles{sep}{d.name}{sep}", f"profiles{sep}{new.name}{sep}")
                        jf.write_text(text, encoding="utf-8")

    def has_proper_twin(key: str) -> bool:
        spaced = key.replace("_", " ")
        return "_" in key and any((d / f"{spaced}.json").exists() for d in (USERS_DIR, DRAFTS_DIR))

    for folder, fname in ((USERS_DIR, "profile.json"), (DRAFTS_DIR, "draft.json")):
        if folder.exists():
            for f in sorted(folder.glob("*.json")):
                key = normalize_name_key(f.stem)
                if not has_proper_twin(key):  # an old underscore-named stub is left behind
                    mv(f, profile_dir(key) / "facts" / fname)
    if MEDIA_DIR.exists():
        for m in sorted(MEDIA_DIR.iterdir()):
            if m.is_dir():
                key = m.name.replace("_", " ")
                for sub in sorted(m.iterdir()):
                    mv(sub, voice_dir(key) if sub.name == "voice" else photo_dir(key) if sub.name == "scan" else cache_dir(key) / sub.name)

    def repoint(value, key: str, hits: list[bool]):
        if isinstance(value, dict):
            return {k: repoint(x, key, hits) for k, x in value.items()}
        if isinstance(value, list):
            return [repoint(x, key, hits) for x in value]
        if isinstance(value, str) and "media" in value:
            parts = re.split(r"[\\/]+", value)
            if "media" in parts:
                i = len(parts) - 1 - parts[::-1].index("media")
                rest = parts[i + 2:]  # what follows media/<person>/
                if rest:
                    new = voice_dir(key).joinpath(*rest[1:]) if rest[0] == "voice" else photo_dir(key).joinpath(*rest[1:]) if rest[0] == "scan" else cache_dir(key).joinpath(*rest)
                    if new.exists():
                        hits.append(True)
                        return str(new)
        return value

    if PROFILES_DIR.exists():
        for jf in PROFILES_DIR.glob("*/facts/*.json"):
            try:
                raw = json.loads(jf.read_text(encoding="utf-8"))
            except Exception:
                continue
            hits: list[bool] = []
            raw = repoint(raw, jf.parent.parent.name, hits)
            if hits:
                jf.write_text(json.dumps(raw, indent=2), encoding="utf-8")


    _migrate_media_folder()


def _migrate_facts_folder() -> None:
    """The folder that holds a person's profile was called knowledge/ and is now facts/ (the screen is called Facts). Moves only: nothing is
    deleted, and if both exist the missing files are brought over."""
    import shutil

    if not PROFILES_DIR.exists():
        return
    for d in sorted(PROFILES_DIR.iterdir()):
        old, new = d / "knowledge", d / "facts"
        if not old.is_dir():
            continue
        if not new.exists():
            old.rename(new)
            continue
        for f in old.iterdir():
            if not (new / f.name).exists():
                shutil.move(str(f), str(new / f.name))
        try:
            old.rmdir()  # only when it is empty
        except OSError:
            pass


def _migrate_media_folder() -> None:
    """The previous layout kept everything in media/ (scan photos, animation clips, reply videos, and whatever else landed there).
    The photos move to photo/ and the rest to cache/; the paths stored in the facts files are repointed. Moves only."""
    import shutil

    if not PROFILES_DIR.exists():
        return
    for d in sorted(PROFILES_DIR.iterdir()):
        old_face = d / "cache" / "cinematic"  # renamed: the folder is the person's face (photo, waiting clips), nothing cinematic
        if old_face.is_dir() and not (d / "cache" / "face").exists():
            old_face.rename(d / "cache" / "face")
        media = d / "media"
        if not media.is_dir():
            continue
        for sub in sorted(media.iterdir()):
            dst = d / "photo" if sub.name == "scan" else d / "cache" / sub.name
            if not dst.exists():
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(str(sub), str(dst))
            elif sub.is_dir() and sub.name == "scan":  # a photo folder already exists: bring over what is missing
                for f in sub.iterdir():
                    if not (dst / f.name).exists():
                        shutil.move(str(f), str(dst / f.name))
        try:
            media.rmdir()  # only when it is empty
        except OSError:
            pass
        for jf in d.glob("facts/*.json*"):
            try:
                text = jf.read_text(encoding="utf-8")
            except Exception:
                continue
            new = re.sub(r'(profiles(/|\\\\)[^/\\"]+)\2media\2scan\2', r"\1\2photo\2", text)
            new = re.sub(r'(profiles(/|\\\\)[^/\\"]+)\2media\2', r"\1\2cache\2", new)
            if new != text:
                jf.write_text(new, encoding="utf-8")
