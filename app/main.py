from __future__ import annotations

import asyncio
import os
import re
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
import webbrowser
from pathlib import Path
from urllib.parse import unquote

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, RedirectResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from app import capture, chat, learned, walkthrough
from app import people
from app.storage import list_saved_names
from app.storage import DATA_ROOT, add_demo, add_readmes, migrate_legacy_layout, profile_dir, purge_unsaved_user_files

ROOT = Path(__file__).resolve().parent.parent
STATIC = ROOT / "static"

_launch_browser = False
_launch_url = ""

# Closing the window stops the app: every open page holds /api/alive, and when the last one has been gone this long the server exits
# (the other services end with it). Long enough for a page reload.
_PAGE_GONE_SEC = 8.0
_pages = 0
_page_left = 0.0  # when the last open page went away; 0 while one is open, or before the first
_server = None


def _open_app_window(url: str) -> bool:
    """Open url in its own chromeless window (Edge or Chrome app mode), like a desktop app."""
    import shutil

    roots = [os.environ.get(k, "") for k in ("ProgramFiles(x86)", "ProgramFiles", "LOCALAPPDATA")]
    rels = [r"Microsoft\Edge\Application\msedge.exe", r"Google\Chrome\Application\chrome.exe"]
    cands = [os.path.join(r, rel) for rel in rels for r in roots if r] + [shutil.which("msedge") or "", shutil.which("chrome") or "", shutil.which("google-chrome") or "",
                                                                        shutil.which("chromium") or "", shutil.which("chromium-browser") or "",
                                                                        shutil.which("microsoft-edge") or ""]
    for exe in cands:
        if exe and os.path.exists(exe):
            subprocess.Popen([exe, f"--app={url}", "--window-size=1120,760"])  # tall and narrow: the page is a single column
            return True
    return False


def open_in_browser(url: str) -> bool:
    if os.environ.get("AVATAR_WINDOW", "").lower() == "app" and _open_app_window(url):
        return True
    if sys.platform == "win32":
        try:
            os.startfile(url)  # type: ignore[attr-defined]
            return True
        except OSError:
            pass
        try:
            subprocess.run(
                ["cmd", "/c", "start", "", url],
                check=False,
                creationflags=subprocess.CREATE_NO_WINDOW
                if hasattr(subprocess, "CREATE_NO_WINDOW")
                else 0,
            )
            return True
        except OSError:
            pass
    return bool(webbrowser.open(url))


def wait_until_serving(url: str, timeout_sec: float = 45.0) -> bool:
    deadline = time.time() + timeout_sec
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=1.5) as resp:
                if resp.status == 200:
                    return True
        except (urllib.error.URLError, TimeoutError, OSError):
            time.sleep(0.2)
    return False


app = FastAPI(title="Avatar Walkthrough")


@app.middleware("http")
async def _prefer_localhost(request: Request, call_next):
    """Browsers that resist fingerprinting (Firefox with 'resistFingerprinting') exempt `localhost` but not `127.0.0.1`,
    and there the face tracker fails with "index out of bounds". Send page loads from 127.0.0.1 to localhost.
    Only browser page navigations are redirected; scripts calling the API on 127.0.0.1 are untouched."""
    host = request.headers.get("host", "")
    if (
        host.startswith("127.0.0.1")
        and request.method == "GET"
        and "text/html" in request.headers.get("accept", "")
    ):
        return RedirectResponse(str(request.url).replace("127.0.0.1", "localhost", 1), status_code=307)
    return await call_next(request)


class NoCacheStatic(StaticFiles):
    """Always revalidate (ETag → fast 304), so edited JS/CSS/media are picked up by every
    browser, including embedded ones that ignore a plain reload."""

    async def get_response(self, path, scope):
        response = await super().get_response(path, scope)
        response.headers["Cache-Control"] = "no-cache"
        return response


app.mount("/static", NoCacheStatic(directory=STATIC), name="static")
DATA_ROOT.mkdir(parents=True, exist_ok=True)  # a fresh install has no data folder yet, and the mount below needs it
app.mount("/data", NoCacheStatic(directory=DATA_ROOT), name="data")


class NameBody(BaseModel):
    name: str


class ConfirmBody(BaseModel):
    name: str
    is_you: bool
    unique_full_name: str | None = None


class SkipBody(BaseModel):
    canonical_name: str


class FactsBody(BaseModel):
    canonical_name: str
    display_name: str = ""
    notes: str = ""
    clear: bool = False  # only the Facts editor sets this, when the person really emptied the notes


@app.on_event("startup")
def startup() -> None:
    add_demo()
    migrate_legacy_layout()
    purge_unsaved_user_files()
    add_readmes()
    chat.warmup()  # get the models ready now, so they are ready by the time a person is picked
    if _launch_browser and _launch_url:

        def _open() -> None:
            if not wait_until_serving(_launch_url):
                print(
                    f"\nServer did not start in time.\n"
                    f"Fix any errors above, then open:\n  {_launch_url}\n"
                )
                return
            if not open_in_browser(_launch_url):
                print(f"\nCould not open a browser automatically.\nOpen: {_launch_url}\n")

        threading.Thread(target=_open, daemon=True).start()


@app.get("/api/build")
def api_build() -> dict:
    """Newest modification time of the front-end files, so an open page can tell when it is out of date."""
    newest = 0.0
    for f in STATIC.rglob("*"):
        if f.suffix in (".js", ".css", ".html"):
            newest = max(newest, f.stat().st_mtime)
    return {"build": newest}


@app.get("/api/alive")
async def api_alive() -> StreamingResponse:
    async def stream():
        global _pages, _page_left
        _pages += 1
        _page_left = 0.0
        try:
            while not (_server and _server.should_exit):
                yield ": alive\n\n"
                await asyncio.sleep(1.0)
        finally:
            _pages -= 1
            if not _pages:
                _page_left = time.time()

    return StreamingResponse(stream(), media_type="text/event-stream", headers={"Cache-Control": "no-cache"})


def _exit_when_closed() -> None:
    while not _server.should_exit:
        time.sleep(1.0)
        if _page_left and not _pages and time.time() - _page_left > _PAGE_GONE_SEC:
            print("The app window was closed; stopping.")
            _server.should_exit = True


@app.get("/")
def index() -> FileResponse:
    return FileResponse(STATIC / "index.html")


@app.get("/api/users")
def api_users() -> dict:
    return {"users": list_saved_names()}


@app.post("/api/walkthrough/check-name")
def api_check_name(body: NameBody) -> dict:
    return walkthrough.check_name(body.name)


@app.post("/api/walkthrough/confirm")
def api_confirm(body: ConfirmBody) -> dict:
    return walkthrough.confirm_existing(
        body.name, body.is_you, body.unique_full_name
    )


@app.post("/api/walkthrough/skip-updates")
def api_skip_updates(body: SkipBody) -> dict:
    return walkthrough.skip_updates(body.canonical_name)


@app.post("/api/walkthrough/save-profile")
def api_save_profile(body: SkipBody) -> dict:
    return walkthrough.save_onboarding(body.canonical_name)


@app.post("/api/walkthrough/delete-profile")
def api_delete_profile(body: SkipBody) -> dict:
    return walkthrough.delete_profile(body.canonical_name)


class PhotoCheckBody(BaseModel):
    images: list[str]


class PhotoSaveBody(BaseModel):
    canonical_name: str
    image: str


class PhotoNameBody(BaseModel):
    canonical_name: str
    name: str


@app.post("/api/photo/check")
def api_photo_check(body: PhotoCheckBody) -> dict:
    """Find the face in an upload (or the best of several webcam snaps), level, centre, zoom and crop it, and say if it is good."""
    return capture.check_photos(body.images)


@app.post("/api/photo/save")
def api_photo_save(body: PhotoSaveBody) -> dict:
    return capture.save_photo(body.canonical_name, body.image)


@app.get("/api/photo/list")
def api_photo_list(canonical_name: str) -> dict:
    return capture.photos(canonical_name)


@app.post("/api/photo/select")
def api_photo_select(body: PhotoNameBody) -> dict:
    return capture.select_photo(body.canonical_name, body.name)


@app.post("/api/photo/delete")
def api_photo_delete(body: PhotoNameBody) -> dict:
    return capture.delete_photo(body.canonical_name, body.name)


class VoiceCheckBody(BaseModel):
    audio_base64: str


class VoiceSaveBody(BaseModel):
    canonical_name: str
    token: str


@app.post("/api/voice/check")
def api_voice_check(body: VoiceCheckBody) -> dict:
    return capture.voice_check(body.audio_base64)


@app.post("/api/voice/save")
def api_voice_save(body: VoiceSaveBody) -> dict:
    return capture.voice_save(body.canonical_name, body.token)


class VoiceNameBody(BaseModel):
    canonical_name: str
    name: str


@app.get("/api/voice/list")
def api_voice_list(canonical_name: str) -> dict:
    return capture.voice_list(canonical_name)


@app.post("/api/voice/select")
def api_voice_select(body: VoiceNameBody) -> dict:
    return capture.voice_select(body.canonical_name, body.name)


@app.post("/api/voice/delete")
def api_voice_delete(body: VoiceNameBody) -> dict:
    return capture.voice_delete(body.canonical_name, body.name)


class LearnedGetBody(BaseModel):
    canonical_name: str


class LearnedSaveBody(BaseModel):
    canonical_name: str
    text: str = ""
    people: dict[str, str] = {}  # id of a person -> their notes as edited, only those that changed
    forget: list[str] = []  # ids of people to delete altogether


@app.post("/api/learned/get")
def api_learned_get(body: LearnedGetBody) -> dict:
    """What the avatar has noted on its own (data/profiles/<name>/facts/learned.txt), for the person to read."""
    return {"lines": learned.read(body.canonical_name), "people": people.listing()}


@app.post("/api/learned/save")
def api_learned_save(body: LearnedSaveBody) -> dict:
    """The person edited what it learned: one fact per line."""
    lines = learned.write(body.canonical_name, body.text.splitlines())
    for pid, text in body.people.items():
        people.set_notes(pid, text.splitlines())
    for pid in body.forget:
        people.forget(pid)
    return {"lines": lines, "count": len(lines)}


@app.get("/api/learned/news")
def api_learned_news(name: str) -> dict:
    """Facts noted since the last call, so the chat page can say "Noted: ..."."""
    return {"facts": learned.take_news(name)}


@app.post("/api/capture/facts")
def api_facts(body: FactsBody) -> dict:
    return capture.save_facts(body.canonical_name, body.display_name, body.notes, body.clear)


class ReplyDoneBody(BaseModel):
    video_url: str


REPLY_NAME = re.compile(r"reply_[0-9a-f]+\.mp4")


def _reply_file(person: str, name: str):
    return profile_dir(person) / "cache" / "talk" / name if REPLY_NAME.fullmatch(name) else None


@app.get("/api/reply-video/{person}/{name}")
def api_reply_video(person: str, name: str):
    """A reply video that is still being made: sent as it is written, to the end."""
    path = _reply_file(person, name)
    if path is None or not path.exists():
        raise HTTPException(404)
    marker = path.with_suffix(".writing")

    def chunks():
        last = time.time()
        with open(path, "rb") as f:
            while True:
                data = f.read(65536)
                if data:
                    last = time.time()
                    yield data
                elif not marker.exists():
                    yield f.read()  # what came in between the last read and the end
                    return
                elif time.time() - last > 30:
                    return  # the renderer has gone
                else:
                    time.sleep(0.03)

    return StreamingResponse(chunks(), media_type="video/mp4", headers={"Cache-Control": "no-store"})


@app.post("/api/chat/reply-played")
def api_reply_played(body: ReplyDoneBody) -> dict:
    """A reply video has been played: delete it (only generated reply_*.mp4 files inside a talk folder)."""
    from pathlib import Path

    data_root = (Path(__file__).resolve().parent.parent / "data").resolve()
    rel = body.video_url.split("?", 1)[0]
    if rel.startswith("/api/reply-video/"):
        parts = [unquote(p) for p in rel[len("/api/reply-video/") :].split("/")]
        path = _reply_file(*parts) if len(parts) == 2 else None
        if path is None:
            return {"ok": False}
        try:
            path.unlink(missing_ok=True)
        except OSError:  # still being sent: it goes with the other old ones later
            return {"ok": False}
        return {"ok": True}
    if not rel.startswith("/data/"):
        return {"ok": False}
    path = (data_root / rel[len("/data/"):]).resolve()
    if data_root in path.parents and path.parent.name == "talk" and path.name.startswith("reply_") and path.suffix == ".mp4":
        path.unlink(missing_ok=True)
        return {"ok": True}
    return {"ok": False}


class ChatStartBody(BaseModel):
    canonical_name: str


class ChatTurnBody(BaseModel):
    canonical_name: str
    text: str | None = None  # your words (heard first by /api/chat/hear, or typed)
    token: str | None = None
    redo: bool = False  # "no, I said ...": this line takes the place of the one before
    nudge: int | None = None  # 1..4: the model speaks up because the room went quiet
    played: int | None = None  # the previous reply was dropped: how many of its sentences the page really played (0: none)
    image: str | None = Field(None, max_length=2_000_000)  # a webcam still (data URL), used only by a model that can see


class PrepareBody(BaseModel):
    canonical_name: str


@app.post("/api/photoreal/prepare")
def api_photoreal_prepare(body: PrepareBody) -> dict:
    """Make sure this person has a prepared photo for the photo-real layers; says what else exists (clip library)."""
    from app import photoreal

    return photoreal.status(body.canonical_name)


@app.post("/api/chat/warmup")
def api_chat_warmup() -> dict:
    """Begin getting the models ready in the background; returns what is ready so far."""
    return chat.warmup()


class ModeBody(BaseModel):
    max: bool
    download: bool = False  # yes, fetch the model this needs


@app.get("/api/chat/mode")
def api_chat_mode() -> dict:
    return chat.mode()


@app.post("/api/chat/mode")
def api_chat_set_mode(body: ModeBody) -> dict:
    return chat.set_max(body.max, body.download)


@app.get("/api/hardware")
def api_hardware() -> dict:
    """The graphics memory in use (shown bottom left)."""
    from app import hardware

    used = total = 0.0
    try:  # live numbers straight from the graphics card
        import subprocess

        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=5).stdout.split(",")
        used, total = float(out[0]) / 1024, float(out[1]) / 1024
    except Exception:
        pass
    return {"used_gb": round(used, 1), "total_gb": round(total or hardware.vram_gb(), 1)}


@app.get("/api/chat/ready")
def api_chat_ready() -> dict:
    return chat.ready()


@app.post("/api/chat/start")
def api_chat_start(body: ChatStartBody) -> dict:
    """Load the speech models (first call takes a while) and prepare this profile's voice + persona."""
    return chat.start(body.canonical_name)


class ChatHearBody(BaseModel):
    canonical_name: str
    audio_base64: str


@app.post("/api/chat/hear")
def api_chat_hear(body: ChatHearBody) -> dict:
    """What you said, heard at once (it never waits behind the voice): {"text": ...}, or {"ignored": reason} for noise or its own echo."""
    return chat.hear_now(body.canonical_name, body.audio_base64)


def _close_reply(gen) -> None:
    """Finish a reply whose page hung up NOW, so it puts what it said into the history before the next reply starts (left alone, it
    would wait until Python happened to clean it up). It may be in the middle of a step on another thread: then try again shortly."""
    for _ in range(600):
        try:
            gen.close()
            return
        except ValueError:  # "generator already executing"
            time.sleep(0.05)


@app.post("/api/chat/turn")
async def api_chat_turn(body: ChatTurnBody, request: Request) -> StreamingResponse:
    """NDJSON stream: say (one per sentence, with WAV audio) -> done.
    The connection is watched all the time: when the page hangs up (you said something newer, or closed the chat) the reply is stopped at once, so no more
    voice or video is made for it."""
    from starlette.concurrency import iterate_in_threadpool

    cancel = threading.Event()
    gen = chat.turn_stream(body.canonical_name, body.text, body.token, body.nudge, cancel, body.played, body.image, body.redo)

    class Reply(StreamingResponse):
        async def __call__(self, scope, receive, send) -> None:
            # Close the reply however the response ends. When the page hangs up, the stream below is often left paused rather than
            # finished, so its own clean-up did not run and the next reply waited up to 30 s for this one to let go.
            try:
                await super().__call__(scope, receive, send)
            finally:
                cancel.set()
                threading.Thread(target=_close_reply, args=(gen,), daemon=True).start()

        async def listen_for_disconnect(self, receive) -> None:
            # Told the moment the page hangs up. (Asking request.is_disconnected() does not work: this listener takes the message first,
            # and the reply was then only noticed as dropped once its next sentence had been made.)
            await super().listen_for_disconnect(receive)
            cancel.set()

    async def stream():
        async for chunk in iterate_in_threadpool(gen):
            yield chunk

    return Reply(stream(), media_type="application/x-ndjson")


def run(host: str = "127.0.0.1", port: int = 8765, open_browser: bool = True) -> None:
    global _launch_browser, _launch_url, _server
    import uvicorn

    _launch_url = f"http://{'localhost' if host == '127.0.0.1' else host}:{port}/"
    _launch_browser = open_browser
    if host in ("127.0.0.1", "localhost"):
        # Only answer to this PC's own names: a website cannot then point a name of its own at this PC and read your people and recordings.
        from starlette.middleware.trustedhost import TrustedHostMiddleware

        app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost"])
    print(f"\nAI Avatar Studio — {_launch_url}")
    print("Close the app window to quit (or Ctrl+C).")
    if open_browser:
        print("Your browser will open after the server is ready.\n")
    else:
        print("Open that URL in your browser.\n")
    _server = uvicorn.Server(uvicorn.Config(app, host=host, port=port, timeout_graceful_shutdown=2))
    if open_browser:
        threading.Thread(target=_exit_when_closed, daemon=True).start()
    _server.run()


if __name__ == "__main__":
    run()