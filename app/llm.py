"""The connection to MiniCPM (which writes the replies), the chat settings and the log line every part uses."""
from __future__ import annotations

import json
import os
import urllib.request


# MiniCPM (ml/minicpm/server.py) hears you, sees you and writes the replies; Qwen3-TTS (ml/voice/server.py) speaks them
MINICPM_URL = f"http://127.0.0.1:{os.environ.get('AVATAR_MINICPM_PORT', '8773')}"
# relaxed = casual private chat, no scolding about language; safe = tighter assistant tone
LLM_MODE = os.environ.get("AVATAR_LLM_MODE", "relaxed").strip().lower()
LLM_TEMPERATURE = float(os.environ.get("AVATAR_LLM_TEMPERATURE", "0.85" if LLM_MODE == "relaxed" else "0.7"))
LLM_NUM_PREDICT = int(os.environ.get("AVATAR_LLM_NUM_PREDICT", "280"))
LLM_CTX = int(os.environ.get("AVATAR_LLM_CTX", "4096"))  # the chat model's window, in tokens (start_all.py starts it with the same number)
_log = lambda *a: print("[chat]", *a, flush=True)  # noqa: E731


def _alternating(history: list[dict]) -> list[dict]:
    """Chat formats expect user, assistant, user, assistant... in that order. Join messages from the same speaker that
    arrive back to back (a reply that was cut off or failed leaves two in a row) and drop anything before the first user message."""
    out: list[dict] = []
    for m in history:
        role = m.get("role")
        text = (m.get("content") or "").strip()
        if role not in ("user", "assistant") or not text:
            continue
        if not out and role == "assistant":
            continue  # must start with the person
        if out and out[-1]["role"] == role:
            out[-1] = {"role": role, "content": out[-1]["content"] + "\n" + text}
        else:
            out.append({"role": role, "content": text})
    return out


def _llm_drop(rid: str) -> None:
    """Nobody wants the reply with this id any more: the model stops writing it, or never starts."""
    try:
        urllib.request.urlopen(urllib.request.Request(MINICPM_URL + "/drop", json.dumps({"id": rid}).encode(), {"Content-Type": "application/json"}), timeout=5).close()
    except OSError:
        pass


def _llm_stream(system: str, history: list[dict], temperature: float | None = None, max_tokens: int | None = None, image: str | None = None, rid: str = ""):
    """Stream the reply from MiniCPM (OpenAI-style streaming)."""
    msgs = [{"role": "system", "content": system}] + _alternating(history[-20:])
    if len(msgs) == 1:  # nothing from the person yet: the format needs at least one user message
        msgs.append({"role": "user", "content": "(the person has just opened the chat)"})
    req = urllib.request.Request(
        MINICPM_URL + "/v1/chat/completions", method="POST",
        headers={"Content-Type": "application/json"},
        data=json.dumps({
            **({"image": image} if image else {}),  # MiniCPM only: what the camera shows right now
            "model": "minicpm",
            "id": rid,
            "messages": msgs,
            "stream": True,
            "temperature": LLM_TEMPERATURE if temperature is None else temperature,
            "max_tokens": LLM_NUM_PREDICT if max_tokens is None else max_tokens,
        }).encode(),
    )
    try:
        r = urllib.request.urlopen(req, timeout=300)
    except urllib.error.HTTPError as exc:
        if exc.code == 400 and b"context" in exc.read().lower():
            raise RuntimeError("That was too much for the chat model to hold in mind at once. Try again; the oldest part of the chat will be left out.") from exc
        if exc.code == 503:
            raise RuntimeError("The chat model is still starting. Give it a moment and say that again.") from exc
        raise RuntimeError(f"The chat brain refused the request ({exc.code}).") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError("MiniCPM is not running yet. It may still be starting; if it never does, run install.bat.") from exc
    with r:
        for raw in r:
            line = raw.decode("utf-8", "ignore").strip()
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if payload == "[DONE]":
                break
            choices = json.loads(payload).get("choices") or [{}]
            tok = (choices[0].get("delta") or {}).get("content") or ""
            if tok:
                yield tok
