## graphify

This project has a knowledge graph at graphify-out/ with god nodes, community structure, and cross-file relationships.

Rules:
- When graphify-out/graph.json exists, run `graphify query "<question>"` before your first grep, search or source-file read for a codebase question, and put this rule in every subagent prompt that explores code. Read raw files only for lines the graph or an earlier read already located. Use `graphify path "<A>" "<B>"` for relationships and `graphify explain "<concept>"` for focused concepts. These return a scoped subgraph, usually much smaller than GRAPH_REPORT.md or raw grep output.
- If graphify-out/wiki/index.md exists, use it for broad navigation instead of raw source browsing.
- Read graphify-out/GRAPH_REPORT.md only for broad architecture review or when query/path/explain do not surface enough context.
- After modifying code, run `graphify update .` to keep the graph current (AST-only, no API cost).
- A committed graphify-out/graph.json is rewritten whole on every build, so a large diff to it in a pull request is expected. Do not flag it as churn or suggest skipping the graph rebuild or its hooks.

## Plans

Next big goal: a live, real-time avatar (a home-PC version of Nuance Labs' Emma). Plan and steps in ROADMAP.md.

## Current state (2026-12-30, v2.1.0)

Engine: MiniCPM-o 4.5 (hearing, sight, replies; 32 GB Max uses Gemma + Parakeet instead, below), Qwen3-TTS through faster-qwen3-tts (ml/voice, port 8774),
FlashHead-Lite face in 4-bit. Made for 32 GB. MiniCPM's bits follow the card (hardware.minicpm_bits); 16 and 24 GB were tried only by simulation (16 GB: peak 15.8 GB). AVATAR_VRAM_GB=16 pretends.

- Run: "AI Avatar Studio App|Web.bat" (ask 8) and "... (Max Quality).bat" (ask 16; exe: --max) call tools/start.bat; hardware.minicpm_bits drops one step below 30 GB (16 GB: always 4). Stop AI Avatar Studio.bat.
- Install: install.bat and the exe both use installer.py (uv, three venvs, models, FFmpeg). Each venv has a pinned requirements file.
  mediapipe is added with --no-deps (0.10.9 is gone from PyPI; newer ones ask for numpy<2).

Open:
- Linux: from source only (install.sh, start.sh, build_linux.sh); no Linux download. Run on Ubuntu (WSL) only; mic, camera, app window untested.
- A from-nothing install passed (about 20 min) on this PC; the exe has not run a full install of its own.
- Faces: sentences now continue from each other; the user has not reported on it in detail.

Tried and rejected: Ditto face (mouth like a puppet), FlashHead Pro (6x slower than Lite), OpenBMB's 4-bit model (slower on Windows),
Qwen3-TTS 0.6B (barely faster, drifts off-voice more). SoulX-LiveAct is too slow for one 5090.

Tests: tests/text.py (spoken text, no models), tests/smoke.py (starts the app if needed, one real chat turn; takes over an open chat).
app/chat.py is split into llm, voice, prompts, memory, pronounce, speech_text.

Replies are streamed sentence by sentence (tags backup-before-streaming, backup-before-hearing-first). In ml/minicpm/server.py hearing pauses
the writing, and /drop abandons a reply. Never read the model's word stream again after it ends: it waits for ever.
Noise: app/voice.py _has_voice (Praat: a pitch held 60 ms) drops typing/rain/knocks before the model hears them; whispers are dropped too.
(Silero VAD would be the sturdier choice.)
Face video is streamed while it is rendered (renderer writes fragmented MP4, no sound; app serves it at /api/reply-video; a ".writing"
file beside it until done). AVATAR_STREAM_VIDEO=off: the old whole-file way. Before it: tag backup-before-video-streaming.
Delay, measured 2026-12-14 (8-bit): first sound 2.5-5 s after your words arrive (plus 1-1.6 s end-of-speech wait and hearing). Per chunk:
model, then voice (~0.4x its length), then about 1 s until the face can start.
The first sentence is released clause by clause (AVATAR_OPENING, 32 characters); note-taking gives way to a reply (app/memory.py _stop_notes).
Still open: pauses of up to 3 s near the start of long answers; the small model dodges or answers oddly at times.
Demo: demo/franklin_d_roosevelt (public domain, the only person ever published; data/ is never committed), copied in on a first start with
nobody there (app/storage.py add_demo).
Chat screen: Mic and Camera on/off buttons, default devices only. End-of-speech wait 700/1000/1300 ms (static/voice-chat.js); the face compile cache is data/cache (start_all.py).
Tried and rejected (2026-12-23): pausing MiniCPM while the voice makes a chunk made first sound 15 s late and gaps longer; the voice is slow by itself (retakes: 'high or low', up to 8 tries on short lines).

Voices: the clip picked on the Voice screen (voice/selected.txt) is used alone; with none picked, voice/reference.wav as it is, else every recording.
People: app/people.py recognises faces (OpenCV, CPU); data/people/<name>_<id>.json. Notes about an unrecognised person are not saved.

Who is talking (2026-12-30): face (app/people.py) and voice (app/voiceprint.py, CPU); notes about a person are shared by all avatars in
data/people, learned.txt holds only facts about that avatar. Chat screen has a Max button (restarts only MiniCPM; exit code 3).
Not yet tried with real microphone or a second person: voice recognition, "are you a different {name}?", "no, I said ...".
32 GB Max = Gemma 4 26B + Parakeet (ml/gemma/server.py, same API as MiniCPM's, port 8773; llama.cpp on 8775). The user likes it. Max is
remembered (data/max_mode); installer.py fetches Gemma on a new 32 GB install, the button asks before fetching the other model. The download
dialog has not been seen on screen and no from-nothing install has been run since. Restore point before Gemma: tag backup-before-gemma.
