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

## Current state (2026-12-13)

This folder is the only working copy. Start it with `Start AI Avatar Studio App.bat` (MiniCPM-o 4.5 at 16-bit for hearing and replies, Qwen3-TTS voice, FlashHead-Lite face in
4-bit); `Start AI Avatar Studio 8-bit.bat` and `... 4-bit.bat` compress MiniCPM as it loads. `Stop AI Avatar Studio.bat` stops everything.
The local commits for the MiniCPM engine and the later changes are not pushed; the later changes are not committed.

Waiting on the user: run the same kind of chat at 16-bit, then 4-bit, to see whether 4-bit causes repeated sentences and replies that ignore
what was said. Read `data/_server.log` after each run (the next start overwrites it). A 16-bit session with the camera worked well before.

People: app/people.py recognises faces (OpenCV, CPU) and keeps each named person's notes in data/people/<name>_<id>.json (not shown in the app yet). Tested with profile photos
and MiniCPM, not yet with the live webcam. Notes about an unrecognised person are not saved.

Open:
- Avatar frames "jump around": sentences of a reply now continue from each other (only the last returns to rest). Waiting on the user to look. If jumps remain, ask whether it is as a reply starts or ends.
- Repeated replies. MiniCPM's chat() defaults to num_beams=3, repetition_penalty=1.02; trying 1 and 1.1 only partly helped (not in the code now).
- Replies are slow mainly because of writing and speaking, not the face (Lite makes a 3 s line in about 1.5 s).

Tried and rejected: Ditto face (mouth like a puppet), FlashHead Pro (6x slower than Lite), OpenBMB's official 4-bit model (slower on Windows),
the newer FlashHead speed-ups (about 3% faster). SoulX-LiveAct is too slow for one 5090.

Voices: the clip picked on the Voice screen (voice/selected.txt) is used alone; with none picked, `voice/reference.wav` as it is, else every recording. The `_ref*` working copies are remade at each chat start.
`_archive/` (excluded from git, contains personal recordings, never commit) holds spare recordings and unfinished code from deleted copies.
