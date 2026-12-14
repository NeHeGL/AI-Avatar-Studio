# Roadmap

## Goal: a live, real-time avatar (a home-PC version of Nuance Labs' "Emma")

Nuance Labs' Emma (launched November 2026) is a persona you **video chat with live**: the face moves and talks as
the reply is spoken, with no clip-by-clip waiting. We want AI Avatar Studio to work the same way on one consumer PC,
accepting lower image quality in exchange for live response. It looks entirely possible, but it needs a lot of
changes: most of the pipeline is built around finished clips, not streams.

### Where we are now

- Pipeline: MiniCPM-o (hearing and replies) -> voice (Qwen3-TTS) -> face video (SoulX-FlashHead-Lite) -> play.
- Replies are spoken in parts while the model writes, and each part's face video plays while it is still being
  rendered; "waiting" animations cover the gaps. On an RTX 5090 first sound comes about 4 to 7 seconds after the
  user stops talking (end-of-speech wait, hearing, model, voice, about 1 second of face).
- The model's writing speed (8-bit) and the voice taking a whole part at a time are now as large as the face.

### What has to change

1. **A real-time face model.** It has to keep up with speech at about 25 to 30 frames per second, frame by frame. Candidates, from fastest to best looking:
   - **Mouth-only lip sync** (Wav2Lip / MuseTalk style): one looping base video, only the mouth region repainted
     from the audio. Fast enough to be live; head and eyes only move as much as the base loop does.
   - **Motion-driven talking head** (LivePortrait / Ditto style): one photo, head motion, blinks and expression
     predicted from the audio, frame-by-frame warping. Looks more alive; less detail than a video diffusion model.
   - **Keep FlashHead but stream its frames**: only if its per-frame speed is high enough. Measure first.
   (Speeds quoted by those projects are their own claims; verify on our cards.)
2. **Stream everything, end to end.** Voice audio and face frames must stream together in sync, starting while the
   chat model is still writing. No whole-clip steps anywhere.
3. **Audio/video sync and pacing.** The face must follow the audio as it plays (jitter buffer, drop or repeat frames,
   never let the mouth drift from the voice).
4. **Barge-in.** The user can interrupt mid-sentence: stop the voice and the face cleanly and start listening.
5. **Latency budget.** Aim for the first word about 1 to 2 seconds after the user stops talking. That means the chat
   model's first sentence must come fast (short first sentence, warm model, maybe a smaller model on 16 GB).
6. **Robustness.** Emma went viral for falling apart when asked to say "A" 100 times (distorted audio, eerie laugh).
   Test our voice and face streams on long repeats, nonsense, singing and very long replies.
7. **Hardware.** Keep the 16 GB card working: all models resident together (chat, voice, hearing, live face),
   nothing swapping during a conversation.

### First steps

1. Measure FlashHead's real per-frame speed on the RTX 5090.
2. Prototype one real-time face model (mouth-only first, it is the simplest) driven by a recorded voice clip, next to
   the current FlashHead output, and compare look and speed.
3. Only then rebuild the playback path as a stream (voice + frames), keeping the current clip mode as a fallback.
