/**
 * Hands-free microphone conversation: mic (echo-cancelled) -> simple voice-activity detection -> 16 kHz WAV -> heard (/api/chat/hear)
 * -> your unanswered line -> reply (/api/chat/turn) -> streamed sentences of reply audio, played one after another.
 * It listens only on your turn, and (with a webcam) only to someone facing the screen whose mouth is moving.
 */
import { createFaceWatch } from "/static/face-watch.js?v=5";

const MOUTH_SHARE = 0.3; // of the camera's looks while a sound lasts, how many must show your mouth moving

function encodeWav16k(chunks, inRate) {
  let total = 0;
  for (const c of chunks) total += c.length;
  const merged = new Float32Array(total);
  let o = 0;
  for (const c of chunks) {
    merged.set(c, o);
    o += c.length;
  }
  const ratio = inRate / 16000;
  const n = Math.floor(merged.length / ratio);
  const pcm = new Int16Array(n);
  for (let i = 0; i < n; i++) {
    const a = Math.floor(i * ratio);
    const b = Math.max(a + 1, Math.floor((i + 1) * ratio));
    let s = 0;
    for (let k = a; k < b && k < merged.length; k++) s += merged[k];
    const v = Math.max(-1, Math.min(1, s / (b - a)));
    pcm[i] = v < 0 ? v * 32768 : v * 32767;
  }
  const buf = new ArrayBuffer(44 + pcm.length * 2);
  const dv = new DataView(buf);
  const w = (off, str) => [...str].forEach((ch, i) => dv.setUint8(off + i, ch.charCodeAt(0)));
  w(0, "RIFF");
  dv.setUint32(4, 36 + pcm.length * 2, true);
  w(8, "WAVEfmt ");
  dv.setUint32(16, 16, true);
  dv.setUint16(20, 1, true);
  dv.setUint16(22, 1, true);
  dv.setUint32(24, 16000, true);
  dv.setUint32(28, 32000, true);
  dv.setUint16(32, 2, true);
  dv.setUint16(34, 16, true);
  w(36, "data");
  dv.setUint32(40, pcm.length * 2, true);
  new Int16Array(buf, 44).set(pcm);
  return new Blob([buf], { type: "audio/wav" });
}

function blobToBase64(blob) {
  return new Promise((resolve, reject) => {
    const r = new FileReader();
    r.onload = () => resolve(String(r.result).split(",")[1]);
    r.onerror = reject;
    r.readAsDataURL(blob);
  });
}

function b64ToBlob(b64, type) {
  const bin = atob(b64);
  const arr = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) arr[i] = bin.charCodeAt(i);
  return new Blob([arr], { type });
}

/**
 * @param {{name: string, playClip: (blob: Blob, videoUrl?: string) => Promise<void>, onStatus: (s: string) => void,
 *          onLevel: (v: number, threshold: number) => void, onLine: (who: "you"|"avatar", text: string) => void}} o
 */
export function createVoiceChat(o) {
  let ctx = null;
  let stream = null;
  let node = null;
  let superseded = false;
  let busy = false; // avatar is thinking or talking
  let introPending = true; // the opening introduction has not finished yet: it always comes first, so what you say before it is answered after it
  // The microphone is ignored while its voice plays (and a moment after) and while a recording is being heard. With a webcam it also listens
  // while the reply is being made: speaking then drops what has not been said yet. Without one it stays closed then, as anything in the room
  // would otherwise be answered.
  //
  // With a webcam, a sound only counts while someone facing the screen is moving their mouth, so a television or a voice in another room is
  // not answered. Without one (watch stays null) any voice clearly above the room noise counts.
  //
  // What you say is heard first (noise, music and its own echo are dropped and change nothing), then added to your UNANSWERED LINE: one
  // line in the conversation holding everything you have said or typed that it has not started to answer. It always answers the whole
  // line, and always the latest one. If you add words while it is thinking, it drops what it has not said and answers everything; if it is
  // already speaking, it finishes the sentence it is on. The opening introduction is the one thing that always runs whole.
  let noticeUntil = 0; // a message ("I did not catch that") stays on screen until then
  let noticePending = false;
  let voiceOutUntil = 0; // while (and just after) the avatar's own voice is playing, the microphone is ignored
  let voiceOut = false;
  let openLine = ""; // your unanswered line
  let lineShown = false; // it has a row in the conversation already: more words replace that row
  let muted = false;
  let stopped = false;
  let resumeAt = 0;
  let floor = 0.004; // running estimate of room noise
  let lastWordsAt = 0; // when the live transcript last grew: words that stop changing mean you have finished
  let liveText = "";
  let longestQuietMs = 0; // the longest pause inside the current stretch of sound
  let speaking = false;
  let loud = 0;
  let quietMs = 0;
  let chunks = [];
  let preroll = [];
  let watch = null; // the webcam (see face-watch.js)
  let hearingNow = 0; // recordings still being turned into words
  let startedAt = 0; // when the recording in progress began
  let streamDone = false; // the whole reply has arrived
  let voicesLeft = 0; // sentences of it that have not finished being said
  let unseenLoud = 0; // how long a sound has gone on with nobody on camera saying it
  // All said: your turn starts now, although the picture may still be settling.
  const allSaid = () => streamDone && voicesLeft === 0;
  let speechMs = 0;
  // Speaking up on its own: if the room stays quiet it says something now and then, less and less often, and after the last
  // attempt it gets bored and stays quiet until the person says something again.
  const quietGaps = o.quietGapsSec || [12, 24, 40, 70, 115, 190, 320]; // seconds of silence before each attempt (+-25%), then it gets bored
  let nudges = 0;
  let lastActive = performance.now();
  let nudgeTimer = 0;
  let lastLoudAt = 0; // any sound above the room noise: it does not start talking on its own while you may be about to speak
  function maybeNudge() {
    if (stopped || busy || hearingNow || introPending || muted || speaking || loud > 0 || openLine || performance.now() - lastLoudAt < 6000 || nudges >= quietGaps.length) return;
    if (performance.now() - lastActive < quietGaps[nudges] * 1000 * (0.75 + Math.random() * 0.5)) return;
    nudges += 1;
    void runTurn({ nudge: nudges });
  }

  let replyStarted = false;
  let turnGreeting = false; // the reply being worked on is the opening introduction
  let turnLine = null; // the line of yours the reply being made answers (null when it speaks up on its own)
  let turnCtl = null; // aborting it tells the server to stop making the rest of the reply
  let skipped = false; // you said something newer: what it has not started saying of this reply is never played
  let playedInTurn = 0; // sentences of this reply that have been played
  let droppedUnheard = false; // the last reply was dropped before any of it was said: the next one is not

  /** More of what you said or typed: added to your unanswered line, then answered (see the top of this function). */
  function addWords(text) {
    nudges = 0;
    lastActive = performance.now();
    openLine = openLine ? `${openLine} ${text}` : text;
    o.onLine("you", openLine, lineShown);
    lineShown = true;
    // What it has not said yet is out of date (a sentence being said finishes). But never twice in a row without it saying anything:
    // sound that keeps coming would otherwise leave it silent for good.
    if (busy && !turnGreeting && !skipped && (playedInTurn > 0 || !droppedUnheard)) {
      droppedUnheard = playedInTurn === 0;
      skipRest();
    }
    answerLine();
  }

  /** The rest of the reply in progress is not played (the sentence being said finishes), and the server stops making it. */
  function skipRest() {
    skipped = true;
    o.onSkip?.();
    turnCtl?.abort();
  }

  /** Answer your unanswered line, if it is free to (otherwise this happens when the reply in progress or the introduction ends). */
  function answerLine() {
    if (stopped || busy || introPending || !openLine) return;
    const played = skipped ? playedInTurn : null; // the server keeps only what you really heard of a dropped reply (none: it said nothing)
    turnLine = openLine;
    void runTurn(played === null ? { text: openLine } : { text: openLine, played });
  }

  async function post(body, onEvent) {
    const res = await fetch("/api/chat/turn", {
      signal: turnCtl.signal,
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ canonical_name: o.name, token: o.token, image: watch?.working() ? watch.snapshot() : null, ...body }),
    });
    if (!res.ok || !res.body) throw new Error(`server said ${res.status}`);
    const reader = res.body.getReader();
    const dec = new TextDecoder();
    let buf = "";
    // Play sentences in order while later ones are still being generated.
    let chain = Promise.resolve();
    for (;;) {
      let value, done;
      try {
        ({ value, done } = await reader.read());
      } catch (e) {
        if (e?.name !== "AbortError") throw e;
        break; // you said something newer: the sentence being said finishes below, the rest is skipped
      }
      if (done) break;
      buf += dec.decode(value, { stream: true });
      let nl;
      while ((nl = buf.indexOf("\n")) >= 0) {
        const line = buf.slice(0, nl).trim();
        buf = buf.slice(nl + 1);
        if (!line) continue;
        const ev = JSON.parse(line);
        if (ev.type === "say") {
          replyStarted = true;
          const blob = b64ToBlob(ev.audio, "audio/wav");
          voicesLeft++;
          let counted = false;
          const spokenOut = () => {
            if (!counted) voicesLeft--;
            counted = true;
          };
          chain = chain.then(async () => {
            // You are saying something: it waits to hear what, and does not talk over you.
            while (!stopped && !skipped && (speaking || hearingNow)) await new Promise((r) => setTimeout(r, 100));
            if (stopped || skipped) return spokenOut(); // closed, or you said something newer: never played
            let voiceTimer = 0;
            const voiceDone = () => {
              clearTimeout(voiceTimer);
              if (!voiceOut) return;
              voiceOut = false;
              spokenOut();
              lastState = "";
              // Its own voice fades out of the room. With the camera checking who is talking, a short wait is enough, and you can answer at once.
              voiceOutUntil = performance.now() + (watch?.working() ? 300 : 900);
            };
            try {
              // "Speaking" (and the deaf microphone) lasts only while its voice is really playing: from the moment it starts until the voice
              // ends (the picture may run on a little longer while the head settles). The words appear when it starts.
              return await o.playClip(blob, ev.video_url || "", (secs) => {
                voiceOut = true;
                lastState = "";
                playedInTurn++;
                droppedUnheard = false;
                // it is answering your line: what you say next starts a new one. Words you added while it was thinking were not part of
                // what it is answering: they get their own line after this sentence, and are answered next.
                let added = "";
                if (turnLine !== null && openLine.startsWith(turnLine)) {
                  added = openLine.slice(turnLine.length).trim();
                  if (added) o.onLine("you", turnLine, true);
                  openLine = added;
                  lineShown = false;
                  turnLine = null;
                }
                o.onSpeak?.(ev.text, secs);
                if (added) {
                  o.onLine("you", added);
                  lineShown = true;
                }
                if (Number.isFinite(secs) && secs > 0) voiceTimer = setTimeout(voiceDone, secs * 1000 + 150);
              }, ev.more);
            } finally {
              voiceDone();
              spokenOut();
            }
          });
        } else {
          onEvent?.(ev);
        }
      }
    }
    streamDone = true;
    await chain;
  }

  function runTurn(body, retried = false) {
    return runTurnInner(body, retried);
  }
  async function runTurnInner(body, retried = false) {
    busy = true;
    replyStarted = false;
    turnGreeting = body.nudge === 9; // the introduction
    if (body.nudge) turnLine = null;
    turnCtl = new AbortController();
    skipped = false;
    playedInTurn = 0;
    streamDone = false;
    voicesLeft = 0;
    let failed = "";
    try {
      await post(body, (ev) => {
        if (ev.type === "superseded") superseded = true;
        if (ev.type === "error") failed = ev.message;
      });
    } catch (e) {
      if (e?.name !== "AbortError") failed = e.message || String(e); // aborted before the reply began to stream: nothing was said
    }
    turnCtl = null;
    if (superseded) {
      api.stop();
      o.onSuperseded?.();
      return;
    }
    if (turnGreeting && !replyStarted && !retried && !stopped) {
      busy = false;
      return runTurnInner(body, true); // the introduction did not come out: try once more, it must be the first thing it does
    }
    if (failed) {
      o.onStatus(`Problem: ${failed}`);
      noticeUntil = performance.now() + 5000; // keep the message on screen instead of replacing it at once with "Your turn"
      noticePending = true;
      if (openLine === turnLine) {
        openLine = ""; // not tried again and again: say it again (or type it) to retry
        lineShown = false;
      }
    }
    if (!allSaid()) resumeAt = performance.now() + 400; // nothing was said: let the room go quiet before listening again
    busy = false;
    if (body.nudge) lastActive = performance.now();
    answerLine(); // you said something newer while it was busy: answer that now
    lastState = ""; // report the new state on the next audio tick
  }

  /** What the microphone recorded: heard first (in order, one recording at a time), and added to your line if it was words. */
  let hearing = Promise.resolve();
  function hear(got) {
    hearingNow++; // the microphone closes now, not only once the words are back
    hearing = hearing.then(async () => {
      try {
        const b64 = await blobToBase64(encodeWav16k(got, ctx.sampleRate));
        const r = await fetch("/api/chat/hear", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ canonical_name: o.name, audio_base64: b64 }),
        });
        const j = await r.json();
        if (stopped) return;
        if (j.text) {
          addWords(j.text);
        } else if (!busy && j.ignored && j.ignored !== "echo") {
          // heard something but not words (or too quiet): say so, instead of silently waiting (its own echo is dropped quietly)
          o.onStatus(j.ignored === "too quiet" ? "I could not hear that. A little louder, please?" : "I did not catch that. Could you say it again?");
          noticeUntil = performance.now() + 3000;
          noticePending = true;
        }
      } catch {
        /* not heard: nothing changes */
      } finally {
        hearingNow--;
      }
    });
  }

  // While it thinks or talks the mic records nothing; typing is blocked only while it talks.
  let lastState = "";
  function reportState() {
    const now = performance.now();
    // "Speaking" only while its clip is really playing (the page writes that line itself, with the model's name, when the voice starts).
    // thinking: it is making the reply or waiting for the next part. listening: it has nothing to say. In both you can talk.
    const eyes = watch?.working() ? watch : null;
    const st = voiceOut ? "speak" : ((busy || introPending) && !allSaid()) || hearingNow ? (speaking ? "hearing" : eyes && !muted && !turnGreeting && !introPending && !hearingNow ? "open" : "think") : muted ? "muted" : eyes && !speaking && !eyes.faces() ? "unseen" : "listen";
    if (st === lastState) return;
    lastState = st;
    o.onState?.({ listening: st === "listen" || st === "open" || st === "hearing", canType: st !== "speak" });
    if (st === "think") o.onStatus("Thinking… (you can type)");
    else if (st === "open") o.onStatus("Thinking… (you can talk or type)");
    else if (st === "muted") o.onStatus("Mic off. You can still type.");
    else if (st === "listen" && now >= noticeUntil) o.onStatus("🎤 Your turn — I'm listening");
    else if (st === "unseen" && now >= noticeUntil) o.onStatus("📷 Your turn — look at the camera so I know you're talking to me");
  }

  let liveWords = 0; // real words found in this recording so far (none until it has been heard)

  /** Stop the recording in progress and throw it away. */
  function drop() {
    speaking = false;
    o.onPartial?.("");
    chunks = [];
    preroll = [];
    loud = 0;
  }

  function startSpeaking() {
    startedAt = performance.now();
    liveWords = 0;
    liveText = "";
    lastWordsAt = performance.now();
    speaking = true;
    loudMs = 0;
    chunks = [...preroll];
    speechMs = 0;
    quietMs = 0;
    longestQuietMs = 0;
    o.onStatus("Listening…");
  }

  function onAudio(e) {
    const x = e.inputBuffer.getChannelData(0);
    let sum = 0;
    for (let i = 0; i < x.length; i++) sum += x[i] * x[i];
    const rms = Math.sqrt(sum / x.length);
    const ms = (x.length / ctx.sampleRate) * 1000;
    const now = performance.now();
    const ownVoice = voiceOut || now < voiceOutUntil;
    const threshold = Math.max(0.01, floor * 3.2);
    const eyes = watch?.working() ? watch : null;
    const making = busy && !allSaid() && (turnGreeting || !eyes); // making a reply that you cannot cut into
    const notMyTurn = making || (introPending && !allSaid()) || hearingNow > 0;
    const ignoring = muted || ownVoice || notMyTurn || now < resumeAt; // the microphone is not being listened to right now
    watch?.setActive(!muted && !ownVoice && !notMyTurn);
    o.onLevel(ignoring ? 0 : rms, threshold); // so the level bar stays flat
    reportState();
    if (noticePending && now >= noticeUntil) {
      noticePending = false;
      lastState = "";
    }
    if (ignoring) {
      // Only the short settling time after a reply keeps sound (so your first words are not lost); nothing recorded while it talked,
      // or just after, is ever kept: that would be its own voice.
      const settling = !muted && !ownVoice && !notMyTurn;
      const kept = settling ? preroll : [];
      drop();
      if (settling) {
        kept.push(new Float32Array(x));
        if (kept.length > 24) kept.shift();
        preroll = kept;
      }
      return;
    }
    if (!speaking) {
      if (rms < threshold) floor = floor * 0.97 + rms * 0.03; // learn the room only while it is quiet
      preroll.push(new Float32Array(x));
      if (preroll.length > 24) preroll.shift(); // ~1 s kept from before the trigger so the start of a sentence is not clipped
      loud = rms > threshold ? loud + 1 : 0;
      if (rms > threshold && (!eyes || now - eyes.lastTalkAt() < 600)) lastLoudAt = performance.now(); // a television does not hold it back
      const mouth = !eyes || now - eyes.lastTalkAt() < 600;
      if (loud >= 2 && mouth) startSpeaking();
      // Say why a sound is being passed over, instead of just sitting there.
      unseenLoud = rms > threshold && !mouth ? unseenLoud + ms : Math.max(0, unseenLoud - ms / 4);
      if (unseenLoud > 500) {
        unseenLoud = 0;
        o.onStatus("📷 I hear something, but I don't see your mouth moving");
        noticeUntil = now + 2500;
        noticePending = true;
      }
      return;
    }
    chunks.push(new Float32Array(x));
    speechMs += ms;
    if (rms > threshold * 1.6) loudMs += ms;
    if (!eyes && speechMs > 8000 && loudMs < speechMs * 0.2 && liveWords < 3) {
      // "speaking" for 8 s but almost never clearly above the room: that is noise (a fan, a hum), not you. Drop it and learn the room.
      floor = Math.max(floor, rms * 0.5);
      drop();
      return;
    }
    // Show what it hears only when the sound is clearly louder than the room (your voice close to the microphone), so background
    // talking does not flash in the message box.
    quietMs = rms < threshold * 0.8 ? quietMs + ms : 0;
    longestQuietMs = Math.max(longestQuietMs, quietMs);
    if (!eyes && speechMs > 6000 && longestQuietMs < 400 && liveWords < 3) {
      // 6 s of sound with no real pause at all: a TV, a crowd, a fan. A person talking to the avatar pauses. Drop it, and raise the
      // threshold so only a clearly louder voice (yours, close to the microphone) starts a turn.
      floor = Math.max(floor, rms * 0.7);
      drop();
      return;
    }
    // The end of what you said: a short remark ends after a short pause (so it is answered while it is still a short sentence), a long
    // one waits a little longer for you to breathe. Words that stopped changing also end it, so a hum or a fan that never goes quiet
    // cannot keep the turn open.
    const spoken = speechMs - quietMs;
    const endQuiet = spoken < 3500 ? 1000 : spoken < 8000 ? 1300 : 1600;
    const wordsDone = liveWords >= 1 && spoken > 1500 && performance.now() - lastWordsAt > 1800;
    // Your mouth staying still a good while ends it too, so a television that never goes quiet cannot keep the turn open. The wait is long
    // on purpose: some words ("blue") barely move the mouth, and the camera can miss them.
    const mouthStill = eyes ? now - eyes.lastTalkAt() : 0;
    const mouthDone = mouthStill >= 2500;
    // The mic closes once this is sent, so with the camera to say when you have finished, a long story is not cut at 15 seconds.
    if (quietMs >= endQuiet || mouthDone || wordsDone || speechMs > (eyes ? 60000 : 15000)) {
      let got = chunks;
      // Only when the sound never went quiet is the end trimmed; a recording that ended in quiet is sent whole.
      if (mouthDone && quietMs < endQuiet) got = got.slice(0, got.length - Math.floor((mouthStill - 1500) / ms));
      // Your mouth has to move through a good part of the sound, not just once: a twitch while an iPad or television plays is not you.
      // When the camera ended it (mouth still, sound going on), only the part up to then is judged, and never less than 2 s.
      const heardUntil = mouthDone && quietMs < endQuiet ? Math.max(eyes.lastTalkAt(), startedAt + 2000) : performance.now() - quietMs;
      const seen = !eyes || (eyes.talkedMs(startedAt - 1000) >= 200 && eyes.talkShare(startedAt - 300, heardUntil) >= MOUTH_SHARE);
      drop();
      if (speechMs - quietMs < (eyes ? 200 : 350) || !seen) { // with the camera agreeing, a very short word counts
        o.onStatus(seen ? "Listening… just talk." : "📷 I heard that, but didn't see you say it");
        noticeUntil = now + 2500;
        noticePending = true;
        return; // a click or cough, or a sound nobody on camera was making
      }
      hear(got);
    }
  }

  let micSource = null;

  /** Listen with this microphone ("" or one that has gone: the system's own choice). Switching keeps the conversation going. */
  async function openMic(deviceId) {
    const audio = { echoCancellation: true, noiseSuppression: true, autoGainControl: true };
    let next;
    try {
      next = await navigator.mediaDevices.getUserMedia({ audio: deviceId ? { ...audio, deviceId: { exact: deviceId } } : audio });
    } catch (e) {
      if (!deviceId || e?.name === "NotAllowedError") throw e;
      next = await navigator.mediaDevices.getUserMedia({ audio });
    }
    if (stopped || muted) {
      next.getTracks().forEach((t) => t.stop()); // switched off meanwhile: do not keep it open
      return;
    }
    micSource?.disconnect();
    stream?.getTracks().forEach((t) => t.stop());
    stream = next;
    micSource = ctx.createMediaStreamSource(stream);
    micSource.connect(node);
  }

  /** Watch with this camera; "off" for none (then any nearby voice counts, and the model is told it cannot see). */
  async function openCamera(deviceId) {
    watch?.stop();
    watch = null;
    drop();
    lastState = "";
    if (deviceId === "off") return;
    try {
      let w;
      try {
        w = await createFaceWatch(deviceId);
      } catch (e) {
        if (!deviceId) throw e;
        w = await createFaceWatch(); // the chosen one has gone
      }
      if (stopped) w.stop();
      else watch = w;
    } catch (e) {
      console.warn("no camera watching, any nearby voice counts:", e);
    }
  }

  const api = {
    async start(micId, cameraId) {
      const AC = window.AudioContext || window.webkitAudioContext;
      ctx = new AC();
      await ctx.resume();
      node = ctx.createScriptProcessor(2048, 1, 1);
      node.onaudioprocess = onAudio;
      const sink = ctx.createGain();
      sink.gain.value = 0;
      node.connect(sink);
      sink.connect(ctx.destination);
      await openMic(micId);
      await openCamera(cameraId);
      // no microphone chosen: use the camera's own, so sound and picture come from the same place
      if (!micId && watch?.groupId) {
        const own = (await navigator.mediaDevices.enumerateDevices()).find(
          (d) => d.kind === "audioinput" && d.groupId === watch.groupId && d.deviceId !== "default" && d.deviceId !== "communications");
        if (own) await openMic(own.deviceId);
      }
      nudgeTimer = setInterval(() => {
        if (muted) reportState();
        maybeNudge();
      }, 1000);
    },
    openMic,
    openCamera,
    watching: () => !!watch,
    micInUse: () => stream?.getAudioTracks()[0]?.getSettings().deviceId || "",
    /** Open the conversation: the model writes a proper hello for this person and this moment. */
    greet: async () => {
      try {
        await runTurn({ nudge: 9 });
      } finally {
        introPending = false;
        answerLine(); // what you said or typed while it was still getting ready
      }
    },
    /** Restart the silence clock (after the greeting). */
    touch() {
      lastActive = performance.now();
      nudges = 0;
    },
    sendText(text) {
      addWords(text);
    },
    /** The microphone off is really off: the device is let go, as the camera is. */
    async setMuted(m, micId) {
      muted = m;
      if (m) {
        drop();
        micSource?.disconnect();
        micSource = null;
        stream?.getTracks().forEach((t) => t.stop());
        stream = null;
      } else await openMic(micId);
      o.onStatus(m ? "Mic off. You can still type." : "Listening… just talk.");
    },
    get muted() {
      return muted;
    },
    stop() {
      stopped = true;
      clearInterval(nudgeTimer);
      try {
        node?.disconnect();
        watch?.stop();
        stream?.getTracks().forEach((t) => t.stop());
        ctx?.close();
      } catch {
        /* ignore */
      }
    },
  };
  return api;
}
