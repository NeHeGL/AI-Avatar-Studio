import { createVoiceChat } from "/static/voice-chat.js?v=78";
import { loadAvatarFace } from "/static/avatar-face.js?v=49";

/**
 * The chat avatar: the person's photo with its waiting animations and lip-sync reply videos, plus the voice chat.
 * If the prepared photo is not available for a person, the still photo stays on screen and the voice still works.
 *
 * @param {HTMLElement} stageEl .avatar-stage
 * @param {object} profile profile_summary from API
 * @returns {() => void} teardown
 */
export function mountAvatarPlayer(stageEl, profile, hooks = {}) {
  const name = profile.display_name || profile.canonical_name || "Avatar";
  const frames = (profile.scan_frames?.length ? profile.scan_frames : profile.scan_previews) || [];
  const stillPhoto = profile.avatar_face_url || frames[0]?.url || "";

  // The first picture on screen is the person's prepared photo (the rest frame once their animations exist), never the raw scan
  // photo, so nothing in a different crop flashes up before the avatar loads.
  const personBase = (stillPhoto.match(/^(.*\/profiles\/[^/]+)\/photo\//) || [])[1] || "";
  const mediaBase = personBase ? personBase + "/cache" : "";
  const firstPic = mediaBase ? `${mediaBase}/face/idle_bank/rest.jpg?t=${Date.now()}` : stillPhoto;

  stageEl.innerHTML = `
    <div class="stage-cols">
    <div class="stage-left">
    <div class="avatar-figure mesh has-face" id="avatar">
      ${stillPhoto ? `<img id="avatar-still" src="${escapeAttr(firstPic)}" alt="" style="position:absolute;inset:0;width:100%;height:100%;object-fit:cover;object-position:center;" />` : ""}
    </div>
    <h2>${escapeHtml(name)}</h2>
    <p id="avatar-status" class="avatar-note muted attention">Permissions: please allow your microphone</p>
    <div class="chat-meter" title="Your microphone level"><div class="chat-meter-bar" id="chat-meter-bar"></div><div class="chat-meter-thr" id="chat-meter-thr"></div></div>
    </div>
    <div class="stage-right">
    <div class="chat-log" id="chat-log" aria-live="polite"></div>
    <form class="chat-type" id="chat-type" autocomplete="off">
      <input id="chat-input" type="text" maxlength="4000" placeholder="…or type a message" />
      <button type="submit" class="btn-ghost">Send</button>
    </form>
    <audio id="avatar-audio" preload="auto"></audio>
    <div class="avatar-actions btn-row chat-buttons">
      <div class="dev-btns">
        <button type="button" class="btn-ghost dev-btn" id="chat-mic" disabled><span class="dev-ico"><svg viewBox="0 0 24 24" width="20" height="20" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><rect x="9" y="2" width="6" height="12" rx="3"/><path d="M5 11a7 7 0 0 0 14 0M12 18v4M8 22h8"/></svg></span><span class="dev-name">Mic On</span></button>
        <button type="button" class="btn-ghost dev-btn" id="chat-cam" disabled><span class="dev-ico"><svg viewBox="0 0 24 24" width="20" height="20" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><rect x="2" y="6" width="13" height="12" rx="2"/><path d="M15 10.5 22 7v10l-7-3.5"/></svg></span><span class="dev-name">Camera On</span></button>
      </div>
      <button type="button" class="btn-ghost" id="back-profile"><span class="dev-ico"><svg viewBox="0 0 24 24" width="20" height="20" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><circle cx="12" cy="12" r="3"/><path d="M19.4 15a1.65 1.65 0 0 0 .33 1.82l.06.06a2 2 0 1 1-2.83 2.83l-.06-.06a1.65 1.65 0 0 0-1.82-.33 1.65 1.65 0 0 0-1 1.51V21a2 2 0 0 1-4 0v-.09A1.65 1.65 0 0 0 9 19.4a1.65 1.65 0 0 0-1.82.33l-.06.06a2 2 0 1 1-2.83-2.83l.06-.06a1.65 1.65 0 0 0 .33-1.82 1.65 1.65 0 0 0-1.51-1H3a2 2 0 0 1 0-4h.09A1.65 1.65 0 0 0 4.6 9a1.65 1.65 0 0 0-.33-1.82l-.06-.06a2 2 0 1 1 2.83-2.83l.06.06a1.65 1.65 0 0 0 1.82.33H9a1.65 1.65 0 0 0 1-1.51V3a2 2 0 0 1 4 0v.09a1.65 1.65 0 0 0 1 1.51 1.65 1.65 0 0 0 1.82-.33l.06-.06a2 2 0 1 1 2.83 2.83l-.06.06a1.65 1.65 0 0 0-.33 1.82V9a1.65 1.65 0 0 0 1.51 1H21a2 2 0 0 1 0 4h-.09a1.65 1.65 0 0 0-1.51 1z"/></svg></span><span>Back to Profile Settings</span></button>
    </div>
    </div>
  `;
  document.body.classList.add("wide-stage"); // this screen uses the wider frame

  const stillEl = stageEl.querySelector("#avatar-still");
  if (stillEl && mediaBase) {
    // rest frame -> prepared photo -> raw scan photo, whichever exists first
    const chain = [`${mediaBase}/face/source.jpg`, stillPhoto];
    stillEl.addEventListener("error", () => {
      const next = chain.shift();
      if (next) stillEl.src = next;
    });
  }
  const audio = stageEl.querySelector("#avatar-audio");
  const statusEl = stageEl.querySelector("#avatar-status");
  const logEl = stageEl.querySelector("#chat-log");
  const meterBar = stageEl.querySelector("#chat-meter-bar");
  const meterThr = stageEl.querySelector("#chat-meter-thr");
  let chat = null;
  let avatarFace = null; // the photo, its waiting animations and the reply videos
  let destroyed = false;
  let chatBrainFoot = ""; // the model that does the thinking, shown while it thinks
  let chatVoiceFoot = ""; // the model that does the speaking, shown while it speaks
  let chatEarsFoot = ""; // the model that does the listening, shown while it listens

  // Load the face layer straight away so the photo and its animations show while the chat models start.
  const avatarFaceReady = loadAvatarFace(stageEl, profile, { onNote: (m) => !destroyed && (statusEl.textContent = m) }).catch(() => null);
  avatarFaceReady.then((c) => {
    if (destroyed) c?.dispose();
    else avatarFace = c;
  });

  /** Play one spoken sentence: a video of the person saying it when there is one, otherwise just the voice. */
  let clipGen = 0; // bumped when you say something newer: sentences still waiting their turn are never played
  async function playClip(blob, videoUrl = "", onSpeak = null, more = false) {
    if (destroyed) return;
    const gen = clipGen;
    await avatarFace?.whenIdle();
    if (gen !== clipGen) return;
    if (avatarFace && videoUrl) {
      const played = await avatarFace.playReply(videoUrl, blob, (secs) => {
        statusEl.textContent = "Speaking…" + chatVoiceFoot; // only now: its voice has really started
        onSpeak?.(secs);
      }, more);
      // a reply video is single-use: once it has played, the server throws it away
      setTimeout(() => {
        fetch("/api/chat/reply-played", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ video_url: videoUrl }),
        }).catch(() => {});
      }, 3000);
      if (played) return;
    }
    avatarFace?.release(); // no video for this sentence: the voice plays over the still picture
    audio.src = URL.createObjectURL(blob);
    audio.addEventListener("playing", () => {
      statusEl.textContent = "Speaking…" + chatVoiceFoot;
      onSpeak?.(audio.duration);
    }, { once: true });
    await new Promise((resolve) => {
      const done = () => {
        audio.removeEventListener("ended", done);
        audio.removeEventListener("error", done);
        resolve();
      };
      audio.addEventListener("ended", done);
      audio.addEventListener("error", done);
      audio.play().catch((err) => {
        console.error(err);
        statusEl.textContent = `Could not play audio (${err?.name || "error"}) — click the page once, then talk again.`;
        done();
      });
    });
    URL.revokeObjectURL(audio.src);
  }

  function addLine(who, text, replacePrevious = false, durSec = 0) {
    if (replacePrevious) {
      const olds = logEl.querySelectorAll(".chat-line.you");
      olds[olds.length - 1]?.remove(); // the earlier part of what you said: now part of this longer line
    }
    const row = document.createElement("p");
    row.className = `chat-line ${who}`;
    const prefix = who === "you" ? "You: " : who === "note" ? "" : `${name}: `;
    logEl.appendChild(row);
    if (who === "note") {
      row.textContent = text;
      logEl.scrollTop = logEl.scrollHeight;
    } else if (who !== "you") {
      // the words appear as they are spoken: revealed across the length of the speech
      const words = text.split(/\s+/).filter(Boolean);
      const total = (Number.isFinite(durSec) && durSec > 0.3 ? durSec : words.length * 0.33) * 940;
      const t0 = performance.now();
      const tick = () => {
        const f = Math.min(1, (performance.now() - t0) / total);
        row.textContent = prefix + words.slice(0, Math.max(1, Math.round(words.length * f))).join(" ");
        logEl.scrollTop = logEl.scrollHeight;
        if (f < 1 && !destroyed) setTimeout(tick, 60);
      };
      tick();
    } else {
      row.textContent = prefix + text;
      logEl.scrollTop = logEl.scrollHeight;
    }
  }

  async function startChat() {
    try {
      statusEl.textContent = "Permissions: please allow your microphone";
      statusEl.classList.add("attention");
      const r = await fetch("/api/chat/start", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ canonical_name: profile.canonical_name }),
      });
      const j = await r.json();
      if (j.status !== "ok") throw new Error(j.message || "chat could not start");
      if (destroyed) return;
      chatBrainFoot = j.llm_name ? ` (${j.llm_name}${j.llm_mode ? `, ${j.llm_mode}` : ""})` : "";
      chatEarsFoot = j.ears_name ? ` (${j.ears_name})` : "";
      chatVoiceFoot = j.voice_name ? ` (${j.voice_name})` : "";
      chat = createVoiceChat({
        name: profile.canonical_name,
        token: j.token,
        playClip,
        onSuperseded: () => {
          audio.pause();
          statusEl.textContent = "Chat moved to another window — close the extra avatar tabs, then reload this one.";
        },
        onStatus: (t) => {
          if (destroyed) return;
          const foot = /^Thinking/.test(t) ? chatBrainFoot : /listening|^Listening/.test(t) ? chatEarsFoot : "";
          statusEl.textContent = t + foot;
          // the microphone and camera in front of a line are drawn like the ones on their buttons, not as emoji
          const lead = t.startsWith("🎤") ? "#chat-mic" : t.startsWith("📷") ? "#chat-cam" : "";
          const icon = lead && stageEl.querySelector(`${lead} svg`)?.cloneNode(true);
          if (icon) {
            icon.classList.add("status-ico");
            statusEl.replaceChildren(icon, t.slice(t.indexOf(" ")) + foot);
          }
          statusEl.title = t + foot; // the whole line, when it is too long to fit
          if (/^Thinking/.test(t)) avatarFace?.settle(true); // the next waiting animation follows at once and the reply video takes over from a calm frame
        },
        onPartial: (t) => {
          // what you are saying appears in the message box as you talk; when you stop it goes (the turn is sent) and the
          // line shows up in the conversation above
          const input = stageEl.querySelector("#chat-input");
          if (!input) return;
          if (!t) {
            if (input.dataset.live === "1") {
              input.value = "";
              input.dataset.live = "";
            }
            return;
          }
          if (input.value && input.dataset.live !== "1") return; // never overwrite something typed
          input.value = t;
          input.dataset.live = "1";
          input.scrollLeft = input.scrollWidth; // keep the newest words in view, like typing
        },
        onState: ({ listening, canType }) => {
          const input = stageEl.querySelector("#chat-input");
          const send = stageEl.querySelector("#chat-type button");
          if (input) {
            input.disabled = !canType;
            input.placeholder = canType ? "…or type a message" : "Wait for your turn…";
          }
          if (send) send.disabled = !canType;
          stageEl.querySelector(".chat-meter")?.style.setProperty("outline", listening ? "2px solid #3ddc84" : "none");
        },
        onLevel: (v, thr) => {
          meterBar.style.width = `${Math.min(100, v * 600)}%`;
          meterThr.style.left = `${Math.min(100, thr * 600)}%`;
        },
        onReplyDone: () => avatarFace?.replyOver(),
        onSkip: () => {
          clipGen++;
          avatarFace?.cancelPending();
        },
        onLine: (who, text, replace) => addLine(who, text, replace),
        onSpeak: (text, secs) => addLine("avatar", text, false, secs),
      });
      await chat.start(true, true); // both start on every time
      showDevices();
      statusEl.classList.remove("attention"); // the microphone was allowed
      avatarFace = await avatarFaceReady;
      if (!avatarFace) statusEl.textContent = "No photo-real face for this person yet (showing the still photo); the voice chat still works.";
      await chat.greet();
      chat.touch?.(); // the silence clock starts after the greeting, not while the models were loading
    } catch (e) {
      console.error(e);
      statusEl.classList.remove("attention");
      statusEl.textContent =
        e?.name === "NotAllowedError" || e?.name === "NotFoundError"
          ? "I can't use the microphone — allow it in the browser's address bar, then reload."
          : `Chat problem: ${e.message || e}`;
    }
  }

  // the default microphone and camera, each with an off switch for this chat
  const micBtn = stageEl.querySelector("#chat-mic");
  const camBtn = stageEl.querySelector("#chat-cam");
  // a device that is off (or will not open) shows its icon crossed out and says so
  function show(btn, name, on) {
    btn.classList.toggle("dev-off", !on);
    btn.querySelector(".dev-name").textContent = `${name} ${on ? "On" : "Off"}`;
    btn.title = `Turn the ${name.toLowerCase()} ${on ? "off" : "on"}`;
    btn.disabled = false;
  }
  function showDevices() {
    show(micBtn, "Mic", !micBtn.classList.contains("dev-off"));
    show(camBtn, "Camera", !!chat?.watching());
  }
  const toggle = (btn, kind, open) =>
    btn.addEventListener("click", async () => {
      const on = btn.classList.contains("dev-off");
      btn.disabled = true;
      try {
        await chat?.[open](on);
        if (kind === "mic") btn.classList.toggle("dev-off", !on);
        showDevices();
        if (on && kind === "camera" && !chat?.watching()) statusEl.textContent = "Could not open the camera.";
      } catch (e) {
        statusEl.textContent = `Could not use that device: ${e.message || e}`;
        btn.disabled = false;
      }
    });
  toggle(micBtn, "mic", "openMic");
  toggle(camBtn, "camera", "openCamera");

  // Max Quality: the bigger language model. It is loaded again while the chat stays open, with the microphone off meanwhile.
  // it sits in the bottom line of the window, between the graphics memory and the name, only while this screen is up
  document.getElementById("chat-max")?.remove();
  const maxBtn = document.createElement("button");
  maxBtn.type = "button";
  maxBtn.id = "chat-max";
  maxBtn.className = "btn-ghost hidden";
  maxBtn.innerHTML = `<span class="dev-ico"><svg viewBox="0 0 24 24" width="20" height="20" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M13 2 3 14h7l-1 8 10-12h-7z"/></svg></span><span class="dev-name"></span>`;
  document.getElementById("credit-text")?.before(maxBtn);
  const getMode = (body) =>
    fetch("/api/chat/mode", body && { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) })
      .then((r) => r.json());
  function showMode(m) {
    // the status line names the model that is at work, which the button can change
    if (m.brain) chatBrainFoot = chatBrainFoot.replace(/\([^,)]*/, `(${m.brain}`);
    if (m.ears) chatEarsFoot = ` (${m.ears})`;
    maxBtn.classList.toggle("hidden", !m.available || !m.label); // no number: an older server still running
    maxBtn.classList.toggle("max-on", m.max);
    const getting = m.download?.state === "download";
    maxBtn.querySelector(".dev-name").textContent = getting
      ? `Downloading ${m.download.which === "gemma" ? "Gemma" : "MiniCPM"} ${m.download.pct}%` : `Max - ${m.label}`;
    maxBtn.title = m.max ? "Max Quality is on. Click for the normal model" : "Click for Max Quality, the bigger model (takes up to a minute)";
  }
  const pause = () => new Promise((r) => setTimeout(r, 2000));
  // the download goes on while you chat: the button shows how far it is
  async function followDownload(m) {
    maxBtn.disabled = true;
    while (m.download?.state === "download" && maxBtn.isConnected) {
      await pause();
      m = await getMode();
      showMode(m);
    }
    maxBtn.disabled = false;
    if (m.download?.state === "failed") statusEl.textContent = "The download did not finish. Press the button to try again.";
    return m;
  }

  // a yes or no before anything large is fetched: nothing is chosen for you, and closing it is a no
  function confirmDownload({ model, gb }) {
    const box = document.createElement("dialog");
    box.className = "ask-download";
    box.innerHTML = `<p>This needs another model, <b>${model}</b>, a download of about <b>${gb} GB</b>. It can take a while, and you can keep
      chatting until it is ready.</p><p>Download it?</p>
      <form method="dialog"><button value="no" class="btn-ghost" autofocus>No</button><button value="yes" class="btn-primary">Yes</button></form>`;
    document.body.appendChild(box);
    box.showModal();
    return new Promise((resolve) => box.addEventListener("close", () => { box.remove(); resolve(box.returnValue === "yes"); }));
  }

  // nothing can answer while a model loads: the mic, typing and the mic button are blocked until it is ready
  async function followSwitch(m) {
    const micWasOn = !micBtn.disabled && !micBtn.classList.contains("dev-off");
    const typing = stageEl.querySelector("#chat-type");
    const block = (on) => {
      if (typing) {
        typing.inert = on;
        typing.style.opacity = on ? "0.45" : "";
      }
      micBtn.disabled = on;
    };
    maxBtn.disabled = true;
    try {
      block(true);
      if (micWasOn) await chat?.openMic(false);
      statusEl.textContent = "Switching models. This takes up to a minute…";
      while (!m.ready && maxBtn.isConnected) {
        await pause();
        m = await getMode();
      }
      showMode(m);
      statusEl.textContent = m.max ? "Max Quality is on." : "Back to the normal model.";
    } finally {
      block(false);
      if (micWasOn && maxBtn.isConnected) await chat?.openMic(true);
      maxBtn.disabled = false;
    }
  }

  getMode().then((m) => { showMode(m); if (m.download?.state === "download") return followDownload(m); }).catch(() => {});
  maxBtn.addEventListener("click", async () => {
    maxBtn.disabled = true;
    const max = !maxBtn.classList.contains("max-on");
    try {
      let m = await getMode({ max });
      if (m.ask) {
        if (!(await confirmDownload(m.ask))) return;
        m = await getMode({ max, download: true });
        showMode(m);
        m = await followDownload(m);
        if (m.download?.state === "failed") return;
      }
      showMode(m);
      if (m.max === max) await followSwitch(m);
    } catch (e) {
      statusEl.textContent = `Could not switch: ${e.message || e}`;
    } finally {
      maxBtn.disabled = false;
    }
  });

  stageEl.querySelector("#back-profile")?.addEventListener("click", () => hooks.onBackProfile?.());
  stageEl.querySelector("#chat-type")?.addEventListener("submit", (e) => {
    e.preventDefault();
    const input = stageEl.querySelector("#chat-input");
    const t = input.value.trim();
    if (t && chat && !input.disabled) {
      input.value = "";
      void chat.sendText(t);
    }
  });

  // "Noted: ...": when the AI writes something it learned into its notes (the AI Learned screen), the conversation says so
  const newsTimer = setInterval(async () => {
    if (destroyed || !profile.canonical_name) return;
    try {
      const j = await (await fetch(`/api/learned/news?name=${encodeURIComponent(profile.canonical_name)}`, { cache: "no-store" })).json();
      for (const f of j.facts || []) addLine("note", `Noted: ${f}`);
    } catch {
      /* the server is busy: try again in a moment */
    }
  }, 3000);

  void startChat();

  return () => {
    destroyed = true;
    clearInterval(newsTimer);
    maxBtn.remove();
    document.body.classList.remove("wide-stage");
    audio?.pause();
    chat?.stop();
    avatarFace?.dispose();
  };
}

function escapeHtml(s) {
  const d = document.createElement("div");
  d.textContent = s;
  return d.innerHTML;
}

function escapeAttr(s) {
  return escapeHtml(s).replace(/"/g, "&quot;");
}
