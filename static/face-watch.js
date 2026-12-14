/**
 * Is anyone in front of the webcam talking to the avatar? The microphone cannot tell a person at the screen from a voice in the next room
 * or a television; the camera can: a face turned to the screen whose mouth is moving. The watching runs in the page. With MiniCPM, one still per reply also goes
 * to the model on this PC (see `snapshot`); no picture is stored (a named person's face signature is, see app/people.py).
 */

const MP = "/static/vendor/mediapipe";
const TICK_MS = 66; // about 15 looks a second
const WINDOW_MS = 500; // a mouth is "talking" when how far it is open changed enough within this long
const MOVE_MIN = 0.015; // that change, as a share of the face's height
const KEEP_MS = 90000; // how far back talking is remembered (longer than the longest recording)

const dist = (a, b, w, h) => Math.hypot((a.x - b.x) * w, (a.y - b.y) * h);

/** Keeps a short history per face and the times someone was talking. `add` takes the landmarks of every face in one picture. */
export function createTalkTracker() {
  let faces = []; // {x, y, seen, open: [[time, openness]]}
  let talked = []; // times at which someone facing the screen was talking
  let looks = []; // times of every look
  let count = 0;
  return {
    add(t, landmarks, w = 640, h = 480) {
      count = landmarks.length;
      let talking = false;
      const next = [];
      for (const p of landmarks) {
        const nose = p[1];
        // the same face as before is the one whose nose was nearest
        let face = null;
        let best = 0.12;
        for (const f of faces) {
          const d = Math.hypot(f.x - nose.x, f.y - nose.y);
          if (d < best && !next.includes(f)) [face, best] = [f, d];
        }
        face = face || { open: [] };
        Object.assign(face, { x: nose.x, y: nose.y, seen: t });
        next.push(face);
        const turn = (nose.x - p[234].x) / (p[454].x - p[234].x || 1); // 0.5 = looking straight ahead
        const height = dist(p[10], p[152], w, h) || 1;
        face.open.push([t, dist(p[13], p[14], w, h) / height]);
        while (face.open.length && t - face.open[0][0] > WINDOW_MS) face.open.shift();
        const values = face.open.map((o) => o[1]);
        if (turn > 0.22 && turn < 0.78 && values.length > 2 && Math.max(...values) - Math.min(...values) > MOVE_MIN) talking = true;
      }
      faces = next;
      looks.push(t);
      while (t - looks[0] > KEEP_MS) looks.shift();
      if (talking) talked.push(t);
      while (talked.length && t - talked[0] > KEEP_MS) talked.shift();
      return talking;
    },
    /** Forget who was moving (after a pause in looking). */
    reset() {
      faces = [];
    },
    faces: () => count,
    lastTalkAt: () => (talked.length ? talked[talked.length - 1] : -Infinity),
    /** How long somebody was seen talking since `from` (ms). */
    talkedMs: (from) => talked.filter((t) => t >= from).length * TICK_MS,
    /** The share of the looks between `from` and `to` in which somebody was talking (0..1). */
    talkShare: (from, to) => {
      const within = (t) => t >= from && t <= to;
      return talked.filter(within).length / (looks.filter(within).length || 1);
    },
  };
}

/** Opens the webcam and watches it. Throws when there is no camera or face tracking cannot start. */
export async function createFaceWatch(deviceId) {
  const which = deviceId ? { deviceId: { exact: deviceId } } : { facingMode: "user" };
  const stream = await navigator.mediaDevices.getUserMedia({ video: { ...which, width: { ideal: 640 }, height: { ideal: 480 } }, audio: false });
  try {
    const video = document.createElement("video");
    video.muted = true;
    video.playsInline = true;
    video.srcObject = stream;
    await video.play();
    const { FaceLandmarker, FilesetResolver } = await import(`${MP}/vision_bundle.mjs`);
    const vision = await FilesetResolver.forVisionTasks(`${MP}/wasm`);
    let landmarker = null;
    let lastErr = null;
    for (const delegate of ["CPU", "GPU"]) { // the processor first: the graphics card has the avatar to make
      try {
        landmarker = await FaceLandmarker.createFromOptions(vision, {
          baseOptions: { modelAssetPath: `${MP}/face_landmarker.task`, delegate },
          runningMode: "VIDEO",
          numFaces: 4,
        });
        break;
      } catch (e) {
        lastErr = e;
      }
    }
    if (!landmarker) throw lastErr || new Error("face tracking could not start");
    const tracker = createTalkTracker();
    let active = true;
    let failures = 0;
    const timer = setInterval(() => {
      if (!active || video.readyState < 2) return;
      try {
        const now = performance.now();
        tracker.add(now, landmarker.detectForVideo(video, now).faceLandmarks, video.videoWidth, video.videoHeight);
        failures = 0;
      } catch (e) {
        if (++failures === 30) console.error("face watching stopped working", e);
      }
    }, TICK_MS);
    return {
      ...tracker,
      /** Which physical device this is: its microphone carries the same one. */
      groupId: stream.getVideoTracks()[0]?.getSettings().groupId || "",
      /** False once it can no longer see: the camera was unplugged or tracking keeps failing. */
      working: () => failures < 30 && stream.getVideoTracks()[0]?.readyState === "live",
      /** One still from the camera (a JPEG data URL), for a model that can see; null before the camera delivers pictures. */
      snapshot() {
        if (video.readyState < 2) return null;
        const c = document.createElement("canvas");
        c.width = video.videoWidth;
        c.height = video.videoHeight;
        c.getContext("2d").drawImage(video, 0, 0);
        return c.toDataURL("image/jpeg", 0.8);
      },
      /** Looking is paused while the avatar thinks and talks. */
      setActive(on) {
        if (on && !active) tracker.reset();
        active = on;
      },
      stop() {
        clearInterval(timer);
        stream.getTracks().forEach((t) => t.stop());
        landmarker.close();
      },
    };
  } catch (e) {
    stream.getTracks().forEach((t) => t.stop());
    throw e;
  }
}
