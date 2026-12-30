# AI Avatar Studio

![AI Avatar Studio: it listens, thinks, speaks and animates a face, all on your own PC](https://raw.githubusercontent.com/NeHeGL/AI-Avatar-Studio/main/docs/banner.png)

![The chat screen: the avatar on the left, the conversation on the right](https://raw.githubusercontent.com/NeHeGL/AI-Avatar-Studio/main/docs/screenshot.png)

*The demo person: an AI imitation of Franklin D. Roosevelt.*

**Bring a person back for a conversation: someone you miss, or even yourself.** AI Avatar Studio is not a chat program. It rebuilds one real person: their face from a single photo, their voice from a recording, and who they were from what you can tell it about them. Then you talk with them out loud. Everything runs on your own PC. Nothing is sent to anyone.

I made this because I wanted to bring people back from the dead, even just for a conversation. It could be a parent or grandparent who has passed, or you: sit down and talk to yourself, or to the person you used to be. You tell it about the person, give it their face and their voice, and it tries to be them: it knows their family, their stories, how they talked, and it answers out loud, with their face, in their voice.

## New in this version

**The engine has been replaced, and it is designed for a 32 GB graphics card. 16 and 24 GB cards use a smaller model automatically.**

- **One model hears, sees and replies.** MiniCPM-o 4.5 takes over from the separate speech-to-text and chat models. It listens to your voice itself and can look at you through the camera while you talk.
- **Much faster speech.** Speech is now made about 3 to 4 times faster than it plays. Before, it took about twice as long to make as to play.
- **Why the voice is still Qwen3-TTS.** MiniCPM can speak too, but in our listening the Qwen3-TTS voices sounded far more like the person. So MiniCPM does the thinking and Qwen3-TTS does the talking.
- **Replies start sooner.** It starts speaking at the first comma, and the face plays while it is still being rendered. On an RTX 5090 the first sound usually comes 2.5 to 5 seconds after your words appear.
- **Smoother face.** Each sentence carries on from where the last one ended, and the head is eased back to rest more slowly when it has moved far.
- **Ignores noise.** Typing, rain and knocks are no longer turned into words.
- **Mic and Camera buttons** on the chat screen (v2.0.6: they and Back no longer overlap when the window is narrow).
- **A demo to try.** Franklin D. Roosevelt, an AI imitation made from public-domain material, is there on a first start.
- **Remembers people.** It can recognise you by your face or your voice, greets people by name, and corrects what it learned when you correct it.
- **More natural talk.** Fewer questions back at you and less repeating itself.
- **Cleaner shutdown.** Closing the window stops everything.
- **Answers a little sooner (v2.0.7).** It now waits about 0.7 to 1.3 seconds of quiet before it takes your words as finished, instead of 1 to 1.6. If you keep talking, it drops its reply and answers everything together.
- **Answers your question first (v2.0.8).** With the camera on, it could ignore what you asked and only comment on the room or your clothes, or even repeat your words back. It now answers first and treats the picture as a short aside; the picture shows you, never the avatar.
- **Steadier starts (v2.0.7).** The face model's one-time compile is saved in the project's data folder, so a clean-up of the Temp folder no longer makes the next start take minutes.

## What it does

- **Learns the person.** A Facts page holds everything you know about them (birthday, family, interests, how their name is pronounced, how they spoke). The avatar uses it in conversation and works out how the person comes across from what you wrote.
- **Keeps learning.** While you talk, the avatar notes lasting things it hears. Things about itself go in that avatar's **AI Learned** list (`facts/learned.txt`), which you can read, fix or delete. What you wrote under Facts always outranks it. Correct or spell out something it got wrong and the note is replaced.
- **Knows who it is talking to.** It can identify you by face (with a webcam) or by voice (after it has heard you a little). Someone it does not know is asked for their name, and if it is unsure it asks "Are you ...?". Every avatar then shares what it has learned about that person. Each person is one file in `data/people/`; delete it, or use **Forget this person** on the AI Learned screen, and they are forgotten. A very short reply says too little to recognise a voice, and similar voices can be mistaken.
- **Sees and hears.** MiniCPM-o listens to your recording itself, and can look through the camera while you talk.
- **Vision.** With a webcam it sees you and the room: it can answer *what am I holding?*, remark on something it notices, and tell who it is talking to. The camera is optional. It uses your default camera and microphone; buttons on the chat screen turn either one off.
- **Faces.** Add a photo with your webcam or by upload. The program finds the face, levels, centres and crops it for the video engine, and tells you plainly if the photo is blurry, too dark, turned away or has closed eyes. Keep up to **5 photos** per person and swap between them with one click.
- **Voices.** Read a short passage aloud or upload a clip (up to **5 recordings** per person). Click a recording to build the voice from that one alone; its play button just plays it. How close the voice gets depends on the recording.
- **Talks back.** You speak (or type), it listens, thinks, and answers with synthesized speech and a lip-synced video of the face.
- **Private.** Nothing you say, show or type leaves your machine. See [Privacy](#privacy).

## Your first avatar

On a first start there is one demo person, **Franklin D. Roosevelt**: an AI imitation made from a public-domain portrait and a piece of his first Fireside Chat ([details](demo/README.md)). Nothing it says is his. Delete it whenever you like. To add your own:

1. Start the app and enter a name.
2. Add a photo (webcam or upload): a clear, front-facing photo with open eyes works best.
3. Add a voice: read the passage aloud, or upload a clean recording of about 30 seconds.
4. Write what you know about the person on the Facts page, then start talking.

Only use the face and voice of people you have the right to use. What you add stays in `data/` on your PC and is left out of git.

## Keeping it interactive

A conversation feels dead if every reply has a pause in front of it, so a lot of the work here is hiding or removing delays:

- Every model is loaded at start-up (with a progress screen), so the first reply is not slow.
- Replies are spoken and animated in parts while the model is still writing: the first part ends at a comma, so it starts sooner.
- The face video is played while it is still being rendered. Set `AVATAR_STREAM_VIDEO=off` to make each clip whole first.
- Qwen3-TTS runs through [faster-qwen3-tts](https://github.com/andimarafioti/faster-qwen3-tts), which makes speech faster than it plays.
- Each sentence's video carries on from the last frames of the one before; only the last returns to the resting face.
- While it waits or thinks, the face keeps moving: a set of calm idle animations plays, each starting and ending on the same resting face.
- The status line always says what is happening: **Thinking**, **Speaking** or **Listening**. The microphone is ignored while it speaks, so it never hears itself. Sound with no human voice in it is dropped before the model hears it (whispering is dropped too). With a webcam it only takes in speech while someone facing the screen is moving their mouth.

## Privacy

Listening, seeing, thinking, speaking and the face video all run on your own PC, with no account and no cloud service. The internet is used to install: Python packages, the models and FFmpeg are downloaded once (and the small face and voice recognition files, if they are missing).

- Camera pictures are looked at and not saved. For a person you name, numeric face and voice signatures are kept so it can recognise them again; no voice recordings of your chats are saved.
- Profiles, recordings, notes, face and voice signatures stay in `data/`, which git ignores. Delete a file and it is gone.
- The app opens in your own browser (Edge or Chrome), which has its own settings for what it reports to its maker.

## Hardware

Designed for an NVIDIA card with **32 GB** of graphics memory (developed on an RTX 5090). Cards of 16 and 24 GB run too, with a smaller model (below), but they are tight. Windows 10/11, about **50 GB** of free disk space. Cards under 16 GB are not supported.

MiniCPM, the voice and the face share the card. The app picks how MiniCPM is loaded to suit yours:

| Graphics card | Normal | Max Quality |
|---|---|---|
| 16 GB | 4-bit | 4-bit |
| 24 GB | 4-bit | 8-bit |
| 32 GB | 8-bit | 16-bit |

**Normal** is **AI Avatar Studio App.bat** or **Web.bat**, or the exe as it is. **Max Quality** is the **(Max Quality)** .bat files, or the exe with `--max`.

What has been tried, all on a 32 GB RTX 5090 (16 and 24 GB by blocking off the rest of the card, not on real cards of those sizes):

- **16 GB, 4-bit:** fits with only about 0.6 GB to spare. Close games, videos and other programs that use the graphics card.
- **24 GB, 4-bit:** normal chat ran well, with about 2 GB to spare and nothing moved into system memory.
- **24 GB, 8-bit (Max Quality):** works, but it is tight: the first replies were slow (10 to 15 s) and some data moved into system RAM.
- **32 GB, 8-bit:** answered about as well as 16-bit in our tests.
- **32 GB, 16-bit (Max Quality):** works with other programs closed, with about 0.6 GB to spare. With them open it can slow badly.

The face model is always loaded in 4-bit. Close other programs that use the graphics card.

## Install and run

You need an NVIDIA driver and an internet connection. Python does not need to be installed. The first install downloads several GB of packages and about 32 GB of models, once.

### From the release

1. Download the `.zip` from the latest [Release](../../releases) and extract it where you want the app and its downloads to live.
2. Run **AI-Avatar-Studio.exe**. It unpacks the app into an `AI Avatar Studio` folder beside it, sets up Python and the packages, and starts. The models download with progress on the start screen.

It starts in its own window with the normal model for your card. Add `--max` for Max Quality, `--4bit` for the smallest model, and `--web` for a browser tab. Windows may warn about an unknown publisher, because the program is not signed: choose **More info**, then **Run anyway**.

### From the source code

Download this repository (**Code**, then **Download ZIP**, or `git clone`), then:

1. Double-click **install.bat**.
2. Start it with **AI Avatar Studio App.bat** (own window) or **AI Avatar Studio Web.bat** (browser tab). The **(Max Quality)** version of each loads the biggest model your card holds.

Closing the app window (or the browser tab) stops everything; **Stop AI Avatar Studio.bat** does the same, and the window closes with it. The server runs hidden; its log is `data/_server.log`, and each model's log is in `data/tmp_render/`. **build.bat** builds `dist/AI-Avatar-Studio.exe` (it needs [uv](https://docs.astral.sh/uv/)).

## How it is built

| Part | What it uses |
|---|---|
| Server and pages | Python, FastAPI, plain HTML/CSS/JavaScript (no framework) |
| Hearing, sight and replies | MiniCPM-o 4.5 |
| Voice | Qwen3-TTS 1.7B voice cloning, run by faster-qwen3-tts |
| Face video | SoulX-FlashHead-Lite, a lip-sync video model |
| Photo checks and face recognition | MediaPipe and OpenCV |

The models' libraries clash, so there are three Python environments:

| Folder | What |
|---|---|
| `app/`, `static/` | The server and the web pages (`ml/.venv`, shared with the face video) |
| `ml/minicpm/` | MiniCPM service, its environment and model |
| `ml/voice/` | Voice service and its environment |
| `ml/realtime/` | Face video service, FFmpeg |
| `tools/start.bat` | What the four launchers run |
| `data/profiles/<name>/` | One folder per avatar: `photo/`, `voice/`, `facts/`, and `cache/` (made by the app, safe to delete) |
| `data/people/` | Who the camera knows |

## Limits

- The video model redraws the face for every frame, so it works best on real photos and badly on cartoons.
- Voice cloning from a short, noisy recording will not sound like the person. More clean speech helps a lot.
- It is a likeness built from what you give it, not the person. Use it with respect, and only with the voice and face of people you have the right to use.

## License

Licensed under the **GNU General Public License v3.0** (GPL-3.0). Free to use and change; if you share a modified version, you must share its source under the same license. See [LICENSE](LICENSE).

© 2026 Jeff Molofee

The MediaPipe files in `static/vendor/mediapipe` are Google's (Apache-2.0) and keep their own license. The models this program downloads have their own licenses, which apply to them.

Voice recognition uses [WeSpeaker ResNet34-LM](https://huggingface.co/Wespeaker/wespeaker-voxceleb-resnet34-LM) by the WeSpeaker team, trained on VoxCeleb and licensed [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

## About

Built by Jeff Molofee (NeHe). I love AI and I love tech, and I'm looking for work.

## Support

If you find this project useful, you can support my work on [Ko-fi](https://ko-fi.com/nehegl).

[![Support me on Ko-fi](https://ko-fi.com/img/githubbutton_sm.svg)](https://ko-fi.com/nehegl)
