# AI Avatar Studio

**Runs on Windows and Linux** (needs an NVIDIA card). The release download is for Windows; on Linux, run from the source (tried on Ubuntu).

## Easy setup (from the source code)

Download the source (**Code**, then **Download ZIP**) and unzip it. Then:

- **Windows:** double-click `setup.bat`.
- **Linux:** run `sh setup.sh`.

A small window offers **Start app**, **Start web**, **Start app (Max Quality)**, **Start web (Max Quality)**, **Build single program**, **Add shortcuts** and **Install / repair**. It installs what is needed, and asks before installing Python or other tools.

![AI Avatar Studio: it listens, thinks, speaks and animates a face, all on your own PC](https://raw.githubusercontent.com/NeHeGL/AI-Avatar-Studio/main/docs/banner.png)

![The chat screen: the avatar on the left, the conversation on the right](https://raw.githubusercontent.com/NeHeGL/AI-Avatar-Studio/main/docs/screenshot.png)

*The demo person: an AI imitation of Franklin D. Roosevelt.*

**Bring a person back for a conversation: someone you miss, or even yourself.** AI Avatar Studio is not a chat program. It rebuilds one real person: their face from a single photo, their voice from a recording, and who they were from what you can tell it about them. Then you talk with them out loud. Everything runs on your own PC. Nothing is sent to anyone.

I made this because I wanted to bring people back from the dead, even just for a conversation. It could be a parent or grandparent who has passed, or you: sit down and talk to yourself, or to the person you used to be. You tell it about the person, give it their face and their voice, and it tries to be them: it knows their family, their stories, how they talked, and it answers out loud, with their face, in their voice.

## New in this version

### v3.0.0

- **Added:** runs from the source code on Linux (tried on Ubuntu; microphone, camera and app window untested there). There is no Linux download.
- **Fixed:** the Linux install fetches the `libgomp` library that was missing on some systems.
- The Windows build script is now `build_windows.bat` (was `build.bat`).

### v2.1.0

**The biggest update yet: a far bigger brain, and it knows who it is talking to.**

**3x the chat model on 32 GB cards.** Max Quality now runs Google's **Gemma 4 26B**, about three times the size of the model before it.

- **A bigger, sharper partner.** It follows a conversation better, remembers details and has more personality.
- **Much faster to answer.** Replies are written in under a second, 2 to 4 times faster than before.
- **It hears you almost instantly.** NVIDIA's Parakeet turns your speech into text in about a tenth of a second, on the processor (it took 1.5 to 4 seconds).
- **And it uses less graphics memory:** about 27 GB in use, down from about 29.
- **One button.** **Max** at the bottom of the chat screen swaps between Gemma and the smaller model without a restart, and is remembered. It asks before downloading anything you do not have.

**It knows who is in the chair.**

- **Recognises you by face or by voice,** asks "Are you ...?" when unsure, and can say you do not sound like who you claim to be.
- **One memory per person,** shared by every avatar. Your kids get their own.
- **See what it knows about you** on the **AI Learned** screen: edit it, delete it, or forget a person altogether.

**Better conversation.**

- **It keeps your life and its own apart:** your pets and family are yours, not stories it tells as its own.
- **It notices you** more than the room behind you, reads the mood, and holds back the jokes when something hurts.
- **Say "no, I said ..."** to replace a line it misheard.

**Also new**

- **Voices in any language** can be cloned (Whisper writes down the sample).

### Earlier

- One model that hears, sees and replies (MiniCPM-o 4.5), still used on 16 and 24 GB cards and on 32 GB with Max off.
- Speech made 3 to 4 times faster than it plays, replies that start at the first comma, and a face that plays while it renders.
- A smoother face, noise that is ignored, Mic and Camera buttons, and a Franklin D. Roosevelt demo.
- **The voice is Qwen3-TTS:** MiniCPM can speak too, but in our listening these voices sounded far more like the person.

## What it does

- **Learns the person.** A Facts page holds everything you know about them (birthday, family, interests, how their name is pronounced, how they spoke). The avatar uses it in conversation and works out how the person comes across from what you wrote.
- **Keeps learning.** While you talk, the avatar notes lasting things it hears. Things about itself go in that avatar's **AI Learned** list (`facts/learned.txt`), which you can read, fix or delete. What you wrote under Facts always outranks it. Correct or spell out something it got wrong and the note is replaced.
- **Knows who it is talking to.** It can identify you by face (with a webcam) or by voice (after it has heard you a little). Someone it does not know is asked for their name, and if it is unsure it asks "Are you ...?". Every avatar then shares what it has learned about that person. Each person is one file in `data/people/`; delete it, or use **Forget this person** on the AI Learned screen, and they are forgotten. A very short reply says too little to recognise a voice, and similar voices can be mistaken.
- **Sees and hears.** It listens to you (MiniCPM-o itself, or Parakeet with Gemma) and can look through the camera while you talk.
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

Listening, seeing, thinking, speaking and the face video all run on your own PC, with no account and no cloud service. The internet is used to install: Python packages, the models and FFmpeg are downloaded once (and the small face, voice recognition and Whisper files, if they are missing).

- Camera pictures are looked at and not saved. For a person you name, numeric face and voice signatures are kept so it can recognise them again; no voice recordings of your chats are saved.
- Profiles, recordings, notes, face and voice signatures stay in `data/`, which git ignores. Delete a file and it is gone.
- The app opens in your own browser (Edge or Chrome), which has its own settings for what it reports to its maker.

## Hardware

Designed for an NVIDIA card with **32 GB** of graphics memory (developed on an RTX 5090). Cards of 16 and 24 GB run too, with a smaller model (below), but they are tight. Windows 10/11, about **50 GB** of free disk space (70 GB if you keep both chat models on a 32 GB card). Cards under 16 GB are not supported.

The chat model, the voice and the face share the card. The app picks the model to suit yours:

| Graphics card | Normal | Max Quality |
|---|---|---|
| 16 GB | MiniCPM 4-bit | MiniCPM 4-bit |
| 24 GB | MiniCPM 4-bit | MiniCPM 8-bit |
| 32 GB | MiniCPM 8-bit | Gemma 4 26B (4-bit) |

**Normal** is **Start app** or **Start web** in the setup menu, or the exe as it is. **Max Quality** is the **(Max Quality)** buttons, or the exe with `--max`.

What has been tried, all on a 32 GB RTX 5090 (16 and 24 GB by blocking off the rest of the card, not on real cards of those sizes):

- **16 GB, 4-bit:** fits with only about 0.6 GB to spare. Close games, videos and other programs that use the graphics card.
- **24 GB, 4-bit:** normal chat ran well, with about 2 GB to spare and nothing moved into system memory.
- **24 GB, 8-bit (Max Quality):** works, but it is tight: the first replies were slow (10 to 15 s) and some data moved into system RAM.
- **32 GB, Gemma (Max Quality):** about 27 GB in use with the voice and face, and replies written in under a second.

A new install on a 32 GB card downloads Gemma and Parakeet (about 17 GB) instead of MiniCPM (about 19 GB). An install that already has MiniCPM keeps using it until you press **Max** and say yes to the download.

The face model is always loaded in 4-bit. Close other programs that use the graphics card.

## Install and run

You need an NVIDIA driver and an internet connection. Python does not need to be installed. The first install downloads several GB of packages and about 30 to 32 GB of models, once.

### From the release

1. Download the `.zip` from the latest [Release](../../releases) and extract it where you want the app and its downloads to live.
2. Run **AI-Avatar-Studio.exe**. It unpacks the app into an `AI Avatar Studio` folder beside it, sets up Python and the packages, and starts. The models download with progress on the start screen.

It starts in its own window. On a 32 GB card a new install starts on Max (Gemma), and after that it starts the way you left the **Max** button. Add `--max` for Max Quality, `--4bit` for the smallest model, and `--web` for a browser tab. Windows may warn about an unknown publisher, because the program is not signed: choose **More info**, then **Run anyway**.

### From the source code

Download this repository (**Code**, then **Download ZIP**, or `git clone`), then:

1. Double-click **setup.bat** and press **Install / repair**.
2. Press **Start app** (own window) or **Start web** (browser tab). The **(Max Quality)** buttons load the biggest model your card holds.

Closing the app window (or the browser tab) stops everything; **Stop** in the menu does the same. The server runs hidden; its log is `data/_server.log`, and each model's log is in `data/tmp_render/`. **Build single program** makes `dist/AI-Avatar-Studio.exe` (it needs [uv](https://docs.astral.sh/uv/)).

### Linux (from the source code)

Both Windows and Linux build files are included, but only Windows has been tested thoroughly. On Linux (tried on Ubuntu) the microphone, the camera and the app window have not been tested. The release download is for Windows.

You need an NVIDIA driver and [uv](https://docs.astral.sh/uv/). Clone the repository, then:

```bash
sh start.sh          # installs on the first run, then starts; Ctrl+C stops it
sh start.sh --web    # in a browser tab; also --max and --4bit
```

Install `gcc` (Debian/Ubuntu: `sudo apt install gcc`) for a faster face; without a C compiler it runs uncompiled. **build_linux.sh** builds a single-file program in `dist/`.

On Ubuntu, Debian and Mint the Linux scripts install the system packages they need (`sudo` asks for your password).

## How it is built

| Part | What it uses |
|---|---|
| Server and pages | Python, FastAPI, plain HTML/CSS/JavaScript (no framework) |
| Hearing, sight and replies | MiniCPM-o 4.5 |
| Sight and replies, 32 GB Max | Gemma 4 26B (Apache-2.0), run by llama.cpp (MIT) |
| Hearing, 32 GB Max | Parakeet TDT 0.6B |
| Voice | Qwen3-TTS 1.7B voice cloning, run by faster-qwen3-tts |
| Face video | SoulX-FlashHead-Lite, a lip-sync video model |
| Photo checks and face recognition | MediaPipe and OpenCV |

The models' libraries clash, so there are three Python environments:

| Folder | What |
|---|---|
| `app/`, `static/` | The server and the web pages (`ml/.venv`, shared with the face video) |
| `ml/minicpm/` | MiniCPM service, its environment and model |
| `ml/gemma/` | Gemma and Parakeet service (32 GB Max), with their files |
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

Speech to text with Gemma uses [NVIDIA Parakeet TDT 0.6B v2](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v2), in the [ONNX form by istupakov](https://huggingface.co/istupakov/parakeet-tdt-0.6b-v2-onnx), licensed [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

Voice samples are written down by [Whisper small](https://huggingface.co/openai/whisper-small) (OpenAI, Apache-2.0), on the processor, so a voice can be in any language it knows.

Voice recognition uses [WeSpeaker ResNet34-LM](https://huggingface.co/Wespeaker/wespeaker-voxceleb-resnet34-LM) by the WeSpeaker team, trained on VoxCeleb and licensed [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

## About

Built by Jeff Molofee (NeHe). I love AI and I love tech, and I'm looking for work.

## Support

If you find this project useful, you can support my work on [Ko-fi](https://ko-fi.com/nehegl).

[![Support me on Ko-fi](https://ko-fi.com/img/githubbutton_sm.svg)](https://ko-fi.com/nehegl)
