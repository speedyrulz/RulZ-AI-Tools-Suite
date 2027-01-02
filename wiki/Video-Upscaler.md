# RulZ Video Upscaler

A Windows app that makes videos and pictures bigger and sharper on your own NVIDIA card. Open a clip, pick what to do,
press Start, then compare before and after. Your videos, pictures and photos are never uploaded: the work is done on your PC.

**What to expect:** it was tested with real renders, mostly on one clip and one card, an RTX 4060 Ti with 16 GB.

- Scenery and things that move slowly came out a little crisper than with plain enlarging. The gain is modest, and the real
  Full HD version of that clip still looked clearly better.
- Small faces that move fast gained nothing: the model redraws them wrong, so the app keeps your clip there and they are
  only enlarged.
- TaoMate was tried on two close-ups of faces, on an RTX 4060 Ti and an RTX 5070 Ti: hair, eyes and skin came out clearly
  sharper and the people stayed themselves, but some skin marks were made up.
- Real skin was tried on real close-ups of two people.
- HDR, 2K and still pictures were not tried on a card yet.

![A clip with a box around a subject, the choices beside it and the shots below](https://raw.githubusercontent.com/speedyrulz/RulZ-AI-Tools-Suite/main/catalog/rulz-video-upscaler/screenshots/01-upscale.png)

## Recent versions

- **0.6.1**: works with [RulZ Render](RulZ-Render#upscale-a-clip) 0.24.0, which sends its clips here with one click. The new command `release` gives the
  graphics memory back without closing the app (`RulZ-Video-Upscaler-Setup-0.6.1.exe`).
- **0.6.0**: adds a helper: say in words what you want, and a language model you choose sets it up. It can run on your PC or online, asks before a render, and
  each change can be undone. Pictures and file names are never sent (`RulZ-Video-Upscaler-Setup-0.6.0.exe`).
- **0.5.0**: adds a command line, `rulz-upscale`, which renders a whole folder of videos in a row, sets everything up that the window can, and lets an AI
  agent such as Claude Code use the app (`RulZ-Video-Upscaler-Setup-0.5.0.exe`).
- **0.4.0**: a box can follow a face by itself. People and things can be remembered with their words and photo and used again in other videos.
  Projects can be saved as a file and opened again (`RulZ-Video-Upscaler-Setup-0.4.0.exe`).
- **0.3.0**: adds Real skin, which lays the pores and fine skin of real, scanned people on the faces of a video or a picture. It works by
  itself or after a render, with a preview on a face, and does not use the graphics card (`RulZ-Video-Upscaler-Setup-0.3.0.exe`).
- **0.2.0**: adds TaoMate, which redraws a video with real detail from up to 6 photos of the people and things in it. It draws with
  MiniMax H3, has license rules of its own and downloads about 42 GB on its first render (`RulZ-Video-Upscaler-Setup-0.2.0.exe`).
- **0.1.0**: the first version. Upscales a clip or a picture to Full HD or 2K, with boxes for faces and objects, a mode that
  redraws only the boxes, and an experimental HDR mode. It keeps your clip where the model gets it wrong, finds hard cuts, keeps finished parts, compares before and after,
  and sets up its engine itself or uses the WanGP you have (`RulZ-Video-Upscaler-Setup-0.1.0.exe`).

## What you need

| | |
| --- | --- |
| Windows | 10 or 11, 64-bit |
| Graphics card | NVIDIA RTX with driver 580 or newer. Tested on an RTX 4060 Ti with 16 GB, where a Full HD render left more than half of it free |
| Main memory | About 45 GB were in use on the test PC during a render. PCs with 32 GB or less were not tried |
| Free disk space | About 55 GB: about 10 GB for WanGP and its Python, about 43 GB for the models. TaoMate needs about 42 GB more |
| Internet | For the setup only, unless you choose an online server for the helper |

## Install

1. Open the launcher, pick **RulZ Video Upscaler** under **Video** and press **Install**. Updates come the same way.
2. Or download `RulZ-Video-Upscaler-Setup-<version>.exe` from the
   [Releases page](https://github.com/speedyrulz/RulZ-AI-Tools-Suite/releases) (tag `rulz-video-upscaler-v<version>`) and run
   it. You can choose the folder, and it can be removed from Windows Settings.

## First start

1. **Set up the engine.** The rendering is done by [WanGP](https://github.com/deepbeepmeep/Wan2GP), a free program by
   DeepBeepMeep. You read and accept its license, then choose:
   - **The app installs its own** (default): one fixed WanGP version goes into a folder you pick, with a Python of its own.
     Nothing else on your PC is changed.
   - **You use the WanGP you have:** pick its folder. The app installs, updates and changes nothing there, and finds the
     models you have.
2. **Open a video or a picture**, or drop one on the window.
3. **Press Start.** The first time, you read and accept the license of the LTX-2.5 models, and WanGP then downloads them,
   about 43 GB. Later renders start without that. The first HDR render downloads 1.3 GB more.

![The engine page with the graphics card, the engine and the models](https://raw.githubusercontent.com/speedyrulz/RulZ-AI-Tools-Suite/main/catalog/rulz-video-upscaler/screenshots/03-engine.png)

## What it does

- **Upscale:** the whole picture is redrawn with finer detail at Full HD (1920 x 1088) or 2K (2048 x 1152). A clip with
  another shape keeps its shape and gets about the same number of pixels. A file that is bigger than that comes out smaller.
- **Refine objects:** only what is inside your boxes is redrawn. The rest of the picture and its size stay as they are.
- **HDR (experimental):** turns a normal video into HDR10. It always takes the whole video, 17 to 2993 frames, without boxes
  and shots.
- **TaoMate (experimental):** redraws a video with real detail taken from up to 6 photos of the people in it. It draws with
  **MiniMax H3** and has rules of its own, see below.
- **Real skin:** lays the pores and fine skin of real, scanned people on the faces, by itself or after a render. Nothing is drawn by an AI,
  see below.
- **Fast or Full:** Fast starts from your clip and does the last 3 of the model's 8 steps, so it stays closest to what is
  there. Full does all 8 steps, redraws more and takes 2 to 3 times as long. Boxes always get all 8 steps. On the RTX 4060 Ti, 78
  frames from 854 x 480 to Full HD with one box took about 10 minutes with Fast and 20 with Full.
- **Stay true to the clip:** on from the start. The larger shapes, the light and the colours always come from your clip, and
  where the model's picture does not match it, such as a small face that moves fast, your clip is shown there, enlarged. The app says
  how much that was. Switching it off needs no new render: try that when a box is meant to change something, or when your clip
  is strongly compressed, or large but soft.
- **Compare:** before and after with a wipe line or side by side, with zoom and one timeline for both.
- **Pictures** work the same way and come out as a PNG.

![Before and after with the wipe line](https://raw.githubusercontent.com/speedyrulz/RulZ-AI-Tools-Suite/main/catalog/rulz-video-upscaler/screenshots/02-compare.png)

<sub>The screenshots show a small clip drawn for them, and a made-up PC. The sharper side was drawn too: it is not a result of the
model.</sub>

<details>
<summary>TaoMate: real detail from photos, drawn with MiniMax H3</summary>

- **Photos:** add up to 6 sharp ones and say in a few words who or what is on each. A photo can count for every shot or for one.
  Use only photos of people who agreed. It also works without any.
- **How much it redraws:** more gives more new detail, and can change a face more. The light and the colors always come from
  your clip.
- **Who may use it:** the license of MiniMax H3 is written for everywhere but the US, the EU, the UK and South Korea, also for
  what you make with it. In the US you can use it here for personal, non-commercial purposes only. For anything else in these places
  you need [permission from MiniMax](https://platform.minimax.io/h3-license) first. TaoMate's own files are for academic research and
  demonstration only, wherever you are. The app asks which case is yours before the first render.
- Say clearly that your results were made with AI when you show them in public. Forbidden use can be reported on the
  [issues page](https://github.com/speedyrulz/RulZ-AI-Tools-Suite/issues).
- On an RTX 4060 Ti a shot of 2.5 seconds took about 6 minutes, with about 5 GB of the card in use. Small skin marks can be made up, more
  of them without a photo.
- The first render downloads its models, about 42 GB. It works with videos only, and none that are HDR.

</details>

<details>
<summary>Real skin: pores and fine skin from scans of real people</summary>

![The same face before, with Real skin as it starts, and with strong pores](https://raw.githubusercontent.com/speedyrulz/RulZ-AI-Tools-Suite/main/catalog/rulz-video-upscaler/screenshots/04-real-skin.jpg)

<sub>Left: a picture from the open film Tears of Steel ((CC) Blender Foundation, mango.blender.org, CC BY 3.0). Middle: Real skin as it
starts. Right: the skin of another person with the pores at 100%. Skin from HSRD-100 (CC BY 4.0).</sub>

- Each face is followed through its shot, and the skin is laid on it in the light of the picture. The face stays the same person: its
  shape, eyes and lips are not redrawn.
- Choose **Real skin** to change only the faces of a file and keep its size, or switch on **Real skin on faces** with Upscale, Refine
  objects or TaoMate.
- **Look at it on a face** shows the face in the current frame, before and after. Judge the pores while the result plays: what looks right
  in a still picture is often too much.
- Pick one of ten people between 21 and 64, and set pores, their size, crispness, fine lines, freckles and shine.
- It downloads no model and does not use the graphics card, but the engine has to be set up. A close-up at 1920 x 800 took a bit over half a
  second per frame on four processor cores.
- A face needs to be about 90 pixels high in the finished picture and must not be turned fully to the side. Up to 8 faces at a time get it, the largest ones,
  and all the same skin. Dark skin, full beards
  and glasses were hardly tried.
- When you publish the result, name the scans: "Skin from HSRD-100 by Digital Reality Lab, CC BY 4.0".

</details>

<details>
<summary>Boxes: extra care for faces, signs and objects</summary>

A box is cut out of the picture, enlarged, refined on its own and laid back with a soft edge.

- **Name, words and photo:** say in a few words what is in the box, and add a photo of it if you have one. They only touch
  what is inside the box.
- **Size:** keep the box snug around its subject. It always has the shape 16:9.
- **Follow the face:** go to a frame where the face is seen well, put the box on it and press the button. The box goes with the face through the
  whole shot. When the face is out of sight for more than 8 frames, or somebody else comes so close that the two could be mixed up, it stops there and says so: put the
  box on the face again and press it once more. Look through the shot before you start. In test renders small
  faces came out a little clearer with the box and stayed the same people. It added almost nothing to a large face while **Stay true to the clip** was on. With that off, somebody
  behind a fast-moving face came out smeared.
- **Follows it:** for everything else that moves, place the box on a few frames and it glides between them.
- **How closely it keeps to the video:** lower follows your words and photo more, and can also change a face more.
  Switch off **Stay true to the clip** to see such changes.

</details>

<details>
<summary>Remembered people and things: use them again, and remove them</summary>

- **Remembering** (the button "Remember it for other videos") keeps a name, the words and the photo of a person or a thing, so that you can
  choose them again in any video. What you choose is a copy: later changes do not touch your videos.
- The app recognizes nobody. It never compares faces, and it does not know who is in a video: you say so. For a person with a photo
  it asks whether they agreed.
- **Where it is:** only on your PC, in the app's data folder (`%APPDATA%\RulZ Video Upscaler`), not locked with a password. Everyone who uses
  your Windows account can open it there. This list is never sent to a helper, but the name and words you put into a box are.
- **Getting rid of it:** in **Settings**, **Forget** takes one entry away and, if you want, its photo out of all your videos. **Remove
  everything** deletes all entries, all photos the app keeps, what you set up for every video and the talk with the helper. Results, your own
  files and saved project files stay. Finished parts stay too and can show faces: remove them on the Engine page.

</details>

<details>
<summary>Project files: keep a copy of your setup, or pass it on</summary>

- The app keeps what you set up for each video by itself. **Ctrl+S**, or the button beside Undo, saves a copy as a `.rulzupscale` file.
- It holds your boxes with all names, words and photos, the shots and the choices, and the name, size and date of the video, but not the video itself and no folder names.
- Open it like a video, drop it on the window or double-click it. The video has to lie beside it or where it was, or you are asked for it.
- The place, the camera and other notes are taken out of the photos in the file. Share it only with people who may see the photos.
- A file from somebody else never starts a render or a download, and accepts no license for you.

</details>

<details>
<summary>Shots: each one is rendered on its own</summary>

- Hard cuts are found when you open a clip. You can add a cut, take one away, or leave a shot out. A shot you leave out is
  only enlarged.
- All shots are joined again with the original sound, or each one becomes a file of its own.
- A shot has at least 17 frames.
- When a shot is too long for your graphics memory, cut it in two or choose Full HD.

</details>

<details>
<summary>Speed and sound: they stay as they were</summary>

- The result has every frame, the speed and the sound of the original. The app works out the speed from the pictures
  themselves, because DVDs, GIFs and recordings made by a browser often name a wrong one.
- When the frame rate changes along the way, as in phone videos in dim light or recordings of a screen, the result has a
  steady one and everything stays with its sound.
- Interlaced video from tapes, DVDs and camcorders gets whole pictures first.
- Recordings that are made of several parts, as from a TV or a camcorder, are read as one.
- A sound track that cannot be read is left out, and the app says so. The second track of new iPhones (Spatial Audio) is one.
  Sound with very many channels gets fewer, which the app says too.

</details>

<details>
<summary>The helper: say in words what you want</summary>

Press **Helper** above the picture, or Ctrl+K, and write for example "Put a box on every face and let it follow", "Make it 2K, and leave out the last shot" or
"Lay real skin on the faces". A language model you choose sets it up in the app. It is off until you set it up. It was tried with a few small and free
models: very small ones get things wrong, so look at what stands in the talk.

- **You see what it does.** Every change stands in the talk with the app's own sentence, and each one can be undone. Below an answer that changed nothing the app says so.
- **It asks before a render** and before it stops one. A card says what will happen and how much is downloaded, and nothing begins before you press the button.
- **With Ollama:** install it, open the **Command Prompt** and get a model that can use tools, for example with `ollama pull qwen3:8b` (about 5 GB). Set the
  context length in the settings of Ollama to 8192 or more. Then choose **Ollama** in the helper, press **Show its models**, pick it and press **Use this model**.
- **With LM Studio:** download a model that can use tools, load it with a context length of 8192 or more and start the local server. Then choose **LM Studio**
  in the helper and go on in the same way. **RulZ LLM Suite** works too: start the server on its **Developer** page.
- **With an online server,** such as OpenRouter: you read what is sent, agree once for that server and put in your key. It can cost money.
  - **Sent:** the words of the talk, what the app was told to do and its answers, the setup of the open file (size and length, settings, shots, faces as places, boxes
    with their names and words and whether they have a photo, Real skin, the words for TaoMate and how many photos it has), whether the engine and its models are ready, how a render is doing or why it failed, and the date,
    mode, size and length of results.
  - **Never sent,** to any server: pictures, sound and photos, names of files and folders, the list of remembered people and things. A name and words you took from it are part of the box.
- **Cloud models of Ollama** run on the internet, and their names mostly end with "cloud". The app does not use them under **Ollama**. For one of those choose **Another server**
  with `https://ollama.com/v1`, where you see what is sent and agree first. Models that RulZ LLM Suite takes from OpenRouter or from a rented machine are not used under **RulZ LLM Suite** either.
- **Another PC in your network:** choose **Another server** and type its number, such as `http://192.168.1.20:1234/v1`. A name that ends with `.local` does not work there.
- **The graphics card:** a model on your PC and a render take turns. The helper waits while a render runs (not for Real skin by itself), and Ollama is asked to take its model off the card
  before one begins. In other programs unload the model yourself when a render runs out of memory.
- **It cannot** see the picture, open or save files, add photos, agree to a license or change the app's settings. The talk is gone when you close the app.

The [README](https://github.com/speedyrulz/RulZ-AI-Tools-Suite/blob/main/apps/rulz-video-upscaler/README.md#the-helper-say-it-in-words) explains each step.

</details>

<details>
<summary>From the command line: whole folders, scripts and AI agents</summary>

`rulz-upscale.cmd`, in the folder the app was installed to, lets you type what the app should do. It works in the same app, so you see everything in its
window, and it starts the app when it is not running. Do your first render in the window, because the licenses are accepted there. Then open the **Command
Prompt**:

```
cd /d "%LOCALAPPDATA%\Programs\RulZ Video Upscaler"
rulz-upscale render "D:\Clips\*.mp4" --size fullhd
rulz-upscale status
rulz-upscale --help
```

- The first line goes to the app's usual folder. The second renders every video in a folder, one after the other, and waits. Type the third in a
  second Command Prompt, in the same folder, to see how far it is. The last one lists all commands, also those for boxes, faces and shots. With `--json` other programs
  can read the answers.
- It accepts no license for you, downloads models only with `--download`, deletes nothing and uploads nothing.
- **An AI agent** that can run programs on your PC, such as Claude Code, can use it too: tell it to run `rulz-upscale.cmd guide` in that folder and read it
  first. Have it ask you before it starts a render, because that can keep your graphics card busy for a long time. Most agents send what they read, such as file names,
  to the company that runs them.

</details>

<details>
<summary>Keys</summary>

| Key | What it does |
| --- | --- |
| O or Ctrl+O | Open a video, a picture or a saved project |
| Ctrl+Enter | Start |
| Ctrl+S | Save the project as a file |
| Ctrl+K | Open the helper, go into it, or close it |
| Space | Play and pause |
| Left, Right | One frame back or forward, with Shift 10 frames |
| B | Add a box: click on the thing, or press Enter for one in the middle |
| Arrows, with a box chosen | Move the box, with Shift further |
| Delete | Remove the chosen box |
| Esc | Choose no box |
| C | Cut here: the frame you see starts a new shot |
| Ctrl+Z, Ctrl+Y | Undo, redo |

In the comparison:

| Key | What it does |
| --- | --- |
| Space | Play and pause both |
| Left, Right | One frame back or forward, with Shift 10 frames |
| + and - | Zoom in and out |
| 0 | The whole picture |
| Ctrl+Arrows | Move the zoomed picture |
| Esc | The whole picture, then back to the results |

</details>

<details>
<summary>How your files are kept safe</summary>

- The source file is never changed or replaced. Results get a new name, and nothing is overwritten.
- Finished parts are kept. After a stop or a crash, only what is missing or changed is rendered. The app shows how much space
  the parts take and removes them when you ask.
- An update of the app does not touch your settings, the engine or the models. When you remove the app, delete the engine
  folder yourself to get its space back.

</details>

## What it cannot do yet

- Full HD and 2K are the only sizes. There is no 4K.
- It uses one graphics card at a time.
- Small faces that move fast do not get better, they are only enlarged.
- HDR is experimental and for videos only.
- Only faces are followed by themselves. The app does not know who somebody is, so after a cut you choose again.
- TaoMate is experimental and for videos only.
- Real skin gives every face the same skin, and does not find a face that is small or turned fully to the side.
- The helper cannot see the picture, open files or add photos.
- DLSS and Fast HDR were left out. The
  [README](https://github.com/speedyrulz/RulZ-AI-Tools-Suite/blob/main/apps/rulz-video-upscaler/README.md#what-it-cannot-do-yet)
  says why.

## Licenses and credits

- The app is open source under the MIT License. Its engine comes from the Morpho part of
  [crisalida-studio](https://github.com/Arturogpj/crisalida-studio) by Crisálida Pictures (MIT License).
- WanGP is under the [WanGP Community License 2.0](https://github.com/deepbeepmeep/Wan2GP/blob/main/LICENSE.txt). If you sell
  a result itself, name WanGP, for example "Made with WanGP".
- The LTX-2.5 models by Lightricks are under the
  [LTX-2.x Community License](https://github.com/Lightricks/LTX-2/blob/main/LICENSE-2_x): free for people and for companies
  with less than $10 million yearly revenue. Say that your results are made with AI, and make no pictures of real people
  without their consent.
- TaoMate draws with [MiniMax H3](https://huggingface.co/MiniMaxAI/MiniMax-H3) by MiniMax, under the
  [MiniMax H3 Community License](https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/main/LICENSE), and
  [TaoMate-RefVSR](https://huggingface.co/TaoLiveAIGC/TaoMate-RefVSR) by TaoLiveAIGC, for academic research and demonstration only.
- The skins of Real skin are made from
  [HSRD-100: 100 High-Quality 3D Human Scans Dataset](https://huggingface.co/datasets/digitalrealitylab/HSRD-100) by Digital Reality Lab, under
  [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Faces are followed with MediaPipe by Google (Apache License 2.0).
- The language model of the helper is one you choose, with a license of its own. It is not part of the app.
- WanGP and its models are not part of the app. They are downloaded to your PC after you accepted their licenses. Neither
  their makers nor Crisálida Pictures made this app or endorse it.

## Run it from source

With Node.js 22 or newer: `install.bat` once, then `run.bat` (or `run.bat dev` for hot reload). The code is in
[`apps/rulz-video-upscaler`](https://github.com/speedyrulz/RulZ-AI-Tools-Suite/tree/main/apps/rulz-video-upscaler), and its
[design](https://github.com/speedyrulz/RulZ-AI-Tools-Suite/blob/main/apps/rulz-video-upscaler/docs/design.md) is written down
there.
