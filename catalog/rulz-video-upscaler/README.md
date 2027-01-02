# RulZ Video Upscaler

A Windows app that makes videos and pictures bigger and sharper on your own NVIDIA card. Open a clip, pick what to do,
press Start, then compare before and after. Your videos, pictures and photos are never uploaded: the work is done on your PC. If you
like, say in plain words what you want, and a [helper](#the-helper-say-it-in-words) sets it up. Part of the RulZ AI Tools family.

**What to expect:** it was tested with real renders, mostly on one clip and one card, an RTX 4060 Ti with 16 GB.

- Scenery and things that move slowly came out a little crisper than with plain enlarging. The gain is modest, and the real
  Full HD version of that clip still looked clearly better.
- Small faces that move fast gained nothing: the model redraws them wrong, so the app keeps your clip there and they are
  only enlarged.
- TaoMate was tried on two close-ups of faces, on an RTX 4060 Ti and an RTX 5070 Ti: hair, eyes and skin came out clearly
  sharper and the people stayed themselves, but some skin marks were made up.
- Real skin was tried on real close-ups of two people.
- HDR, 2K and still pictures were not tried on a card yet.

**[Download](https://github.com/speedyrulz/RulZ-AI-Tools-Suite/releases)** (or install it from the [RulZ AI Tools Suite](https://github.com/speedyrulz/RulZ-AI-Tools-Suite) launcher, under **Video**) · **[Wiki](https://github.com/speedyrulz/RulZ-AI-Tools-Suite/wiki/Video-Upscaler)**

| Set up a clip | Compare the result |
| --- | --- |
| ![A clip with a box around a subject, the choices beside it and the shots below](docs/screenshots/01-upscale.png) | ![Before and after with the wipe line](docs/screenshots/02-compare.png) |

<sub>The screenshots show a small clip drawn for them, and a made-up PC. The sharper side was drawn too: it is not a result of the
model.</sub>

## What you need

- **Windows 10 or 11** (64-bit).
- **An NVIDIA RTX card with driver 580 or newer.** It was tested on an RTX 4060 Ti with 16 GB, where a Full HD
  render left more than half of the graphics memory free. Cards with less were not tried. When a shot does not fit, choose Full
  HD or cut the shot in two.
- **Plenty of main memory.** About 45 GB were in use on the test PC during a render. PCs with 32 GB or less were not tried: expect
  them to be slow at best.
- **About 55 GB of free disk space:** about 10 GB for WanGP, the program that does the rendering, and its Python, and about
  43 GB for the models. TaoMate needs about 42 GB more for its own. Finished parts and results come on top.
- **Microsoft's Visual C++ runtime.** Most PCs have it. The app checks for it and has a link to it.
- **An internet connection for the setup.** After that the app works without one, unless you choose an online server for the
  [helper](#the-helper-say-it-in-words).

## Install

- **From the launcher:** open RulZ AI Tools Suite, pick **RulZ Video Upscaler** under **Video** and press **Install**.
  Updates come the same way.
- **From the setup file:** download `RulZ-Video-Upscaler-Setup-<version>.exe` from the
  [releases page](https://github.com/speedyrulz/RulZ-AI-Tools-Suite/releases) (look for the tag
  `rulz-video-upscaler-v<version>`) and run it. You can choose the folder. It can be removed from Windows Settings.

The setup program holds only the app. The engine and the models are set up from inside it, and each needs your yes first.

## First start

1. Set up the engine in one of the two ways below. You read and accept WanGP's license first.
2. Open a video or a picture, or drop one on the window.
3. Press Start. The first time, you read and accept the license of the models, and WanGP then downloads them, about 43 GB.
   Later renders start without that. The first HDR render downloads 1.3 GB more.

![The engine page with the graphics card, the engine and the models](docs/screenshots/03-engine.png)

### Two ways to get WanGP

The app has no AI model of its own. It hands the work to [WanGP](https://github.com/deepbeepmeep/Wan2GP), a free program by
DeepBeepMeep.

| | The app installs its own (default) | You use the WanGP you have |
| --- | --- | --- |
| What happens | The app downloads one fixed WanGP version into a folder you pick, with a Python of its own | You pick your WanGP folder, and the app uses its Python environment as it is |
| Your PC | Nothing outside that folder is changed | Nothing in your WanGP is installed, updated or set differently. The app keeps settings of its own |
| Models | Downloaded into the app's folder | Models you already have are found and used, so nothing is downloaded twice |
| Version | The one the engine was written for: 24.11 | Other versions work only while the parts of WanGP that the engine changes are still the same. The app checks that and tells you |

You can also name one more folder with models. The app only reads it.

## What it does

### Five things to choose from

- **Upscale:** the whole picture is redrawn with finer detail, and boxes get extra care.
- **Refine objects:** only what is inside your boxes is redrawn. The rest of the picture and its size stay as they are.
- **HDR (experimental):** turns a normal video into HDR10. It always takes the whole video, 17 to 2993 frames, and makes one
  file of it: boxes, shots and the choice between Fast and Full do not count here.
- **TaoMate (experimental):** redraws a video with real detail taken from photos of the people in it. It draws with **MiniMax H3**
  and has [rules of its own](#taomate).
- **Real skin:** lays the pores and fine skin of real, scanned people on the faces of a video or a picture. Nothing else changes, and
  nothing is drawn by an AI. See [Real skin](#real-skin).

### Size and speed

| Size | A 16:9 clip becomes | Other shapes |
| --- | --- | --- |
| **Full HD** | 1920 x 1088 | The clip keeps its shape and gets about the same number of pixels |
| **2K** | 2048 x 1152 | The same |

A file that is bigger than that comes out smaller, and the app says so before you start. Refine objects keeps the size it has.

- **Fast** starts from your clip and does the last 3 of the model's 8 steps, so it stays closest to what is there.
- **Full** does all 8 steps and redraws more. It takes 2 to 3 times as long. Boxes always get all 8 steps, so with several
  boxes Fast saves less.

On the RTX 4060 Ti, 78 frames from 854 x 480 to Full HD with one box took about 10 minutes with Fast and 20 with Full.

### Stay true to the clip

The model redraws the picture, and where little is to be seen it can draw something else: a small face that moves fast becomes
another face. This switch is on from the start and takes care of that:

- The larger shapes, the light and the colours always come from your clip. The model only adds fine detail.
- Where its picture does not match your clip, your clip is shown, enlarged. The change is soft, so there is no border to see.
- After the render the app says how much of the image was kept this way, and which boxes that touched.

You can switch it and press Start again: that needs no new render, only a fraction of a second per frame, more for 4K files. Try
it switched off in these cases:

- **A box is meant to change something**, for example with your words or a photo.
- **Your clip is strongly compressed.** Its blocks can come back with it. Film grain does not.
- **Your clip is large but soft**, such as an old tape saved as 1080p. More of the model's detail stays then.

It is on again for the next clip, and it does not count for HDR.

### TaoMate

TaoMate-RefVSR by TaoLiveAIGC runs on **MiniMax H3**, a video model by MiniMax. You give it up to 6 sharp photos of the people and
things in the video, and it copies their real detail: skin, hair, fabric, lettering.

- **Photos:** say in a few words who or what is on each one, such as "the woman in the red coat". A photo can count for every shot
  or for one. Use only photos of people who agreed. It also works without any.
- **What happens in the video:** one sentence of your own helps, but is not needed.
- **How much it redraws:** more gives more new detail, and can change a face more.
- The light and the colors always come from your clip, and a dark clip is brightened for the model and darkened again after it.
- A 16:9 clip becomes 1920 x 1080 or 2048 x 1152. Boxes, Fast and Full and "Stay true to the clip" do not count here.
- A shot of up to 362 frames is drawn in one piece, a longer one in pieces that go on from each other. When it does not fit on the
  card, the app tries once more in smaller parts of the picture.
- Videos only, and none that are HDR.

**Who may use it:** the license of MiniMax H3 is written for everywhere but the US, the EU, the UK and South Korea, also for what you
make with it.

- In the US you can use it here for personal, non-commercial purposes only.
- For anything commercial there, and for any use in the EU, the UK and South Korea, you need
  [permission from MiniMax](https://platform.minimax.io/h3-license) first.
- TaoMate's own files are for academic research and demonstration only, not for commercial use, wherever you are.
- The app asks which case is yours before the first render.
- Say clearly that your results were made with AI when you show them in public, and do not use them to improve other AI models.
- Forbidden use can be reported on the [issues page](https://github.com/speedyrulz/RulZ-AI-Tools-Suite/issues).

The first TaoMate render downloads its models, about 42 GB. It needs none of the LTX models.

**What a real render showed** (one clip, two close-ups of 2.5 seconds, 640 pixels wide, made four times bigger on two cards with 16 GB):

- Each shot took about 6 minutes on an RTX 4060 Ti and 3 on an RTX 5070 Ti.
- About 5 GB of the card and 32 to 47 GB of main memory were in use.
- Hair, eyes and skin were clearly sharper than with plain enlarging, and both people were easy to recognize.
- The skin is not exactly the real one: small marks are made up, and more of them without a photo.

### Real skin

Faces in AI videos and enlarged clips are often as smooth as wax. Real skin follows each face through its shot and lays the scanned skin
of a real person on it, in the light of the picture. The face stays the same person: its shape, eyes and lips are not redrawn.

![The same face before, with Real skin as it starts, and with strong pores](docs/screenshots/04-real-skin.jpg)

<sub>Left: a picture from the open film Tears of Steel ((CC) Blender Foundation, mango.blender.org, CC BY 3.0). Middle: Real skin as it
starts. Right: the skin of another person with the pores at 100%. Skin from HSRD-100 (CC BY 4.0).</sub>

- **Two ways to use it:** choose **Real skin** to change only the faces of a file and keep its size, also of a finished result opened as a
  source. Or switch on **Real skin on faces** with Upscale, Refine objects or TaoMate, and it is laid on after the render.
- **Look at it on a face** shows the face in the current frame, before and after with a line between. With several faces you can go from one
  to the next. With Upscale it shows your clip enlarged, because the render comes first.
- **Whose skin:** ten people between 21 and 64. Then set the pores and their size, how crisp the clip's own skin gets, fine lines, freckles
  and shine. **Another pattern** lays pores and freckles in other places.
- It does not use the graphics card and downloads no model, but the engine has to be set up. On four processor cores it took a bit over
  half a second per frame for a close-up at 1920 x 800, most of it for faces that fill the picture.
- A shot is followed once. Another skin or another slider starts from there and is quicker.
- **Limits:** a face needs to be about 90 pixels high in the finished picture and must not be turned fully to the side. Up to 8 faces at a time get it, the largest ones,
  and all the same skin. Dark skin,
  full beards and glasses were hardly tried. HDR videos can only get it together with Upscale or Refine objects, and the
  result has normal colors.
- When you publish the result, name the scans: "Skin from HSRD-100 by Digital Reality Lab, CC BY 4.0". The app writes this into the file's
  comment too. The people who were scanned agreed to it, and their data must not be used to identify anyone.

### Boxes

Draw a box around a face, a sign or an object. Its part of the picture is cut out, enlarged, refined on its own and laid back
with a soft edge.

- **Name, words and photo:** say in a few words what is in the box, and add a photo of it if you have one. They only touch
  what is inside the box.
- **Size:** from 5% of the picture's width to all of it. A box always has the shape 16:9. Keep it snug around the subject.
- **Follow the face:** the box goes with the face in it through the whole shot, by itself. See
  [A box that follows a face](#a-box-that-follows-a-face).
- **Follows it:** for everything else that moves, place the box on a few frames and it glides between them.
- **Use a remembered one:** name, words and photo of somebody you [remembered](#remembered-people-and-things).
- **How closely it keeps to the video:** lower follows your words and photo more, and can also change a face more. To see
  such changes, switch off [Stay true to the clip](#stay-true-to-the-clip).

### A box that follows a face

Go to a frame where the face is seen well, put the box on it and press **Follow the face**. The app finds the face and moves the box with
it, forwards and backwards to the ends of the shot. You can drag the box where it is off, and Undo takes the whole thing back.

- **It ends rather than guesses.** When the face is out of sight for more than 8 frames, or somebody else comes so close that the two could be
  mixed up, it stops there and says so. Put the box on the face again where it is clear, and press the button once more: that fills in the rest.
- The box gets larger when the face would not fit, as far as it can. Small faces work too: in the tests down to 28 pixels high in a 720p video.
- Only for faces. Signs and objects have to be placed by hand.
- It works on the processor, next to a render too. On four processor cores it took about 20 to 70 thousandths of a second per frame.
- It was tried with films put together from two real faces and with one shot of a real film with three people. Faces turned fully away were not
  tried. Look through the shot before you start.

**What real renders showed** (three shots of 3 seconds, 854 pixels wide, to 2240 x 960 on an RTX 4070 Ti SUPER):

- **Small faces gained from it.** Three faces, about 40 pixels high in the clip, came out a little clearer around the eyes, the mouth and the skin
  than without a box, and stayed the same people. The gain is modest: the real Full HD film still looked better.
- The rest is about a large face that moves fast:
  - The box stayed on the face, and its edge could not be seen.
  - With [Stay true to the clip](#stay-true-to-the-clip) on, the face stayed as steady as in the clip, but the box added almost
    nothing to a face this large.
  - With it off, the face came out clearer than without a box where it moved fastest, but over the whole shot no closer to the real one. In those
    fast frames the person behind came out smeared. Leave it on when the face moves fast and others are close.

### Remembered people and things

- **Remembering** (the button "Remember it for other videos") keeps a name, the words and the photo of a person or a thing, so that you can
  choose them again in any video. What you choose is a copy: later changes do not touch your videos.
- The app recognizes nobody. It never compares faces, and it does not know who is in a video: you say so. For a person with a photo
  it asks whether they agreed.
- **Where it is:** only on your PC, in the app's data folder (`%APPDATA%\RulZ Video Upscaler`), not locked with a password. Everyone who uses
  your Windows account can open it there. This list is never sent to a [helper](#the-helper-say-it-in-words), but the name and words you put into a
  box are.
- **Getting rid of it:** in **Settings**, **Forget** takes one entry away and, if you want, its photo out of all your videos. **Remove
  everything** deletes all entries, all photos the app keeps, what you set up for every video and the talk with the helper. Results, your own
  files and saved project files stay. Finished parts stay too and can show faces: remove them on the Engine page.

### Saving a project as a file

The app keeps what you set up for each video by itself. To pass it on, or to keep a copy, press **Ctrl+S** or the button beside Undo.

- The file ends in `.rulzupscale` and holds your boxes with all names, words and photos, the shots and the choices. It does not hold the video,
  only its name, size and date, and no folder names.
- Open it like a video, drop it on the window or double-click it. The video has to lie beside it or where it was, or you are asked for it. A
  copy of the video in another size works too.
- **Photos are inside the file,** up to 60 MB together. The place, the camera and other notes are taken out of them first, and the app says when that did not work. Share the file
  only with people who may see them.
- When your video has a setup already, the app asks before it replaces it.
- A file from somebody else never starts a render or a download, and accepts no license for you.

### Shots

- Hard cuts are found when you open a clip. Each shot is rendered on its own, and all of them are joined again with the
  original sound.
- You can add a cut, take one away, or leave a shot out. A shot you leave out is only enlarged, so it looks softer.
- You get one file, or every shot as a file of its own.
- A shot has at least 17 frames.

### Pictures

A still picture works the same way and comes out as a PNG.

### Compare

Before and after with a wipe line or side by side, with zoom and one timeline for both. The results stay in a list, with
buttons to play a file, show it in its folder or open it as a new source.

### Speed and sound

- The result has every frame, the speed and the sound of the original. The app works out the speed from the pictures
  themselves, because DVDs, GIFs and recordings made by a browser often name a wrong one.
- When the frame rate changes along the way, as in phone videos in dim light or recordings of a screen, the result has a
  steady one and everything stays with its sound.
- Interlaced video from tapes, DVDs and camcorders gets whole pictures first.
- Recordings that are made of several parts, as from a TV or a camcorder, are read as one.
- A sound track that cannot be read is left out, and the app says so. The second track of new iPhones (Spatial Audio) is one.
  Sound with very many channels gets fewer, which the app says too.

## The helper: say it in words

Press **Helper** above the picture, or Ctrl+K, and write what you want, in your own language. A language model (an AI that reads and writes text) then sets it
up in the app for you. It is off until you set it up, and everything it does can be done by hand too.

Open a video or a picture first, then write for example:

- "Put a box on every face and let it follow"
- "Make it 2K, and leave out the last shot"
- "Lay real skin on the faces, with fewer freckles. Then start."

**You see what it does.** Every change stands in the talk with the app's own sentence, whatever the model says about it. Each one is a step of Undo: press
**Undo** beside the newest change, or Ctrl+Z. While there are words of yours in the field, Ctrl+Z is for them. When an answer changed nothing, the app says so below it.

**It asks before a render.** Nothing is rendered or downloaded before you press the button on a card that says what will happen: the file, the size of the
result and how much is downloaded. It also asks before it stops a render. Your yes counts once.

The app brings no language model and picks none. You choose one of these:

| | Where your words go | What it takes |
| --- | --- | --- |
| **Ollama**, **LM Studio** or **RulZ LLM Suite** | They stay on your PC | Room for a model, often 5 GB or more, and a graphics card with room for it |
| **OpenRouter** or another online server | To that server | An account and a key. It can cost money |
| **Another server** in your own network | To that PC | A program there that speaks like OpenAI's chat (most do) |

How well the helper understands you depends on the model. It was tried with a few free models on OpenRouter and a small one in Ollama. Changing settings,
leaving out a shot and putting boxes on faces mostly worked. Very small models add things nobody asked for, forget half of a wish, or take back only one change of several. So
look at what stands in the talk.

### With Ollama, step by step

1. Download Ollama from [ollama.com](https://ollama.com), install it and start it. It is a free program.
2. Get a model that can use tools, which means that it can work other programs. Open the **Command Prompt** from the Start menu, type this and press Enter. `qwen3:8b`
   is an example of about 5 GB:

   ```
   ollama pull qwen3:8b
   ```

3. Set the **context length** in the settings of Ollama to 8192 or more. This is how much text the model can keep in mind. With less it can forget what it
   is supposed to do, and the app tells you so.
4. In the Video Upscaler press **Helper** and choose **Ollama**. Leave the address as it is.
5. Press **Show its models**, pick the one you got, then press **Use this model**.

Ollama also offers models that run on its own servers on the internet. Their names mostly end with "cloud". The app asks Ollama about it and does not use them under **Ollama**, because your words would
leave your PC. If you want one, choose **Another server** with the address `https://ollama.com/v1` and a key from Ollama. Then you see what is sent and agree first.

### With LM Studio, step by step

1. Download LM Studio from [lmstudio.ai](https://lmstudio.ai), install it and start it.
2. Search in it for a model that can use tools, such as Qwen3 8B, and download it.
3. Load the model with a context length of 8192 or more.
4. Start its local server. You find it in the part of LM Studio for developers.
5. In the Video Upscaler press **Helper** and choose **LM Studio**. Leave the address as it is, unless LM Studio shows another one.
6. Press **Show its models**, pick yours, then press **Use this model**.

**RulZ LLM Suite** works the same way: start the server on its **Developer** page, then choose **RulZ LLM Suite** in the helper.
Its models from OpenRouter and those on rented machines are not used there, because your words would leave your PC. For OpenRouter choose **OpenRouter** in the helper.

For a program on **another PC in your own network** choose **Another server** and type the number of that PC, for example `http://192.168.1.20:1234/v1`. Names that end
with `.local` do not work with `http://`: in another network such a name can lead to somebody else.

### With an online server

1. Press **Helper** and choose **OpenRouter**, or **Another server** and type its address. It has to start with `https://`.
2. Read what is sent, then press **Agree and use it**. This counts for that one server. Another one asks again.
3. Put in your key from the website of the server and press **Save the key**. Windows encrypts it for your account, the app sends it to that server only, and it
   is never shown again.
4. Press **Show its models**, pick one that can use tools, then press **Use this model**.

**This is sent** to the server you chose, each time you write something:

- The words of the talk, also names that you type yourself.
- What the app was told to do, and what it answered.
- The setup of the open file: its size and length, the settings, the shots, the places of boxes and faces, the boxes with their names and words, Real skin and
  the words for TaoMate. What you took from a [remembered](#remembered-people-and-things) person is part of the box then.
- When the model asks for it: whether the engine and its models are ready, how a render is doing or why it failed, and the date, mode, size and length of your results.

**This is never sent,** to any server:

- Pictures, sound and photos. The model is told only whether a box has a photo and how many TaoMate has.
- Names of files, folders and paths.
- The list of remembered people and things, lines of the log, and keys of other servers.

What an online server does with your words is up to its rules. Read them before you write something private. To change the server or forget the key, press the button
**Settings of the helper** at the top of the talk. The app keeps the address, the model and the key of each server you used, so you can go back to one.

### When it shares your graphics card

A language model on your PC and a render both want the memory of the graphics card. So they take turns:

- Before a question, WanGP gives its memory back. The next render needs a little longer to begin then.
- While a render runs, the helper waits and says so. You can stop the render in the window as always. **Real skin** by itself does not use the graphics card, so you can
  go on talking while it is made.
- Before a render, also one you start yourself, the app asks Ollama to take its model off the card. Other programs have no common way for that: when a render runs out of memory, unload the model
  in LM Studio or RulZ LLM Suite yourself and start again.

When the model runs on the processor or on another card, switch off **It uses the graphics card that renders** in the settings of the helper. Then you can talk while a
render runs.

### What the helper cannot do

- **See the picture.** It gets numbers and words only. It can ask the app where faces are, but not who they are or what else is in the picture. For a sign or a
  car, tell it the place or draw the box yourself.
- **Open, close, save or delete files,** or add photos.
- **Agree to a license.** You do that in the window.
- **Change the settings** of the app or the engine.
- **Remember the talk.** It is gone when you press **New talk** or close the app. Your setup stays.
- **Go on for ever.** After 12 rounds of thinking or 40 commands for one message it waits for you. **Stop** ends it at once, and what it changed until then stays.

## Your files are safe

- **The source file is never changed or replaced.** Results go to the output folder under a new name, and nothing there is
  overwritten.
- **Finished parts are kept.** When you start again, also after a stop or a crash, only what changed is rendered. The app
  shows how much space these parts take and removes them when you ask.
- **Removing a result** takes it off the list. Its files go to the Recycle Bin only when you say so.
- **Stop** asks WanGP to stop first. If it does not answer, you can end the engine at once. The parts that were finished stay.
- **Your settings, the engine and the models are not in the app's own folder**, so an update does not touch them. When you
  remove the app, delete the engine folder yourself to get its space back.

## What you can set

In the **Settings** window:

- The dark or the light theme, or the one Windows uses.
- The folder for results, and one more folder with models.
- The people and things you remembered, to forget one or remove everything.

On the **Engine** page:

- Where WanGP comes from, and the folder for the engine, the models and the kept parts.
- The graphics card to use. Without a choice it is the one with the most memory.
- How long the models stay in graphics memory after a render: not at all, 5 minutes, 15 minutes or 1 hour. A longer time makes
  the next render start faster, but other programs cannot use that memory meanwhile.

In the [helper](#the-helper-say-it-in-words): its server, its model and its key.

With the RulZ AI Tools Suite launcher running, a Windows notification tells you when a render of a minute or more ends.

## Keys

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

## From the command line

You can also tell the app what to do by typing. That is handy for a whole folder of videos, for a script of your own, or for an AI agent that works
on your PC. You do not need it: everything can be done in the window too. To say what you want in your own words, use the
[helper](#the-helper-say-it-in-words) instead.

The program is called `rulz-upscale.cmd` and lies in the folder the app was installed to. It uses the same app: what you type happens in its window,
where you can watch it and undo changes to the setup. When the app is not running, it is started minimized.

Set up the engine and do your first render in the window, because the licenses are read and accepted there. Then open the **Command Prompt** from the
Start menu and go to the app's folder. This is the usual one:

```
cd /d "%LOCALAPPDATA%\Programs\RulZ Video Upscaler"
```

**Render one video.** It waits until the render is finished and then shows where the result is:

```
rulz-upscale render "D:\Clips\beach.mp4" --mode upscale --size fullhd --speed fast
```

**Render all videos in a folder,** one after the other. When one fails, it goes on with the next. It ends early when you stop a render, when
another video is opened in the app just before a render begins, or when no video can be rendered, for example because models are missing:

```
rulz-upscale render "D:\Clips\*.mp4" --size 2k
```

**Put a box on a face and let it follow.** `faces` looks for faces and shows where they are, as numbers that you can copy into `add-box`:

```
rulz-upscale open "D:\Clips\party.mp4"
rulz-upscale faces --second 2
rulz-upscale add-box --x 42 --y 31 --width 18 --second 2 --name Ana --follow
rulz-upscale start
```

**See how far it is.** `wait` stays until the render is finished, and `stop` ends it:

```
rulz-upscale status
rulz-upscale wait
```

**Get the answer as JSON,** a form that other programs can read. It works with every command:

```
rulz-upscale status --json
```

`rulz-upscale --help` lists all commands, and `rulz-upscale add-box --help` explains one of them. It shows results as plain lines, and
some programs read letters such as ö wrong there: with `--json` every path arrives whole.

**In a batch file of your own,** write `call` before `rulz-upscale`, or the file ends after the first one. For many videos give it a pattern such as
`"D:\Clips\*.mp4"`, not one name after the other from a `for` loop: after `call`, Windows changes names that have a `%` or a `^` in them, and the
video is not found.

**If you render a project file again** after you changed something in its setup, also with `--skin` or `--size`, add `--replace`. Without it the app keeps the
setup it has and tells you so.

**What it never does:**

- It accepts no license for you. A render that needs one is refused, and you accept it in the window.
- It downloads no models unless you add `--download`. Without it you are only told how much it would be.
- It deletes nothing, and it does not change your source files.
- It uploads nothing, and it cannot be reached from other PCs or from web pages.

### Let an AI agent use it

An AI agent that can run programs on your PC, such as Claude Code, can use these commands for you. Tell it where the program is and let it read the
guide that comes with it. For example:

> Run "%LOCALAPPDATA%\Programs\RulZ Video Upscaler\rulz-upscale.cmd" guide and read it. Then make the videos in D:\Clips bigger. Ask me before you start a
> render.

- **Let it ask before it renders.** A render can keep your graphics card busy for a long time. The guide says so too, but the app cannot make an agent
  ask.
- Your videos stay on your PC with these commands. But most agents send what they read to the company that runs them: that includes the names of
  your files and the words of your boxes.

## What it cannot do yet

- It is not a video editor, and it does not serve other PCs.
- The [helper](#the-helper-say-it-in-words) cannot see the picture, open files or add photos.
- It uses one graphics card at a time.
- Full HD and 2K are the only sizes. There is no 4K.
- HDR is experimental and for videos only. A video that is HDR already is not made HDR again.
- A very long shot can be too much for the graphics memory. Cut it in two.
- Small faces that move fast do not get better, see [Stay true to the clip](#stay-true-to-the-clip).

- Only faces are followed by themselves. The app does not know who somebody is, so after a cut you choose again.
- TaoMate is experimental and for videos only.
- Real skin gives every face the same skin, and does not find a face that is small or turned fully to the side.

Some parts of the original program were left out on purpose:

| Left out | Why |
| --- | --- |
| DLSS and Neural DLSS | Their helper program contains code by NVIDIA with its own notice, logo and approval rules |
| Fast HDR | It is a separate finishing step, not part of the upscaler. It can follow later |
| Words for each part of the picture grid | Boxes do the same job more directly |

## Licenses in plain words

This is a summary, not legal advice. The license texts are what counts.

- **This app** is open source under the MIT License.
- **WanGP** has its own license, the
  [WanGP Community License 2.0](https://github.com/deepbeepmeep/Wan2GP/blob/main/LICENSE.txt). You may use it for free and
  sell what you make with it. If you sell a result itself, name WanGP, for example "Made with WanGP". WanGP is not part of
  this app or its setup program.
- **The LTX-2.5 models** by Lightricks have the
  [LTX-2.x Community License](https://github.com/Lightricks/LTX-2/blob/main/LICENSE-2_x). They are free for people and
  for companies with less than $10 million yearly revenue. Say that your results are made with AI, and make no pictures of
  real people without their consent. The models are not part of this app either: WanGP downloads them to your PC.
- **MiniMax H3**, which TaoMate draws with, has the
  [MiniMax H3 Community License](https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/main/LICENSE), and TaoMate's own files add that they
  are for academic research and demonstration only. See [TaoMate](#taomate) for who may use them. A copy of the license, with its list of
  forbidden uses, is in [licenses/MiniMax-H3-LICENSE.txt](licenses/MiniMax-H3-LICENSE.txt) and is installed with the app.
- **The language model of the helper** is one you choose, and it has a license of its own. It is not part of this app.
- **The skins of Real skin** come from HSRD-100 by Digital Reality Lab, under
  [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). You may use them for anything, also commercially, as long as you name them.

## Credits

- The upscaling engine comes from the Morpho part of
  [crisalida-studio](https://github.com/Arturogpj/crisalida-studio) by Crisálida Pictures (MIT License). It was changed to
  run without a web page. Crisálida Pictures did not make this app and does not endorse it.
- The rendering is done by [WanGP](https://github.com/deepbeepmeep/Wan2GP) by DeepBeepMeep, who did not make this app and
  does not endorse it.
- The models are [LTX-2.5](https://huggingface.co/Lightricks/LTX-2.5) by Lightricks and, for TaoMate only,
  [MiniMax H3](https://huggingface.co/MiniMaxAI/MiniMax-H3) by MiniMax with
  [TaoMate-RefVSR](https://huggingface.co/TaoLiveAIGC/TaoMate-RefVSR) by TaoLiveAIGC.
- The skins are made from [HSRD-100: 100 High-Quality 3D Human Scans Dataset](https://huggingface.co/datasets/digitalrealitylab/HSRD-100) by
  Digital Reality Lab (CC BY 4.0), and faces are followed with [MediaPipe](https://ai.google.dev/edge/mediapipe/solutions/vision/face_landmarker) by
  Google (Apache License 2.0). Both come with the app.

The full notices are in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md), which is installed with the app.

## Run from source

You need Node.js 22 or newer.

```
install.bat        installs what the app needs and builds it
run.bat            starts the app
run.bat dev        starts it with hot reload
```

Or with npm: `npm install`, `npm run dev`, `npm test`, `npm run typecheck`, `npm run build:win` (the Windows setup file).

The engine in `engine/` is Python and has tests of its own. They need no graphics card, no WanGP and no models:

```
python -m pip install -r engine/tests/requirements.txt
python -m pytest -q engine/tests
```

How it is built is described in [docs/design.md](docs/design.md), what the app and the engine say to each other in
[docs/engine-protocol.md](docs/engine-protocol.md), the commands in [docs/commands.md](docs/commands.md) and the helper in
[docs/helper.md](docs/helper.md).

## License

Open source under the [MIT License](LICENSE). The parts by others keep their own licenses, see
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

The RulZ name and logo are excluded from the MIT License; all rights reserved. If you fork or redistribute this
project, remove or replace the RulZ branding. See [LOGO-NOTICE.md](LOGO-NOTICE.md).
