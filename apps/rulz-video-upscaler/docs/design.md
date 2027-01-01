# RulZ Video Upscaler: design

A Windows app that makes videos and pictures bigger and sharper on your own NVIDIA card. The upscaling engine is taken from
the "Morpho" part of [crisalida-studio](https://github.com/Arturogpj/crisalida-studio) (MIT). The app around it is new.

## Why, and what counts as done

The engine is good but lives inside a plugin of WanGP, a web app, next to many other tools. This app gives the upscaler its
own window: open a clip, pick what to do, press Start, compare before and after.

Goals:

- The same renders as the original engine: same recipes, windows, seed and shot handling.
- A person who has never heard of WanGP can set it up from inside the app.
- A person who already runs WanGP can point the app at that folder and download nothing twice.
- Every message is a plain sentence that says what to do next.

Not goals: a video editor, a general WanGP front end, a server for other PCs.

It would be a failure if it: changed a WanGP folder it does not own, downloaded tens of gigabytes without a clear yes, lost a
finished part because a later part failed, or replaced the source file.

## The engine needs WanGP

The engine has no model code of its own. It hands jobs to [WanGP](https://github.com/deepbeepmeep/Wan2GP) through its Python
API and replaces some functions of its LTX-2 code while it runs. So the app needs a WanGP with its Python environment.

### Approaches considered

| Way | For | Against |
| --- | --- | --- |
| **A. App in Electron, engine in WanGP's own Python, started as a child process** (chosen) | Same renders. The app starts at once and survives an engine crash. Fits the suite's other apps | Two languages, one protocol between them |
| B. Rewrite the LTX pipeline without WanGP | No WanGP needed | Weeks of work, other results, WanGP's low-memory loading would have to be rebuilt |
| C. Keep it a WanGP plugin and wrap its web page in a window | Least code | Not a standalone app. It keeps the whole studio, its hub and its look |

### Where WanGP comes from

1. **The app installs its own** (default): it downloads one fixed WanGP version and a Python of its own into a folder the
   person picks. Nothing else on the PC is changed, also not the Hugging Face folder of other programs. WanGP's code is never part of our setup program or repository, its licence
   asks for that to be handled separately.
2. **A WanGP you have**: the app looks for its Python environment and version and uses them as they are. It installs and
   updates nothing there and keeps its own settings file. Models there are found and used; missing ones go to the app's own
   folder where WanGP allows it.

Tested with WanGP 24.11, commit `2f8de1aa48df28b53c6e7b0a775895307c83e584`. Another version works only if the functions the engine replaces are still the same: the
engine checks them at start and says so in one sentence when they are not.

## Parts

```
renderer (React)  <- state, calls ->  main (Electron)  <- JSON lines ->  engine (WanGP's Python)
```

- **Renderer**: draws the state and sends what the person does. It never names a file path: files come from dialogs or drops.
- **Main**: settings, the open source and its project, the results list, the install, the engine process, the talk with the helper's server. One state object,
  pushed to the window when it changes.
- **Engine** (`engine/`): `service.py` reads one command per line and answers. Looking at a video (size, cuts, pictures) needs
  only OpenCV, so it is quick; WanGP is loaded at the first render or models check. The protocol is in
  [engine-protocol.md](engine-protocol.md).

The engine keeps no settings. Every render gets everything it needs in its start command, so the app is the only place that
stores what the person set up.

## What the app does

- **Upscale**: the whole picture is redrawn with finer detail at Full HD (1920 x 1088) or 2K (2048 x 1152). A clip with
  another shape keeps its shape and gets the same number of pixels. **Fast** starts from the clip and does the last 3 of
  the model's 8 steps, **Full** does all 8 from noise. Both work at full size all the way, in windows that overlap by half.
- **Boxes**: a box around a face, a sign or an object. Its part is cut out, enlarged to one full window, refined with its own
  words and photo, and laid back with a soft edge. A box can follow its subject: place it on a few frames, it glides between,
  or let it follow a face by itself (see "A box that follows a face").
- **Refine objects**: only the boxes, the rest of the picture stays as it is.
- **HDR**: turns a normal clip into HDR10 (experimental). Always the whole clip into one file, 17 to 2993 frames.
- **Shots**: hard cuts are found, can be corrected, and each shot is rendered on its own and joined with the original sound.
  Shots can be left out, or saved as separate files.
- **Pictures**: a still picture works the same way and comes out as a PNG.
- **Stay true to the clip** (on by default, `refine/faithful.py`): the last step of every render except HDR. First the coarse
  picture of the source, at its own size or at half the finished size when it is larger than that, takes the place of the coarse
  picture of the render, so only fine detail is the model's. Grain is left out of it: what differs no more than in the calmest
  places of a picture. Then both are compared at a small size, by structure and by level in LAB: where they differ, the enlarged
  source is shown. The places grow by one frame and fade over three, never across a cut. The step reads the finished parts, so
  switching it needs no new render.
- **Compare**: before and after with a wipe line or side by side, zoom, one timeline.
- **Speed and sound**: every frame stays, and so do the original's frame rate and sound. The model knows 24 to 30 frames per
  second, so a clip of 60 is handed over as if it had 30 and gets its own rate back at the end, without encoding again.
- **The real speed**: files are often wrong about their frame rate (film on a DVD, recordings made by a browser, GIFs), so it is
  worked out from the times of the pictures. A video whose rate changes along the way (phones in dim light, recorded screens,
  damaged files) is read by a steady clock at its usual rate: a picture that stands longer counts as several frames, so
  everything stays with its sound. The result says so. Slides that stand for seconds are read at 10 frames a second. Sound that
  starts before or after the picture keeps its place.
- **Recordings made of parts** (`.ts`, `.m2ts`, `.mpg`: TV, camcorders, files stuck together) can have a clock that starts over
  on the way. The engine then works on a copy with one clock, not encoded again, in the work folder.
- **Frame numbers**: a file is shown before all of it was read, and its clock can turn out to be another one. The project knows
  the clock it was made by, and `retime` moves its cuts, boxes and undo steps to the same pictures (src/shared/geometry.ts).
- **Interlaced video** (tapes, DVDs, camcorders) is turned into whole pictures first, one for two halves.
- **Sound tracks**: AAC, MP3, AC-3 and ALAC are copied as they are, others become AAC. A track that cannot be read, like the
  second one of new iPhones, is left out, and the result says so. Sound with more channels than AAC takes becomes stereo.
- **Kept parts**: a finished shot or box is kept. Starting again only renders what changed, also after a stop or a crash.
- **Project files** (`.rulzupscale`): a copy of the setup with its photos, to keep or pass on, see [project-file.md](project-file.md). No path is
  in it, only the name, size and date of the video. It is treated as coming from a stranger: nothing in it is trusted, and opening one starts nothing. It asks
  before it takes the place of work, and the old setup stays one Undo away.

### What real renders showed

Measured on one clip with a known 1080p original (two shots, 78 frames, 854 x 480 to Full HD) on an RTX 4060 Ti:

- The model breaks small faces that move fast, from the second frame of a shot on. Fast, Full, 1 to 3 steps, a tighter box, other
  words and WanGP's GPU programs switched off all showed the same. The decoder is not the cause: coded and decoded without the
  model, the face stays.
- Three blind judges compared 7 pictures of that face with the original. For the render alone they never said "the same person"
  for sure, after the step above they said it every time.
- The distance to the original (LPIPS, lower is better) with the finished app, Fast and one box:

  | | Plain enlarging | The render alone | Stay true to the clip |
  | --- | --- | --- | --- |
  | Whole picture | 0.137 | 0.130 | 0.105 |
  | The face, frames 1 to 8 | 0.097 | 0.163 | 0.088 |
  | The face, frames 9 to 24 | 0.123 | 0.206 | 0.110 |

- The gain that can be seen is modest: two blind judges gave the whole picture 6 and 6 of 10 points, plain enlarging 6 and 5, and
  the original 8 and 9.
- Leaving out the grain costs a little: the fine joints of dark stone walls come out about 4% further from the original than
  without that. Without it, the film grain of made-up test clips came back.
- Fast took 9 min 36 s with one box, Full 20 min 17 s. At most about 6 GB of the card were in use.

Limits: sides are multiples of 64, an odd side of a source loses one row of pixels, HDR takes up to 2993 frames in one go
(WanGP keeps an HDR video in memory), and pictures cannot become HDR.

### Colours

The YUV numbers of a file are taken as BT.601 on the way in and on the way out, whatever the file says, with ffmpeg's exact
conversion. That keeps the numbers as they are over several rounds of saving, except for the very strongest BT.709 colours:
pure green, red, blue or magenta come out a little weaker. What the numbers mean (BT.709 for most videos) is written on the
finished file. HDR sources are turned into normal colours first, and the result says so.

### A box that follows a face

**The app finds faces, it never recognizes them.** No description of a face is made or kept, and nobody is compared with anybody. The
person says who is who.

- "Follow the face" finds the face in the box on the frame that is shown and follows it through the shot in both directions
  (`engine/upscaler/skin/box.py`), with the same two small networks as Real skin. The answer is ordinary places of the box, so the
  render, Undo, copying and the compare view need nothing new, and the person can correct each one.
- **It ends rather than guesses.** From picture to picture, two people who cross look like one. So each piece of 48 pictures is
  followed back again from its last face: where the two ways differ, somebody else was followed, and only the part before counts. A
  face that is hidden for more than 8 pictures ends it too, because nothing tells whether the one that comes out is the same. The app
  says where and why, and the person puts the box on the face again. The second time fills in the rest and leaves the first part alone.
- The box gets a place only where the straight line between two others would be more than 2% of the box off. Calm shots need two to five,
  lively ones several per second. Above 20 they are not listed one by one, and a drag takes those within half a second along.
- The box is at least 1.6 times as high as the face: its edge is soft, and with 1.3 only half of the new picture would be left at the chin.
  It has one size for the whole shot, because the models need one. In an upright video a near face can be larger than any box; the app says so.
- **Another skin for each face is not there yet.** Real skin keeps two skins in memory at most, and its faces have no boxes that a choice could
  belong to. It has to be settled first how a face is named without recognizing it.
- Tried with films made of two real faces: crossing, hidden, swapped behind something, quick, and down to 28 pixels high in 720p. Not tried:
  faces turned fully away, more than two people close together.
- Three small faces (90 to 100 pixels high in Full HD, two shots of 3 seconds), with Stay true to the clip, without a box and with one: detail
  7.4 to 8.6, 8.3 to 8.7 and 5.8 to 6.8 (the real film: 12.7, 13.8 and 8.6), points of the face off by 0.78 to 0.69%, 0.92 to 0.69% and 0.71 to
  0.68% of its height. SSIM hardly moved (0.932 to 0.933, 0.926 to 0.931, 0.957 to 0.955). With it off every face was further from the real
  film, with a box less so.
- One large face (3 seconds, a 308 pixel face in Full HD, 12 places): no step at the edge of the box. With Stay true to the clip the face was as
  close to the real film as without a box (SSIM 0.947 both). Without it, 0.898 with the box and 0.904 without: where the box moves about 27
  pixels a frame, what stands still behind the face runs through the box, and the model smears it.

### Real skin

`engine/upscaler/skin/`: a way of working of its own (`mode: 'skin'`) and a last step after every other one but HDR. Everything runs on the
processor, because the graphics card holds the video model then, and it is quick enough.

- **Following** (`follow.py`): two small networks (MediaPipe's, as ONNX, run by OpenCV because WanGP has no onnxruntime) find each face and 478 points
  on it. Every picture is unrolled onto a flat map, and optical flow measures what is still shifted there. Only the calm parts of that are used, so
  the pores do not swim. This is done once per shot and kept in the work folder `skin`, by everything that went into the pictures.
- **Which faces:** up to 8 at a time that are at least 90 pixels high where the skin is laid on. When there are more, a clearly larger one takes the
  place of the smallest.
- **Long shots** are followed in pieces of 192 pictures that share 24, to keep memory small. The pieces choose where the skin
  sits by themselves, about 5 pixels beside each other on a real close-up. So a piece is moved onto the one before (0.4 pixels are left) and goes
  back so slowly that it cannot be seen.
- **Videos that are read slowly:** in AVI, TS and MPG files and in videos with an uneven frame rate all frames before a start have to be counted.
  Such a video is first copied once.
- **Laying on** (`lay.py`): the scan's bumps are lit with the light found on the face, softened to the sharpness of the picture, and left out where
  there are eyes, lips, hair or a hand.
- **The rest of the picture:** only the YUV numbers under the skin are changed, before the file is saved. So a picture that is not touched is
  only encoded once more (CRF 10).
- **The look at a face** (`skin` in the protocol) follows 9 pictures around the frame and runs beside a render. The last faces stay in memory, so
  another slider answers in about a second; the scans leave memory after three minutes.
- **Compared with the original program** on a real close-up of 56 pictures: the points on the face lie half a pixel from it on average. OpenCV gives
  the same points as onnxruntime to 0.0002.

### Remembered people and things

A name, a few words and a photo that can be used again in another video (`src/main/people.ts`, kept in `people.json`, at most 200).

- **The app finds faces, it never recognizes them.** No face vectors are made or kept. The person says who is who, from a list.
- **Only when asked:** an entry is made with "Remember it for other videos", never by itself. For a person with a photo the app asks whether they
  agreed, and main refuses without it. The answer is not kept: it is a reminder, not a proof.
- **Using one is a copy** into the box or the TaoMate photos, as one undo step. Nothing that happens to the entry later changes a project or makes a
  finished part old. TaoMate takes 300 letters for a photo, so longer words are cut there, and a name stands in for missing words.
- **Which photos are kept:** those that a project or an entry uses (`App.usedPhotos`). When one of the two files was damaged or could not be
  written, nobody knows, and no photo is deleted. At later starts the photos that the kept `.bak` names count as used for as long as it is
  there, so it can still be repaired; others are tidied as always. The rest goes when the app closes and at the next start, not before: an undo step can still show it.
- **Forget** takes only the entry away. With "Also take the photo out of my videos" the photo leaves every saved project, the open one and the undo
  steps, and is deleted at once. Not while a render runs, because the engine reads the photo more than once. Every kept copy of the same
  picture goes: the bytes without their notes are compared, because a photo from a project file has lost them and so has another checksum.
  `people.json` is written first; when that fails, nothing is touched. A `people.json.bak` of an earlier damage stays as it is.
- **Remove everything** empties both files with their older copies (`.bak`, half-written ones), deletes the folder `photos`, and takes the names of boxes
  out of `results.json`, also out of the notes. Results, project files and finished parts stay, and the dialog says so.
- **After a render that was ended hard**, copies of photos can be left in the work folder `wangp`. The engine empties it at every start, and the
  app when it closes and when a photo is taken out of the videos, together with `follow` unless a face is being followed. Half-written files of a crash go at the next start.
- Everything is in the app's data folder, not encrypted: whoever uses the same Windows account can open it, and the window says so.

### TaoMate

The fourth way of working (`mode: 'taomate'`), in `engine/upscaler/refine/taomate.py`. WanGP has TaoMate-RefVSR as an "upsampler" of its
own, so the app sends a normal postprocessing job (`edit_postprocessing`) and wraps four functions of WanGP's handler while that job
runs. A WanGP without a TaoMate that fits still does everything else: its names are checked only when they are needed
(`NEEDED_TAOMATE`).

- **Size:** TaoMate enlarges 2, 3 or 4 times. The clip is first laid at the size that ends on the chosen one, so nothing is enlarged twice.
  The window works the size out the same way (`taomateSize`, checked by `tests/fixtures/geometry.json`).
- **One piece:** a shot of up to 362 frames is drawn at once. WanGP would also cut where the finished frames pass 2 GB, which for a
  1080p clip is after 86 frames, so the app gives the length itself. Pieces of a longer shot share 22 frames, and each starts from the
  finished frames of the one before.
- **Light and colours:** the large shapes of light and colour are those of the clip, frame by frame. A dark clip is brightened up to three
  times before and darkened back after.
  WanGP reads a video about one level too dark, so the colours come from the clip as the app itself reads it.
- **Border:** the model works on multiples of 128. WanGP fills a clip up by repeating its outermost pixels, and TaoMate drew those streaks
  about 7 pixels deep into every side of the picture. So the app fills the clip up first, mirrored, and cuts that off again after.
- **Memory:** LTX and H3 are never loaded together. A card under 14.5 GB starts with WanGP's four overlapping parts of the picture (2x2),
  and any other gets them after it ran out of memory once. WanGP tries five times to save a video, and each try would draw it all
  again, so a failed one ends the rest at once. The same goes for loading the models.
- **Sound:** the shot is handed over with its sound, which TaoMate listens to, unless the clip has another speed than the model gets.
- **Kept parts** depend on the clip, the size, the words, the photos' contents and how much is redrawn. A photo for one shot leaves the other
  shots as they are.
- **Checked** with the real WanGP and everything but the model itself (`engine/tests/real_wangp.py`, jobs `with_taomate...`), and
  with two real renders.

#### What real TaoMate renders showed

Two close-ups (59 and 54 frames, 24 fps) of the open film Tears of Steel, shrunk from 1920 x 800 to 640 x 266 and drawn at 2232 x 928, with
one photo per person, on a rented RTX 5070 Ti and a rented RTX 4060 Ti, both with 16 GB:

- About 160 to 170 s per shot on the 5070 Ti and 360 s on the 4060 Ti (60 and 140 s for each of the two steps). At most 5.3 GB of the
  card, and 47 and 32 GB of main memory, in use.
- In four parts of the picture, one shot took 264 s on the 4060 Ti with at most 3.6 GB of the card, and no seams can be seen.
- Fine detail (spread of the Laplacian; original 5.1 and 5.2): plain enlarging 1.6 and 1.8, TaoMate 2.7 and 3.6.
- Pixel by pixel it is further from the original than plain enlarging (32 against 38 dB): the detail is drawn, not recovered.
- The man's shot once more without a photo: also sharp, with more marks on the skin that he does not have.
- The first render showed the streaks and the darkness described above. Both are gone in the second: change from row to row at the top edge
  is 0.8 to 1.2 there instead of 0.3 to 0.7 (original 1.7 to 2.0), and 0.1 level is left of 1.3.

### Left out of the first version

| Part | Why |
| --- | --- |
| DLSS and Neural DLSS | The worker program contains NVIDIA code with its own notice, logo and approval duties |
| Fast HDR | A separate finish step, not part of the upscaler. Can follow |
| Another skin for each face | Needs a face to be known again from shot to shot |
| Words per window | The boxes do the same job more directly |

### The command line

`rulz-upscale.cmd` gives other programs the app's own commands. The list is `src/shared/commands.ts`, the way they travel is in
[commands.md](commands.md).

- **It is the same app, not a second one.** Two programs that render would fight over the card, the kept parts and the saved projects. So a command
  goes to the running app, and when none runs, one is started minimized. The person sees in the window what happens.
- **The window owns the project.** It has the project and its Undo steps already. A second copy in main would be a second truth, so what changes the
  setup runs in the window, as the same step of Undo that a click makes. Main does the files, the faces and the render.
- **A pipe with a key, no port.** A web page can reach a port on this PC, but not a named pipe. Its name and its key are random and new at every start,
  in a file that only this Windows account can read. What runs under the same account could read the app's files anyway.
- **Electron as Node:** the installed program runs the command line itself (`ELECTRON_RUN_AS_NODE`), so nothing has to be installed beside it and
  no second runtime is shipped.
- **Commands that belong together name their file.** The window stays usable, and two programs can send at the same time. So `render` sends the number of
  the opening with every command, and one that comes too late is refused, not carried out on somebody else's file.
- **No dialogs.** Nobody may be there to answer one, and the command would wait for ever. What the window would ask is refused with a sentence that
  says what to do.
- **No consent to a licence.** Only a person can agree, and a program that types is none. There is no command for it: the render is refused and the
  person agrees in the window. A download is not a licence, but large, so it needs `--download` each time.
- **Nothing that cannot be taken back:** no command deletes a file, forgets a person or changes a setting. `save-project` writes over a file only
  with `--replace`.
- **Finding faces** (`faces` in the protocol) gives only places on one frame, so that a program that cannot see the picture can put a box on a face. It
  says where a face is, never whose.

### The helper

A chat in which a language model that the person chose works the app. The rules, the limits and how it talks to a server are in [helper.md](helper.md).

- **The list of commands is all it can do.** The same list as for the command line, so there is one place that says what there is, and every check counts
  for both. A model can be fooled by words in a box or in a project file, and small ones get things wrong. Free code or a shell would make each of
  these mistakes a danger. This way the worst one is a changed setup, and that is one Undo away.
- **Not offered:** opening, closing and saving files, photos, and quitting. They need paths, which the model never sees, or they end what the person is
  doing. Values that are paths are left out of the other commands. A call for one of these is refused, not only hidden.
- **The click is in main.** A render takes the card for a long time and can begin with a large download, so it waits for a person. Main asks, writes the words
  of the card from the real setup, and looks at that setup again right before the render begins: another setup is another question. If the window or the
  model decided, a mistake in either could start one. The model hears only yes or no, and has no value that stands for a yes.
- **The app says what happened.** Each step stands in the talk with the sentence of the command, not with the model's. Models claim things they did not do.
- **No pictures are sent,** to no server. Faces and homes of other people are in them, and who agreed to send words did not agree to that. Finding faces gives
  places as numbers, which is enough for most boxes. The price is that it cannot find a sign or a car by itself.
- **No names of files either.** They say who and where. Main leaves them out of the answers field by field, and out of the app's sentences by looking for
  them. A sentence with a path that it does not know is held back as a whole.
- **No model is shipped or downloaded, and none is suggested as the default.** One that is good enough has several GB and a licence of its own, and would need a
  second program beside WanGP to run. Many people have Ollama or LM Studio already, and these speak the same protocol. So the app needs no new
  library either.
- **Where a server is, is told by its address alone.** Asking the network what a name means could give another answer a moment later. A name that only looks private
  counts as online, which asks once too often but never once too little. What a server on this PC passes on to others cannot be seen from outside. Ollama and
  RulZ LLM Suite do that with some models and tell it when they are asked, so these are not offered there. Any other program could do it unseen.
- **The talk is not saved.** It can hold what people say about others in their videos. The setup that came of it is saved with the project, and that is what
  counts. The server, the model and the encrypted key are kept.
- **One card for two.** The model and a render do not fit beside each other on most cards. They take turns, rather than that one of them fails halfway.
- **Tried with real models** (the whole app on Linux): Nemotron 3.5 Lightning and LFM 3 1.7B on OpenRouter, Qwen3 1.7B in Ollama on the processor. What they
  stumbled over is caught in `tools.ts` and `helper.ts`, not only asked for in the prompt: a frame and a second at once, places for a box before the answer of
  `faces`, an empty answer, and "undo that" after several changes. A change is answered without what is against a render, or models report it as a failure.
- **Ollama cuts off without a word** what is longer than its context, which is 4096 on many cards. So the app asks it for the size, sends less and tells the person.
- **Not measured yet:** how much graphics memory is free in time, and larger models on a graphics card.

## Licences the app must handle

- **crisalida-studio** (MIT): notice in `THIRD_PARTY_NOTICES.md`, shipped with the app, credit in About.
- **WanGP** (WanGP Community License 2.0): free wrappers are allowed when they name WanGP in About or the docs. Shown and
  accepted before the install. The app must stay free.
- **LTX-2.5 models** (LTX-2.x Community License): shown and accepted before the first download, with the points that touch the
  person: free below $10 million yearly revenue, say that results are AI-made, no pictures of real people without their consent.
- **MiniMax H3 and TaoMate-RefVSR**: asked before the first TaoMate render, see below.

No model is part of the setup program, also none for the helper. WanGP downloads the LTX-2.5 models, about 43 GB, only after both yeses (WanGP and LTX),
and those of TaoMate, about 42 GB, only after the answer for MiniMax H3.

### MiniMax H3 and TaoMate

What the two licences ask for, and how the app does it:

- **The MiniMax H3 Community License** (2026-08-02, a copy is in `licenses/`) is written for everywhere but the US, the EU, the UK
  and South Korea, also for the results. The app offers H3 in the US for personal, non-commercial use only. Commercial use there,
  and any use in the EU, the UK and South Korea, needs MiniMax's permission. So the app asks which of the three is true:
  outside these places, in the US and not commercial, or with a permission of one's own. It asks, it does not look up where the
  PC is. The answer is kept in `h3Licence` with the version of the text. `agreeH3` takes nothing else.
- **TaoMate-RefVSR's files** by TaoLiveAIGC are for academic research and demonstration, not for commercial use, everywhere.
- **Where the models come from:** WanGP downloads its converted copies from `DeepBeepMeep/MiniMax-H3` on Hugging Face, TaoMate's
  two files too. They are never part of this repository, a release or the setup program.
- **The answer comes first:** Start opens the dialog (`kind: 'h3'`), and main refuses a TaoMate render, and with it the download, without a
  current `h3Licence`. The LTX licence is not needed for it.
- **The name:** "MiniMax H3" stands where TaoMate is chosen, beside every result it made, in the note inside the file, in About, the README,
  the notices and the wiki. Example pictures have to be labelled as made by AI with MiniMax H3.
- **Safeguards and reports** (section V.5 asks for reasonable safeguards, looked at again from time to time, a way to report forbidden use,
  and that reports are acted on). What the app does: the question before the first render, with the rules on consent, deception and
  saying that it is AI; the note in every file and beside the results; a link to the repository's issues beside the results, in About, the
  README and the notices. The maintainer of the repository reads those reports and acts on them, and looks at this list again with every
  release that changes TaoMate. There is no filter for content: H3 has none for local use.
- If a later version of H3 requires a safety filter, it has to be kept before the app moves to that
  version.

## Rules for the build

- The app id is `rulz-video-upscaler`. A tag that starts with `v` would start the launcher's own release.
- WanGP, models and kept parts never live in the install folder: an update empties it.
- The engine process ends with the app: it watches its input and leaves when that closes.
- A render is stopped by asking WanGP first and by ending the process when it does not answer.
- The result goes to the output folder under a new name. Nothing is ever overwritten.
- Tests never use a GPU. `engine/tests` runs whole jobs with a stand-in that only enlarges the clip. Before WanGP's pin moves,
  run the same jobs through the real WanGP on a CPU with only `LTX2.generate` replaced: that is where frames get lost when its
  windows change. What can only be seen on a GPU is listed in the README as not tested until somebody did it.
