# RulZ Render

Called RulZ Studio up to version 0.14.0.

Renders pictures and video clips with your own models and LoRAs on your own ComfyUI servers, without building workflows. Pick a
recipe, write a prompt, stack LoRAs, choose how many pictures and on which card, and RulZ Render shares the work out over
your servers, shows live previews and files every result in a gallery that remembers exactly how it was made.

## Recent versions

- **0.24.4**: a job no longer keeps a rented card running when its LoRA cannot be sent there. After 30 minutes in which the
  upload gets no further, the job fails with the reason, and the rental can end. An upload that hangs is called off, so that
  the next LoRA goes out. Start the job again to try once more: what had arrived is used. A slow upload that gets on is
  waited for, and is no longer taken for a lost connection. Tested with a played rental, not with a real one.
- **0.24.3**: jobs no longer keep a rented card running when its ComfyUI does not come back. After 30 minutes without a
  connection they fail with the reason, and the rental can end. RulZ Render goes on trying to connect. Time in which this PC
  sleeps or has no internet does not count. When a job had already been sent there, its result may still be on the rental:
  then it is stopped, not destroyed. Tested with a played rental, not with a real one.
- **0.24.2**: three more ways a failing download cost money on a rented card. A job whose model cannot be downloaded fails
  with the reason after 30 minutes without progress, so the rental can end; RulZ Render goes on trying, and you can start the
  job again once the model is there. A model you have no access to on Hugging Face no longer holds up the other downloads
  of a running rental. When a model has to be downloaded again, the rental ends sooner, so that it stays within
  your dollars. Tested with a played rental, not with a real one.
- **0.24.1**: a rented card with nothing left to do no longer keeps running because a model cannot be downloaded to it. RulZ
  Render goes on trying, but asks whether the card is still needed and ends the rental when nobody answers, as it does
  after other work. Before, it cost money until your limit while RulZ Render was open. Jobs that wait for the model
  still keep the card. Tested with a played rental, not with a real one.
- **0.24.0**: upscale your clips. Press **Upscale** on a clip in the Gallery and RulZ Video Upscaler makes it larger and
  sharper, as a new clip beside the original. **Upscale new clips** on the Video page does it by itself. It starts when
  ComfyUI on your PC has nothing to do, and the Queue page shows the progress. See [Upscale a clip](#upscale-a-clip). Tried
  with both apps and a stand-in for the AI model, not yet with a real upscale started from here.

  Also fixed: setting up a rented card again could say that it failed to start when everything was there already.
- **0.23.6**: in the light theme the red *Running* and *Combined* labels and chosen trigger words are easier to read on grey
  rows. The red *Grid* label on a Gallery picture has a solid background, so you can read it on any picture.
- **0.23.5**: fixes from a second audit of the screens. **Save look** and a painted mask ask before your unsaved work is
  thrown away. The keyboard focus lands on the next useful control after opening, removing, cancelling and going back,
  and Enter saves a new look. Settings says what a server address should look like. Model rows show plain names such as
  Text encoder. Green words and coloured messages are easier to read, and every progress bar has a name for screen
  readers.
- **0.23.4**: speed fixes from an audit. With a long queue the window gets only the jobs that changed, not the whole list
  several times a second. The Queue page opens about twice as fast with many batches in the list. The app starts a
  little faster when you made many LoRA tests.

<details>
<summary>Versions 0.1.0 to 0.23.3</summary>

- **0.23.3**: speed fixes from an audit. A long queue costs far less: with 400 waiting and 5,000 finished jobs the
  longest pause of the app fell from 547 to 31 ms, and the queue file is written less often (measured on a Linux
  server's processor).

  The open Gallery stays smooth when a new picture arrives, because only new and changed pictures are drawn again. The
  Grids filter and sorting by rating are much faster in large libraries: 0.4 and 2 ms instead of 49 and 58 ms with
  20,000 pictures.

  The first start after the update takes a moment longer, once. Saving settings is tried again when a virus scanner
  holds the file for a moment.
- **0.23.2**: fixes from an audit of the screens. In the Gallery you choose a tag and then press **Remove tag**; before,
  the arrow keys in that list removed tags at once. Wildcard lists, Looks, People and prompt sets ask before they drop
  changes you did not save. Settings says that changing the library folder leaves your pictures in the old one. Choices
  such as Fit / 100% work with the arrow keys, and closing a window puts the keyboard back where you were.
- **0.23.1**: fixes from an audit. After a restart, waiting jobs with a combined LoRA are sent with the right loader again
  (before, only part of the LoRA worked). A finished picture or clip that takes over a minute to download is no longer
  given up while data still arrives. **Cancel all** and **Cancel batch** stop everything at once, also with hundreds of
  jobs. Big galleries react much faster when you rate, tag or rebuild. The phone gets much less data while a queue runs
  (`RulZ-Render-Setup-0.23.1.exe`).
- **0.23.0**: **Retry** queues a failed or cancelled job again with the same settings and seed, one at a time or a whole
  batch, on the same card or another. **Whole error** shows and copies the full message. **Extend** makes a bigger test
  from a finished one and renders only the new pictures; **Fill the gaps** renders only what failed or is missing
  (`RulZ-Render-Setup-0.23.0.exe`).
- **0.22.0**: **Use a column** takes the winner of a test to the Create page, saves it as a look or sweeps its strength.
  **Set up again** puts an old test back on the Test page and names files that are gone. Fixed: checkpoint files that
  were missing vanished from a test without a word, and two training runs could both have a column called "step 1000"
  (`RulZ-Render-Setup-0.22.0.exe`).
- **0.21.0**: two new buttons for the pictures selected in the Gallery. **Upscale** enlarges up to 64 at once, each with
  its own prompt, LoRAs and model. **Export for training** copies them to a folder with a caption file each, ready for RulZ
  AI Trainer (`RulZ-Render-Setup-0.21.0.exe`).
- **0.20.0**: several takes of a video clip at once (**Clips**, 1 to 8), side by side, with **Keep only this one**. A
  **Rescan** button finds model files you just copied, and the LoRA list shows the newest first. Windows notifications
  about a rental: ready, setup failed, about to be stopped or destroyed, stopped, gone. Fixed: the Video page hid the
  progress once the first clip of a batch was done, and **Edit** in the gallery did not pick the card that made the
  picture (`RulZ-Render-Setup-0.20.0.exe`).
- **0.19.0**: sort through the gallery faster. In a picture's detail view the keyboard moves, rates, marks and deletes; Next
  goes on past the loaded pictures; stars and tags can be set for a whole selection; **Show batch** lists what was queued
  together. **Compare** shows an edit before and after with a divider to drag, also on the Edit page. RulZ Image Tournament
  now gets copies: before, a tournament could move the losing pictures out of your gallery
  (`RulZ-Render-Setup-0.19.0.exe`).
- **0.18.1**: the setup no longer crashes now and then right after its start, before it installed anything. The app itself
  works as before (`RulZ-Render-Setup-0.18.1.exe`).
- **0.18.0**: a job that waits for RAM while ComfyUI is idle now has a **Free ComfyUI's memory** button. Before, a video
  could wait for ever behind the models of an earlier job. See **How jobs are shared out** below
  (`RulZ-Render-Setup-0.18.0.exe`).
- **0.17.0**: extend a video clip. Open a MiniMax H3 clip in the Gallery and choose **Extend**, say what happens next and
  how much to add; the result is a new, longer clip with sound, up to 60 seconds in all. The original stays. See
  **Video** in the steps below (`RulZ-Render-Setup-0.17.0.exe`).
- **0.16.1**: model files in subfolders work with ComfyUI on Windows. ComfyUI there lists them with a backslash
  (`krea2\krea2_turbo...`), so RulZ Render called them missing: Krea 2 Turbo could not run and its LoRA list was empty.
  Workflows saved on Linux or WSL that name such files now run on Windows too, and the other way round
  (`RulZ-Render-Setup-0.16.1.exe`).
- **0.16.0**: ComfyUI on Windows. A server's ComfyUI folder can now be a Windows folder: RulZ Render takes it from a
  RulZ ComfyUI Launcher configuration that runs on Windows, or from **ComfyUI folder on this PC** in Settings (for any
  server on this PC; it wins over the launcher).

  LoRA sizes and trigger words, the local LoRA list and workflow forms then work as they did for WSL. A PC without WSL
  no longer starts `wsl.exe`. A new **Models** section in Settings shows, per server, which recipes are ready and which
  model files are missing, with each file's size, its Hugging Face page and whether it needs a licence click there. RulZ
  Render does not download models itself (`RulZ-Render-Setup-0.16.0.exe`).
- **0.15.0**: the app is now called **RulZ Render** (it was RulZ Studio). It updates from the launcher like before, and
  your settings, job list, tests and pictures stay where they are: the settings folder (`%APPDATA%\RulZ Studio`), an
  existing library folder, ComfyUI's output folder `RulZ Studio` and the program file `RulZ Studio.exe` keep their old
  names. Needs launcher 1.49.0 or newer to update from the launcher (`RulZ-Render-Setup-0.15.0.exe`).
- **0.14.0**: Testing without interrupting you: when a coding agent such as Claude starts the app to test it, it sets
  `RULZ_BACKGROUND=1`, and the window then opens minimized on the taskbar without taking the keyboard focus. Started the
  usual way, nothing changes (`RulZ-Studio-Setup-0.14.0.exe`).
- **0.13.0**: rent a graphics card on vast.ai from RulZ Render. The new **Rental** page rents one machine with your own account,
  sets ComfyUI and the models up on it and adds it as one more card for pictures, tests, edits and video clips. It shows
  the cost the whole time, asks what to do when the work is done, and the rental stops itself at your limit even when
  this PC is off. See [Rental](#rental) (`RulZ-Studio-Setup-0.13.0.exe`).
- **0.12.0**: your own ComfyUI workflows as forms. The new **Workflows** page lists the workflows saved in ComfyUI and shows
  one as a form with its prompts, pictures, sizes, models, LoRAs and seeds. Pictures and clips land in the gallery with
  their settings. Workflows that hold an API key are refused. Also: a cancelled job whose server is gone no longer blocks
  the queue for good. See [Workflows](#workflows) (`RulZ-Studio-Setup-0.12.0.exe`).
- **0.11.0**: saved looks and prompt wildcards on the Create page. A look keeps the model, settings and LoRAs under a name
  and works with any prompt. Wildcards give each picture of a batch its own words, from `{beach|city}` or from your own
  lists. Off by default: without them your prompt is sent exactly as typed. See [Looks](#looks) and
  [Wildcards](#wildcards) (`RulZ-Studio-Setup-0.11.0.exe`).
- **0.10.1**: likeness scores count the faces alone when the body scores cannot work, for example when the body photos
  show other clothing than the test pictures. Before, body scores near 0 pulled every overall score down without a word.
  The test now says so, and the grid says "Faces only" (`RulZ-Studio-Setup-0.10.1.exe`).
- **0.10.0**: likeness scores in LoRA tests (needs RulZ AI Trainer 4.117.0 or newer, installed from the launcher).
  Every picture of a test can get a face and body score against someone's photos, and the test says which column looks
  most like them, or that it is too close to call. The scores are on the grid picture too. Scoring runs on the processor,
  so the graphics cards stay free. See [Likeness scores](#likeness-scores) (`RulZ-Studio-Setup-0.10.0.exe`).
- **0.9.0**: takes a LoRA sent by RulZ AI Trainer (4.116.0 or newer, with launcher 1.44.0 or newer). RulZ Render opens the Create
  page, reads the server's LoRA list again and adds the LoRA; nothing else changes and nothing is rendered. When ComfyUI
  does not list it yet, RulZ Render says so and offers **Try again**. See [Send to](Settings-and-Launcher-Updates#send-to).
- **0.8.0**: the launcher (1.43.0 or newer) tells you when the render queue has run empty, with how many pictures were
  made and how many failed. Cancelling the rest of the queue yourself gives no message. See [Job notifications](Settings-and-Launcher-Updates#job-notifications).
- **0.7.1**: maintenance, no change to the app itself. Tests that failed now and then on GitHub's build machines are
  fixed, the recipe files keep their line endings on every checkout, and a release is now only built when every test
  passes (`RulZ-Studio-Setup-0.7.1.exe`).
- **0.7.0**: phone access. **Settings > Phone access > Let my phone connect** lets
  [RulZ Render for Android](Render-Android-App) start renders, watch and cancel the queue and browse the gallery over
  Tailscale, after pairing with a QR code. While it is on, closing the window hides RulZ Render in the tray (**Quit** there
  ends it). A picture that claims a size over 8192 px is refused before it is opened (`RulZ-Studio-Setup-0.7.0.exe`).
- **0.6.0**: safer job list and fewer double actions. When the job list file is locked or damaged, RulZ Render tries
  again, then says so and does not start, instead of starting with an empty list that would overwrite it; a damaged file
  is kept aside under its own `.bad` name.

  A picture is filed only after its finish time is saved, so a crash or quit never files it twice. Pictures filed before
  a later failure show up in the Gallery. A download the server refuses (403, 404) fails the job at once. Tags added
  quickly are all kept, **Grids only** and **Videos only** exclude each other, and Previous/Next stop at the ends.

  Double clicks on **Same with a new seed**, **Add server** and **Save** do the job once. A seed typed in random mode
  switches to fixed. Escape closes the Add LoRA panel (`RulZ-Studio-Setup-0.6.0.exe`).
- **0.5.2**: less memory and fewer redraws. Painting large masks uses far less memory (undo history at most 256 MiB; the
  mask picture is made without a full-size colour copy). Test grids are drawn one at a time, and their row labels no
  longer overlap on tall grids.

  Gallery video tiles let go of their clip when scrolled away. The prompt helper's Cancel, answers and Undo survive
  switching pages, separately for the image and the video prompt. **Start** on the Edit page says so when the picture or
  mask changed while sending. Thumbnails of pictures deleted outside RulZ Render are removed after a rebuild
  (`RulZ-Studio-Setup-0.5.2.exe`).
- **0.5.1**: bug fixes. Selecting a picture in the **Gallery** (Ctrl- or Shift-click) no longer turns the window black.
  Model and LoRA lists fill in once a server comes online, also when RulZ Render started first. The gallery keeps
  loading more pictures while renders finish.

  Holding Ctrl+Enter queues one batch, not many. The missing-model lines always belong to the model chosen now. Finished
  jobs in the Queue show their picture, not the last preview. A picture whose download is interrupted is fetched again
  (up to 5 tries) instead of failing the job, and a job is not sent when the queue file cannot be saved. A damaged
  trigger words file is kept aside instead of overwritten (`RulZ-Studio-Setup-0.5.1.exe`).
- **0.5.0**: in the launcher (category **ComfyUI**, launcher 1.34.0). New recipes **Ideogram 4.6** (good with text in
  pictures, 12 steps) and **MOSS Image** (SFT and Base, 25 steps, negative prompt), text to image. A **prompt helper**
  next to the prompt on the Create and Video pages: **Expand**, **Rewrite for this model** and **Variations** (tick
  the prompts you want; they render as one batch). It asks RulZ LLM Suite on this PC. The video time-left estimate no
  longer reads far too low at the start (`RulZ-Studio-Setup-0.5.0.exe`).
- **0.4.0**: video. A new **Video** page makes MiniMax H3 clips with sound, from a prompt or from a prompt plus one
  **Reference picture**. 5 seconds (124 frames) by default, up to 15 seconds, 6 steps with the Pika H3 Flex adapter,
  video LoRAs. Video runs on an RTX 50 card only and needs about 52 GiB of free WSL RAM; a 5 second clip took about 4.5
  minutes on an RTX 5060 Ti.

  Clips play in the gallery (**Videos only** filter) and keep their settings. Also marks the MiniMax H3 Image edits and
  the base Qwen-Image 2.1 prompt edit as tested (`RulZ-Studio-Setup-0.4.0.exe`).
- **0.3.0**: image edits. A new **Edit** page (open it from a gallery picture or a file) with **Image to image**,
  **Inpaint** (paint a mask; only the painted part changes), **Upscale** (4x-UltraSharpV2 to 2x plus a short model
  pass, or the model alone) and **Edit with a prompt** (Qwen-Image 2.1 only) (`RulZ-Studio-Setup-0.3.0.exe`).
- **0.2.0**: LoRA tests. A new **Test** page for strength sweeps, checkpoint compares, X/Y grids and saved prompt
  sets; each test ends in one labelled grid picture in the gallery, with every cell picture filed and tagged. Gallery
  grid badge, **Grids only** filter, **Show pictures** and **Test these settings**. Also fixes a rare second copy of a
  picture after a retried collect. The gallery index is rebuilt once from the pictures' settings files at the first
  start (`RulZ-Studio-Setup-0.2.0.exe`).
- **0.1.0**: first release. Recipes for Krea 2 Turbo, Qwen-Image 2.1, Qwen-Image 2.1 Turbo and MiniMax H3 Image; a
  LoRA stack with trigger words; jobs shared over several servers under a RAM safety rule; gallery with filters,
  ratings, tags, **Use these settings**, Recycle Bin and handoff to RulZ Image Tournament and RulZ Image Grid. Not in
  the launcher yet: install it from the GitHub release (`RulZ-Studio-Setup-0.1.0.exe`).

</details>

## What it needs

- One or more running ComfyUI servers, version 0.48.0 or newer. RulZ Render never starts, stops or restarts them; servers
  set up in RulZ ComfyUI Launcher are found automatically, and others can be added by address in Settings.
- The models each recipe uses, in the server's model folders. RulZ Render checks before it sends anything and says which
  model file or node is missing. **Settings, Models** lists everything missing per server, with sizes and download pages.
- For a server on this PC, its ComfyUI folder (from RulZ ComfyUI Launcher, or **ComfyUI folder on this PC** in Settings),
  so RulZ Render can read LoRA sizes and trigger words. ComfyUI on Windows and inside WSL both work.
- For RulZ combined adapter files (OFT + LoRA and similar): the `RulZOFTLoRALoader` node from ComfyUI-RulZnodes.
- For the prompt helper: RulZ LLM Suite running, with its local API server on (Developer tab, port 1234 by default)
  and a model loaded.

## Prompt helper

- **Expand** adds detail to your prompt; **Rewrite for this model** rewrites it the way the recipe's model likes;
  **Variations** asks for 2 to 8 different prompts and shows them as a list: untick the ones you don't want and press
  **Generate variations** to render one picture (or clip) per prompt as one batch.
- Expand and Rewrite replace the prompt and offer **Undo** until you type again. The prompt is locked while the helper
  works; **Cancel** stops it, and it gives up after 2 minutes.
- Settings, **Prompt helper**: LLM Suite's address and the model. Left empty, RulZ Render uses the first local model LLM
  Suite has loaded and never a cloud model; nothing leaves your PC unless you pick a cloud model yourself (the list
  marks them).

## Using it

1. **Create:** pick a recipe, write the prompt, set size, steps and seed. Add LoRAs: the list shows only those that
   fit the recipe's model family, with their trigger words (switch single words off if you like). Choose the batch
   size, the seed mode and the card: one server or **Both**, then **Generate**.
2. **Queue:** every job with its server, a live preview and, when it waits, the reason. Cancel a job, a batch or
   everything. **Retry** queues a failed or cancelled job again with the same settings and seed, and **Retry failed**
   does it for a whole batch; the button next to it chooses another card. **Whole error** shows the full message.
3. **Gallery:** filter by prompt, recipe, family, model, LoRA, tag, rating or date. Open a picture to see every
   setting; **Use these settings** puts them back on the Create page (same seed, same card gives the same picture),
   **Same with a new seed** does the same with a new seed. Rate, tag, move to the Recycle Bin, send to Image
   Tournament or Image Grid, or **Open in ComfyUI**.

   <details>
   <summary>Keys, upscaling, export for training and comparing</summary>

   - **Keys in the detail view:** Left and Right move, 1 to 5 rate, 0 clears the rating, M marks (adds to the selection),
     Delete moves to the Recycle Bin and opens the next picture. It asks first, unless you switch that off for as long as
     the window is open.
   - **Upscale** many pictures: Ctrl+click the pictures, press **Upscale**, choose the size and whether each picture's model
     adds detail. The list shows what each one becomes, or why it is skipped.
   - **Export for training:** select the pictures, press the button and choose a folder. You get `001.png` with `001.txt` and
     so on; the caption is your prompt without the trigger words. Nothing in the folder is replaced. Look over the captions
     marked **Inpaint** or **Source gone** before you train.
   - **Selected pictures** (Ctrl- or Shift-click, or M): rate them all, add or remove a tag, send them on, or delete them.
   - **Show batch** lists the pictures queued together with this one.
   - **Show original** and **Compare**, on pictures made on the Edit page: before and after in one frame with a divider to
     drag, fitted or at 100%.
   - **Image Tournament gets copies**, kept in the `Tournament` folder of your library folder, because it can move losing
     pictures away. RulZ Render never deletes them; Settings shows their size and opens the folder.

   </details>

4. **Test:** try a LoRA in a grid.

   <details>
   <summary>Kinds of test, the grid picture, and what you can do afterwards</summary>

   - **Strength sweep:** one LoRA at several strengths (0 to 1.25 by default), same seeds in every column.
   - **Checkpoint compare:** the files one training run saved, found by the step number at the end of their names,
     as columns. Each file uses its own trigger words.
   - **X/Y grid:** columns and optional rows over LoRA file, LoRA strength, variant, steps, guidance, sampler, seed or
     a find-and-replace in the prompt.
   - **Prompt sets:** saved lists of prompts that add rows, each prompt with each seed.
   - **Use a column** (on a finished test): pick the best column, then **Use on Create**, **Save as look** or **Sweep its
     strength**.
   - **Set up again** puts an old test back on the page, so you can change something and run it once more.
   - **Extend** does the same, but keeps the finished pictures: add seeds, strengths or prompts, and only the new pictures
     are rendered. **Fill the gaps** renders only the pictures that failed, were cancelled or were deleted. Both make a
     new test and leave the old one as it was. The page says first how many pictures it reuses and renders, and why.

   RulZ Render shows the picture count first, asks above 64 and refuses above 400. A test runs on one card (the RTX 50
   card by default). When it ends, the app draws one grid picture labelled with the columns, rows, test name, recipe,
   LoRAs and seeds, and files it in the gallery next to every cell picture.

   If a picture cannot be loaded, no grid is saved and the test shows **Draw grid again**; trash a grid to get a new
   one. **Score likeness** adds face and body scores: see [Likeness scores](#likeness-scores).

   </details>

5. **Edit:** change a picture from the gallery (**Edit** in its detail view) or from a file.

   <details>
   <summary>The four edits, and where results go</summary>

   - **Image to image:** redraw the whole picture from a prompt; **Denoise** sets how much changes.
   - **Inpaint:** paint where the picture should change (brush, eraser, Undo, Invert, Clear). RulZ Render crops around
     the mask, renders that part and pastes it back with a soft edge. **Grow the mask** (8 px) and **Soft edge**
     (32 px) set how far the change reaches; everything further out stays exactly as it was.
   - **Upscale:** 2x with 4x-UltraSharpV2 and a short model pass for detail (switch it off for the model alone), up
     to about 4.2 megapixels.
   - **Edit with a prompt:** describe the change and Qwen-Image 2.1 makes it.

   Results go to the gallery tagged `edit`, linked to the picture they came from.

   </details>

6. **Video:** choose **Text** or **Reference picture** (a gallery picture or a file that the clip's person or scene is
   based on), write the prompt (describe sounds too: the clip has sound), set the length in seconds and the size. The
   length is rounded up to the nearest length the model takes (5 s becomes 124 frames, 5.2 s).

   Add video LoRAs, then **Generate**. The page shows a live preview frame and the time left; the finished clip plays on
   the page and goes to the gallery tagged `video`, where **Use these settings** brings it back to the Video page. Clips
   cannot be sent to Image Tournament or Image Grid, or used as an edit input.

   <details>
   <summary>Several takes, and extending a clip</summary>

   **Takes:** set **Clips** (1 to 8) to get several clips of the same settings with different seeds. They stand side by
   side while the rest still renders; when all have ended, **Keep only this one** moves the others to the Recycle Bin.

   **Extend a clip:** open a clip in the Gallery and choose **Extend**. Describe what happens next, sounds included
   (without them the new part tends to get quieter), and choose how much to add: 0.7 to 13.5 seconds. The model sees the
   last 1.6 seconds of the clip again and goes on from there, in the size of the clip.

   You get a new clip with both parts, and it can be extended again, up to 60 seconds in all. It works for clips RulZ
   Render made with MiniMax H3, at least 2.3 seconds long and under 99 MiB.

   </details>

## Upscale a clip

[RulZ Video Upscaler](Video-Upscaler) on the same PC makes a clip larger and sharper. You need its version 0.5.0 or newer.
Do one upscale in its own window first: it asks for the license and downloads the models there.

1. Open a clip in the Gallery and press **Upscale**, or select several clips there.
2. Choose **Full HD** or **2K**, and **Fast** or **Full** (2 to 3 times slower).
3. The Queue page shows the progress, with **Cancel** and **Try again**. It can take minutes to hours.

The result is a new clip with an **Upscaled** badge. **Show original** and **Show upscaled clip** lead from one to the other.
To have every new clip upscaled, switch on **Upscale new clips** on the Video page.

<details>
<summary>How it shares the graphics card, and the limits</summary>

- Clips are upscaled one at a time, once no ComfyUI on this PC has had anything to do for 10 seconds. ComfyUI is then
  asked to unload its models, and RulZ Render's jobs for this PC wait until the clip is done. They go before the next
  clip. Rented cards go on working.
- The upscaler is started minimized and closed afterwards. One that you opened yourself stays open and only gives the
  graphics memory back (from its version 0.6.1). Your own render in it is never stopped: the clip waits.
- If you close RulZ Render, the upscale goes on, and its result is fetched at the next start.
- An upscaled clip cannot be extended or upscaled again. Clips from the Workflows page and LoRA tests are not upscaled by
  the switch.
- The phone shows upscaled clips but cannot start an upscale.

</details>

## Workflows

Run a workflow you saved in ComfyUI without opening ComfyUI.

1. Open the **Workflows** page and choose a server. RulZ Render lists the workflows saved there.
2. Open one. Prompts, pictures, sizes, models, LoRAs and seeds are at the top, the rest is under **More settings**.
3. Change what you want, set **Runs** (1 to 64) and press **Generate**. RulZ Render runs the job ComfyUI itself would run, with
   your values in it. Every file the workflow's save nodes write goes to the gallery, tagged `workflow`.

- **Arrange the form** renames, hides and moves fields. Only RulZ Render's form changes, never the workflow in ComfyUI. Nodes
  with the same title carry the number ComfyUI shows on them, such as `Load LoRA #12`.
- **Use these settings** in the gallery opens the form with that picture's values, even when the workflow has been changed
  or deleted in ComfyUI since.
- When the workflow was changed in ComfyUI, the page says so. **Update the form** brings the new version in and keeps what
  you set yourself.
- Each seed is **Random**, **Fixed** or **One higher**, on its own.

| RulZ Render says | What to do |
| --- | --- |
| The workflow holds an API key or a password | Take the key out of the node it names, save the workflow in ComfyUI and open it again. RulZ Render never stores keys. The message says where the RulZ vision nodes can read their key from instead. |
| A node is not installed on the server | Install the node pack in ComfyUI, or choose a server that has it. |
| The workflow saves no picture or video | Add a save node for a picture or a video in ComfyUI. |
| The workflow must run alone | RulZ Render cannot tell how much memory it needs, so it waits until no other RulZ Render job is on that computer. |

Videos and sounds a workflow reads must already be in ComfyUI's input folder. The phone can neither open nor start a
workflow, and sees its pictures without prompt or settings. But a picture you **Share** from the phone is the original file,
and ComfyUI may have written the whole workflow into it.

## Looks

A look is the Create page's setup under a name: the model with its variant and files, every setting you see (size and
negative prompt too), and the LoRAs with their strengths and trigger words.

- **Save look** asks for a name and, if you want, text to put before and after your prompt, such as a style line.
- Choose a look in the **Look** card to apply it. Your prompt, seed, number of pictures, card and the Wildcards switch
  stay. The text before and after is shown under the prompt, with a button to clear each, and is added with a comma when
  the picture is made.
- **Undo** puts the page back, except for the prompt. It is offered until you change something the look set.
- When the page differs from the look, the card says **changed** and **Update look** overwrites the look.
- **Manage looks** (the icon next to the buttons) renames, copies and removes them.

## Wildcards

Turn on **Wildcards** in the Prompt card. Then:

- `{beach|city|forest}` picks one of the options for each picture.
- `__hair__` picks one line from your list named `hair`. **Wildcard lists** adds, edits and removes lists, one entry per
  line.
- **Random** picks again for every picture. The picks follow the seed, so the same seed and prompt give the same picks.
- **Every combination** makes one picture for each combination, up to 64. The number of combinations then replaces
  **Pictures in this batch**.

A line under the switch says how many pictures you get and what the first one says, or what is wrong with the prompt. A
prompt that cannot be read queues nothing. Braces inside braces are not allowed. If your prompt needs real braces, turn
Wildcards off.

In the gallery, **Use these settings** brings back a picture's own words, and **Use the pattern** brings back the prompt
with its wildcards, the seed and the count. A test takes the first picture's picks.

Looks and wildcards work on the Create page only, not on Video, Edit or the phone.

## Likeness scores

Let RulZ Render measure which strength, checkpoint or setting of a LoRA test looks most like the person.

1. Install or update **RulZ AI Trainer** (4.117.0 or newer) from the launcher. RulZ Render uses its scoring.
2. On the Test page, press **Manage people**, give the person a name and add photos or a folder. 8 to 20 clear photos
   work best; from a folder with more than 24, 24 evenly spread ones are used. For body scores the photos must show the
   person from the head to at least mid-thigh, in clothing like the test pictures'. The photos stay where they are.
3. Turn on **Score likeness**, choose the person and run the test. When the pictures are done they are scored, then the
   grid is drawn with the scores on it.

Tests you made earlier have **Score this test**. **Draw the grid with the scores** then replaces the old grid, which goes
to the Recycle Bin.

**Reading the scores.** 0 is a stranger (or this test's own pictures without the LoRA, when it has them) and 100 is as
alike as the person's own photos are to each other.

| You see | It means |
| --- | --- |
| **Best** | That column leads every other by at least 4 points on average and wins more than half of the direct comparisons (same prompt and seed). |
| **Too close to call** | No column does both. |
| **Weak result** | Fewer than 4 direct comparisons. Add seeds or prompts. |
| **Only the faces count here** | The body scores are near 0 in every column with the LoRA: the pictures probably differ from the body photos in clothing or framing. The body is left out of the overall score. Body photos that look more like the pictures make it count again. |
| **no face** | No face was found, so the picture has no overall score. Its body score is still shown. |
| A warning about the second face scorer | It prefers another column. Look at the pictures yourself. |

A high score can also come from an overcooked LoRA: your own eye decides.

**Models.** Nothing is downloaded until you press **Download** on the Likeness card. The second face scorer (about 460 MB)
is optional.

**Good to know.** A scoring that fails or is stopped never costs you the test: the grid is drawn without scores. Closing
RulZ Render in the middle is fine, it scores again at the next start. Removing a test removes its scores; the numbers stay on
the saved grid. Phones cannot see people or photos, but a grid with scores on it shows on a paired phone like any other
grid picture.

## Rental

Rent one GPU machine on [vast.ai](https://vast.ai) with your own account and use it as one more card. It costs real money
per hour: RulZ Render asks before it rents and shows the price and the cost so far in its top bar.

1. Open the **Rental** page. Under **Set-up**, RulZ Render uses the vast.ai API key and the SSH key this PC already has, or you
   add them there. Some models also need a Hugging Face token.
2. Pick the models to download and your limits: hours and dollars (4 hours and $5 unless you change them).
3. Pick an offer and confirm the price. The list starts with the lowest cost of the **first hour**, with the download of the
   models included: some cheap cards charge more for the download than for the hours.
4. Wait until the rental is **Ready**. In our own test that took 19 minutes, of which 10 were the machine starting up.
5. Choose the rental as the card on the Create, Edit, Video or Test page. LoRAs a job needs are uploaded from this PC.

Only jobs you send to the rental run on it. **Both** still means your own cards, and a job never moves between the rental and
your own cards. Imported ComfyUI workflows do not run on a rental.

**How it ends**

| What happens | What the rental does |
| --- | --- |
| Its work is done | RulZ Render asks: **Destroy it**, **Stop it** or **Keep 1 more hour**. |
| Nobody answers for 30 minutes | It is destroyed when every result is on this PC and checked, otherwise stopped. |
| It never got any work | RulZ Render asks after 15 minutes. |
| A model cannot be downloaded to it | The tries go on, but after 15 minutes without progress they no longer count as work. After 30 minutes the jobs that need it fail with the reason. |
| A LoRA cannot be sent to it | After 30 minutes without progress the jobs that need it fail with the reason. |
| Its ComfyUI cannot be reached | RulZ Render goes on trying. After 30 minutes its jobs fail with the reason, and the question follows. |
| It reaches your limit | It stops itself, also when RulZ Render or this PC is off. A job still running then is lost. |
| The connection drops or RulZ Render closes | It goes on working. The app fetches the results when it is back. If the app stays away for 30 minutes and nothing runs, it stops itself. |

- **Windows notifications** say when the rental is ready, its setup failed, the 30 minutes start, it stopped, or it is gone.
  Clicking one opens the Rental page. The switch and a **Test** button are under **Settings > Notifications**.
- **Stopped is not free.** vast.ai charges for the disk until you destroy the rental, and your prompts and LoRAs stay on it.
  **Start** brings it back if its card is still free.
- **Destroy** deletes everything on the rental. The results already on this PC stay.
- A new job may need the memory the models of the last job still hold. RulZ Render then empties the rental's memory first and
  the Queue page says so.
- The cost RulZ Render shows is its own estimate of rent, disk and download. vast.ai's bill counts.
- The API key and the Hugging Face token are stored encrypted by Windows and never sent to the rental.
- A rental can be neither seen nor used from the phone. Its pictures show in the gallery like any other.

## How jobs are shared out

- RulZ Render keeps at most one of its own jobs waiting per server, so your own ComfyUI jobs are never stuck behind a long
  list, and the next job can still go to whichever server is free first.
- **RAM rule:** ComfyUI servers on one PC share its memory (inside WSL, the WSL VM's), and two big model loads at once can
  run it out. Before a job makes a server load models, RulZ Render checks that the free RAM ComfyUI reports covers what the recipe needs plus a safety
  margin (12 GiB by default, set in Settings). Otherwise the job waits and the Queue page says why.
- **Free ComfyUI's memory:** ComfyUI keeps the models of earlier jobs in RAM, so a big job (a video after Krea 2, say)
  can wait for memory that nothing else releases. While that ComfyUI is idle, the waiting job has this button, on the
  Queue page and under the live preview.

  It has ComfyUI unload its models, and the job starts by itself once enough RAM is free. RulZ Render
  unloads models on your own servers only after that click, or before it upscales a clip. If it was not enough, the job says so: close other programs, or lower
  the RAM margin in Settings.
- A server that already has the job's models loaded gets it first. nvfp4 recipes (Krea 2 Turbo, MiniMax H3 Image)
  prefer an RTX 50 card. Video runs only on an RTX 50 card; with **Both** chosen it waits for that card.
- Free VRAM never makes a job wait: ComfyUI keeps the last models on the card and frees them when the next job asks.

## Where things are kept

- Settings, the job list, tests, prompt sets, looks, wildcard lists, people and likeness scores: `%APPDATA%\RulZ Studio\`.
  The arrangement of workflow forms and their last values are there too. A damaged test, prompt-set, look or wildcard entry is kept in a `.bad` file next to its file.
- Pictures: the library folder (default `RulZ Render` for a new install; an existing `RulZ Studio` folder stays), one folder per day, each picture
  with a `.json` file holding everything needed to make it again. ComfyUI also keeps its own copy in its output
  folder, under `RulZ Studio`.
- Changing the library folder does not move your pictures. They stay in the old folder, and choosing it again shows them.
- Pictures and masks an edit reads: the library folder's `Inputs` folder. Before an edit runs they are uploaded into
  each server's ComfyUI input folder, under `rulz-studio`; RulZ Render never removes them from there, so clear that folder
  yourself now and then. When you change the library folder, `Inputs` is copied (not moved) to the new one.
- The workflow each picture was made with: the library folder's `Workflows` folder. It is copied along when you change the
  library folder.
- After a restart, RulZ Render collects pictures that finished while it was closed and carries on with the rest of the
  queue.

[README (full reference)](https://github.com/speedyrulz/RulZ-AI-Tools-Suite/blob/main/apps/rulz-studio/README.md#readme)
