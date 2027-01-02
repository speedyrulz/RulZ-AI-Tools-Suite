# RulZ Render

Called RulZ Studio up to version 0.14.0.

Render pictures with your own models and LoRAs on your own ComfyUI servers, without building workflows. Pick a
recipe, write a prompt, stack LoRAs, choose how many pictures and on which card, and RulZ Render queues the work over your
servers, shows live previews and files every result in a gallery that remembers exactly how it was made.

Windows, Electron. Install it from RulZ AI Tools Suite's launcher (category ComfyUI), or from the GitHub release
(`RulZ-Render-Setup-<version>.exe`; up to version 0.14.0 `RulZ-Studio-Setup-<version>.exe`). Version 0.5.0 adds Ideogram 4.6 and MOSS Image, the prompt helper and the
launcher entry.

## What it needs

- One or more running ComfyUI servers, version 0.48.0 or newer. RulZ Render never starts, stops or restarts them.
- The models each recipe uses, in the server's model folders (RulZ Render checks before it sends anything and says which
  file or node is missing).
- For combined adapter files (OFT + LoRA and the other RulZ layouts): the `RulZOFTLoRALoader` node from
  ComfyUI-RulZnodes. Plain LoRA, LoKr, LoHa, OFT and BOFT files use ComfyUI's own loader.

## Recipes

| Recipe | Model family | Default size | Notes |
| --- | --- | --- | --- |
| Krea 2 Turbo | Krea 2 | 1024 x 1024, 8 steps | Prefers an RTX 50 card (nvfp4) |
| Qwen-Image 2.1 | Qwen-Image 2.1 | 1024 x 1024, 25 steps | Has a negative prompt |
| Qwen-Image 2.1 Turbo | Qwen-Image 2.1 | 1024 x 1024 | Has a negative prompt |
| MiniMax H3 Image | MiniMax H3 Image | 1440 x 1440, 6 steps | Needs about 36 GiB of free RAM to load |
| Ideogram 4.6 | Ideogram 4.6 | 1024 x 1024, 12 steps | Text to image only; no negative prompt; about 19 GiB of RAM (estimate) |
| MOSS Image (SFT and Base) | MOSS Image | 1024 x 1024, 25 steps | Text to image only; has a negative prompt; skip-layer guidance on, as in ComfyUI's template; about 14 GiB of RAM (estimate) |
| MiniMax H3 video, text | MiniMax H3 Video | 1024 x 1024, 5 s (124 frames), 6 steps | Video page; RTX 50 card only; about 40 GiB of RAM; has sound |
| MiniMax H3 video, reference picture | MiniMax H3 Video | 1024 x 1024, 5 s (124 frames), 6 steps | Video page; same needs, plus one reference picture |
| MiniMax H3 video, extend | MiniMax H3 Video | The size of the clip, adds 4.3 s (141 frames rendered), 6 steps | Video page; same needs, plus a clip RulZ Render made with MiniMax H3 |

Each recipe names default model files; the **Model** picker on the Create page lists the other files the server has.
The Ideogram 4.6 and MOSS Image recipes follow ComfyUI's own templates and were rendered in a live test on an RTX 5060
Ti (Ideogram 4.6 about 7 s of sampling, MOSS Image about 18 s, at 1024 x 1024). Their RAM numbers are estimates from
the file sizes.

## Prompt helper

Next to the prompt on the Create and Video pages are three buttons that ask a model in RulZ LLM Suite (on this PC):

- **Expand** adds detail to a short prompt.
- **Rewrite for this model** words the prompt the way the recipe's model likes it (each recipe carries a short note).
- **Variations** asks for 2 to 8 different wordings (the number field beside it). Untick the ones you do not want and
  press **Generate variations**: RulZ Render queues one picture (or clip) per prompt as one batch, with the other settings
  unchanged.

Expand and Rewrite replace the prompt text and offer **Undo** until you edit it again. While a request runs the
buttons are off and **Cancel** stops it. Requests have a two minute limit.

Start LLM Suite's server and share a model in its Developer tab. Nothing leaves this PC unless you pick a cloud model
yourself.

<details>
<summary>Which model answers, and what is sent</summary>

Start LLM Suite's server and share a model in its Developer tab (RulZ Render asks `http://127.0.0.1:1234` by default).
**Settings, Prompt helper** shows whether it is running, lists the shared models (**Refresh**), and lets you pick the
model or change the address. With no model picked RulZ Render uses the first local model that is loaded in LLM Suite; if
none is loaded it says so instead of using another one.

The picker lists loaded local models first, then local ones that are not loaded (LLM Suite loads them on first use),
then cloud ones such as OpenRouter. Only the address in Settings is ever asked (a redirect to another address is
refused), from RulZ Render's main process, and the prompts and answers are not stored.

Nothing leaves this PC unless you pick a cloud model yourself: then the prompt goes to that provider. If LLM Suite is
not running, the buttons say so in one sentence.

</details>

## Edit recipes

The Edit page uses these:

| Edit | Krea 2 Turbo | Qwen-Image 2.1 and Turbo | MiniMax H3 Image | Model only |
| --- | --- | --- | --- | --- |
| Image to image | Yes | Yes | Yes | |
| Inpaint | Yes | Yes | Yes (weak quality) | |
| Upscale | Yes | Yes | Yes | 4x-UltraSharpV2, no model pass |
| Edit with a prompt | | Yes | | |

**Edit with a prompt** is Qwen-Image 2.1 only: Krea 2 ignores the reference picture. Every edit above was rendered in
a live test. MiniMax H3 Image inpaint keeps every pixel outside the mask, but what it draws inside often strays from
the prompt (other clothes, extra jewellery).

## Pages

- **Create:** write a prompt, pick a recipe, models and LoRAs, and choose the card.

<details>
<summary>Everything on the Create page</summary>

- **Create:** recipe, models, prompt (and negative where the recipe has one), size, seed, steps and sampler, the LoRA
  stack, batch size (1 to 64), seed mode (random, fixed or counting up; typing a seed in random mode switches to fixed,
  so that seed is used) and which card: one server or **Both**.

  The LoRA list shows only LoRAs that fit the recipe's model family. Each LoRA's trigger words come from RulZ Render's
  own list, RulZ Model Library or the LoRA's training notes; switch single words off, or edit the list. Trigger words go
  in front of the prompt, once each.

</details>

- **Edit:** change a picture from the gallery or a file: redraw it, paint a part to redraw, enlarge it, or describe the
  change.

<details>
<summary>The four edits, and where results go</summary>

- **Edit:** change a picture from the gallery (**Edit** in the detail view) or from a file (**Open a picture...**).
  Four tabs:
  - **Image to image:** redraw the whole picture from a prompt. **Denoise** sets how much changes (low keeps more).
  - **Inpaint:** paint a mask with the brush (eraser, brush size, Undo, Invert, Clear) and only the painted part is
    redrawn. RulZ Render crops around the mask, renders the crop, and pastes it back with a soft edge. **Grow the mask**
    (8 px) and **Soft edge** (32 px) set how far the change reaches; every pixel further out stays exactly as it was.
  - **Upscale:** 4x-UltraSharpV2 scaled to 2x, then a short model pass (about 0.3 denoise) to add detail. Switch the
    pass off for the model upscale alone. Output is capped at about 4.2 megapixels.
  - **Edit with a prompt:** describe the change ("make the t-shirt bright red") and Qwen-Image 2.1 edits the picture.

  Results go to the gallery tagged `edit` and `edit: <kind>`, linked to the picture they came from. **Compare**
  under a result wipes between before and after. The Edit page has its own LoRA stack,
  seed, picture count and card choice; it starts on the card that made the picture.

</details>

- **Video:** make a clip with MiniMax H3. See [Video](#video) below.
- **Workflows:** run a workflow you saved in ComfyUI as a form. See [Workflows](#workflows) below.
- **Test:** try a LoRA in a grid: at several strengths, several checkpoints side by side, an X/Y grid, or a set of
  prompts. Asks above 64 pictures and refuses above 400.

<details>
<summary>The four kinds of test, the grid picture, and what you can do afterwards</summary>

- **Test:** try a LoRA in a grid. Four kinds:
  - **Strength sweep:** one LoRA at several strengths (0, 0.25, 0.5, 0.75, 1.0, 1.25 by default), same seeds.
  - **Checkpoint compare:** the files a training run saved (grouped by the step number at the end of the name), or
    files you pick, as columns.
  - **X/Y grid:** columns and optional rows over LoRA file, LoRA strength, recipe variant, steps, guidance, sampler,
    seed, or prompt find-and-replace.
  - **Prompt set:** a saved list of prompts adds rows (each prompt with each seed). Save, edit and reuse sets.

  The Test page shows the picture count first, asks above 64 and refuses above 400. A test runs on one card (the RTX
  50 card by default). When it ends, RulZ Render draws one labelled grid picture (columns, rows, test name, recipe, LoRAs
  and seeds) and files it in the gallery; every cell picture is filed too, tagged with the test. If a picture cannot
  be loaded, the grid is not saved and the test shows **Draw grid again**. Trash a grid to get a new one.

  **Score likeness** gives every picture of a test a face and body score against someone's photos. See
  [Likeness scores](#likeness-scores) below.

  **Use a column** on a finished test takes one column further: **Use on Create** (your prompt and seed there stay),
  **Save as look**, or **Sweep its strength**. The settings and trigger words come from a picture of that column. The
  best column is chosen for you only when the likeness scores name a clear one.

  **Set up again** puts an old test back on the page with its own prompts, seeds and card, and names every file that is
  not there any more. When two training runs both have a "step 1000" column, the labels also carry the name of the run.

  **Extend** puts a finished test back on the page to add seeds, strengths or prompts, and renders only the pictures it
  does not have yet. **Fill the gaps** renders only those that failed, were cancelled or were deleted. Both make a new
  test; the old one stays as it was.

  Before you start, the page says how many pictures it reuses and renders, and why. A picture is reused only when it
  would come out the same now, so a replaced LoRA file, other trigger words or a changed recipe means it is rendered
  again. When a LoRA file's date is not known, the page says so.

</details>

- **Queue:** every job with its server, state, live preview and why it is waiting.

<details>
<summary>Cancel, retry and errors</summary>

- **Queue:** every job with its server, state, live preview and why it is waiting. Cancel one job, one batch or
  everything. **Retry** queues a failed or cancelled job again with the same settings and seed, in its old place;
  **Retry failed** does it for a whole batch.

  The button next to it chooses another card, and a job that was for a rental always asks first, because a rental costs
  money. **Whole error** shows the full message, with **Copy**. A failed picture of a LoRA test has **Fill the gaps**
  instead, which opens the test.

</details>

- **Gallery:** every picture and clip with its settings. Filter, rate, tag, compare, reuse the settings, or send
  pictures to another app.

<details>
<summary>Filters, keyboard, sending pictures on, grids and clips</summary>

- **Gallery:** filter by prompt text, recipe, model family, model file, LoRA, tag, rating and date. The detail view
  shows every setting. **Use these settings** puts them back on the Create page; **New seed** does the same with a new
  seed.

  Rate (stars), tag, move to the Recycle Bin, send pictures to RulZ Image Tournament or RulZ Image Grid, or **Open in
  ComfyUI** (opens the server's page and shows the file, which carries its workflow, in Explorer).

  Sort through many pictures with the keyboard: in the detail view **Left** and **Right** go to the picture before and
  after, **1** to **5** rate, **0** clears the rating, **M** marks the picture (adds it to the selection) and **Delete**
  moves it to the Recycle Bin and opens the next one.

  It asks first; you can tell it not to ask again while the window is open. With pictures selected, the bar above the
  gallery rates them all, or adds or removes a tag. **Show batch** lists the pictures that were queued together. A
  picture made on the Edit page has **Show original** and **Compare**: both pictures in one frame with a divider to
  drag, fitted or at 100%.

  Image Tournament gets copies, because it can move losing pictures to another folder. They are kept in the `Tournament`
  folder of your library folder and are never deleted by RulZ Render; Settings shows how much they take. Image Grid gets
  the originals. Grids have a badge and their own filter (**Grids only**); **Show pictures** lists a test's cells, and
  **Test these settings** opens a picture's settings on the Test page.

  Clips have a film badge with their length and their own filter (**Videos only**; ticking it unticks **Grids only**,
  and the other way round); see Video below for what the detail view does with them.

</details>

- **Upscale** and **Export for training** (with pictures selected in the Gallery): enlarge up to 64 pictures, or copy
  them to a folder with captions.

<details>
<summary>Upscale and Export for training</summary>

- **Upscale** (with pictures selected in the Gallery): up to 64 at a time, each with its own prompt, LoRAs and model. The
  list shows every new size, or why a picture is skipped (a clip, a grid, a missing file, or it would not get larger). A
  picture whose model has no upscale recipe, or that was made by an instruction or a workflow, is enlarged without
  the detail pass. Each picture is its own batch in the queue.
- **Export for training** (with pictures selected): copies them to a folder as `001.png` with `001.txt`. The caption is
  the prompt as typed, without trigger words; one more word can be removed from all. Pictures made by an
  instruction (Edit with a prompt) get no caption, and captions from inpaint are marked to check. Numbers go on after what
  is in the folder and nothing is replaced. The PNG copies leave out the embedded prompt, model and LoRA names unless you
  keep them; JPEG and WebP copies keep theirs.

</details>

- **Rental:** rent a card on vast.ai and use it like one of your own; see [below](#rental-a-card-on-vastai).
- **Settings:** servers (with the ComfyUI folder of each server on this PC), the Models check, library folder, RAM safety
  margin, prompt helper (LLM Suite address and model), default card, theme.

## Likeness scores

A LoRA test can say which column looks most like the person. RulZ AI Trainer 4.117.0 or newer does the scoring: RulZ Render
finds the copy the RulZ AI Tools Suite launcher installed and starts its scoring command on the processor, so the
graphics cards stay free. Without it the Likeness card says what is missing and the rest of RulZ Render works as before.

1. On the Test page, open **Manage people**, give the person a name and add photos or a folder. 8 to 20 clear photos
   work best; from more than 24, 24 evenly spread ones are used. Body scores need photos from the head to at least
   mid-thigh, in clothing like the test pictures'; other photos can be given for the body alone. Only the paths are
   remembered: the photos stay where they are.
2. Turn on **Score likeness** and choose the person. Missing scoring models are downloaded only when you press
   **Download** (the second face scorer is about 460 MB and optional).
3. Run the test. When its pictures are done they are scored, and then the grid picture is drawn with the scores on it:
   a line under each picture, the average under each column label, and the answer at the top.

A finished test can be scored later with **Score this test**, and **Draw the grid with the scores** replaces its grid
(the old one goes to the Recycle Bin).

How to read it:

<details>
<summary>What the scores and the answer mean</summary>

- 0 is a stranger and 100 is as alike as the person's own photos are to each other. When the test has pictures without
  the LoRA (strength 0 or no file), 0 is the average of those.
- **Best** needs an average lead of at least 4 points over every other column and more than half of the direct
  comparisons (same prompt and seed). Otherwise it is **Too close to call**. Under 4 comparisons the answer is marked weak.
- Pictures without the LoRA are scored but never named best. A picture with no visible face gets no overall score.
- When the body scores are near 0 (under 10) in every column with the LoRA, the pictures probably differ from the body
  photos in clothing or framing. If there are face scores, RulZ Render then says so and judges by the faces alone; the table still shows the body as
  "not counted" and the grid says "Faces only".
- With the second face scorer, RulZ Render warns when it prefers another column than the first.

</details>

- A high score can also come from an overcooked LoRA. Your own eye decides.

A failed or stopped scoring never costs you the test: the grid is drawn without scores. One test is scored at a time,
and an unfinished scoring starts again after a restart. Phones cannot see people or photos or start a scoring; a grid
picture with scores on it shows on a paired phone like every other grid.

## Looks

A look is the Create page's whole setup under a name: the model and its variant and files, every setting you see
(size and negative prompt too), and the LoRAs with their strengths and trigger words. The prompt, the seed and the
number of pictures are not part of it, so a look works with whatever prompt is on the page.

- **Save look** asks for a name and, if you want, text to put **before** and **after** your prompt (a style line, for
  instance). The page's own before and after text is filled in. A look with the same name (capitals do not count) is
  refused.
- Choosing a look in the **Look** card applies it. Your prompt, seed, seed mode, number of pictures, the graphics card
  choice and the Wildcards switch stay. The page shows "Before your prompt: ..." and "After your prompt: ..." lines with
  a button to clear each; the text is joined to the prompt with a comma when the picture is made.
- Model files the look names but this PC does not have are listed above **Generate**, as for any other settings. The
  look also says when a LoRA is not in the servers' LoRA list, when its variant is gone, or when its recipe has dropped
  a setting. If the recipe itself is gone, nothing changes.
- **Undo** puts the page back as it was before the look (except the prompt). It is offered only while the page is still
  as the look left it.
- When the page differs from the current look, the card says **changed** and **Update look** overwrites it, keeping its
  name.
- **Manage looks** lists them with the recipe and the number of LoRAs. A look can be renamed, its before and after text
  edited, copied ("<name> copy", then "copy 2") or removed.

Looks are used on the Create page only. They are not on the Video or Edit pages, and the phone cannot see them.

## Wildcards

Turn on **Wildcards** (in the Prompt card) and each picture of a batch gets its own words:

- `{beach|city|forest}` picks one of the options.
- `__hair__` picks one line from the wildcard list named `hair`. **Wildcard lists** adds, edits and removes lists (one
  entry per line; names use letters, digits, spaces, - and _).
- **Random** picks again for every picture. The picks follow the seed, so the same seed and prompt give the same batch.
  **Every combination** makes one picture for each combination, last group varying fastest; **Pictures in this batch**
  then shows the count. A batch has at most 64 pictures; with more combinations, take out some options.
- A line under the switch says "Makes 12 pictures. First: ..." (with "For example:" when the seed is chosen at Generate)
  or what is wrong with the prompt. A prompt that cannot be read queues nothing.

With Wildcards off, the prompt is sent exactly as written, braces and double underscores included. Every picture
remembers the pattern it came from: **Use the pattern** in the gallery puts it back on the page with wildcards on and
the same seed and count, while **Use these settings** puts back the picture's own words. The Test page takes the joined
prompt, or with wildcards on the first picture's picks. Wildcards work on the Create page only.

## Workflows

The **Workflows** page lists the workflows saved in a running ComfyUI server and turns one into a form: its prompts,
pictures, sizes, models, LoRAs and seeds at the top, everything else under **More settings**. **Generate** runs exactly
the job ComfyUI itself would run, with your values in it. Subgraphs, bypassed and muted nodes and reroutes work.

- **Arrange the form** renames a field, hides it, moves it, or sends it between the top part and More settings. This is
  RulZ Render's own arrangement: the workflow in ComfyUI is never changed. Nodes with the same title carry the number
  ComfyUI shows on them (`Load LoRA #12`).
- **Pictures** come from a file, the clipboard, the Gallery or ComfyUI's own input folder. Videos and sounds a workflow
  reads have to be in ComfyUI's input folder already.
- **Seeds** are Random, Fixed or One higher, each on its own, and **Runs** (1 to 64) queues the workflow that many times.
- **Results.** Every file the workflow's save nodes write lands in the Gallery, tagged `workflow`. **Use these
  settings** opens the form again with that picture's values, also after the workflow was changed or deleted in
  ComfyUI: RulZ Render keeps the version each picture was made with in the library folder, under `Workflows`.
- **Changed in ComfyUI.** When the saved workflow is newer than the form, the page says so, and **Update the form**
  brings the new version in. What you set yourself stays.
- **Memory.** RulZ Render adds up the model files a workflow names. When it cannot tell (a node that loads a model of its
  own, a file whose size is unknown), the workflow waits until no other RulZ Render job is on that machine and runs alone.

What does not work:

- **A workflow with an API key or password in it is refused**, with the name of the node and field. RulZ Render never stores
  keys. Take the key out of the workflow; the RulZ vision nodes can read it from a file or an environment variable
  instead, and the message names them.
- A workflow has to be saved in ComfyUI, and it needs at least one node that saves a picture or a video.
- Values that come from an old primitive node are used as saved and have no field.
- The phone can neither open nor start a workflow. It shows the pictures without their prompt or settings. **Share**
  on the phone sends the file as ComfyUI wrote it, which can hold the workflow.

## Video

The **Video** page (between Edit and Test) makes a clip with MiniMax H3, using the Pika H3 Flex adapter and six
sampling steps. A 5 second clip took about four minutes in the live tests (231 s for text mode). Three modes:

- **Text:** the prompt alone.
- **Reference picture:** one picture the clip starts from and keeps the look of. Open a file, or press **Make a
  video** on a picture in the Gallery. There is no first-frame mode.
- **Extend:** goes on from a clip. Open it in the Gallery and choose **Extend**, then say what happens next (name the
  sounds too, or the new part tends to get quieter). The model sees the last 1.6 seconds again and adds 0.7 to 13.5
  seconds in the size of the clip.

  The result is a new clip with both parts; the original stays. A clip can be extended again, up to 60 seconds in all.
  It has to be a clip RulZ Render made with MiniMax H3, at least 2.3 seconds long and under 99 MiB. The phone shows
  extended clips but cannot make them.

A clip is 1 to 15 seconds long (default 5), and **Clips** makes 1 to 8 takes of the same settings.

<details>
<summary>Length, the other settings and several takes</summary>

**Length** is in seconds (1 to 15, default 5). The model takes lengths of 17 k + 5 frames at 24 frames per second, so
the page rounds up and shows the frames: 5 s is 124 frames, 15 s is 362.

The other settings are size presets, a seed (random, fixed, or **Same as last**), LoRAs trained for MiniMax H3 video
(the adapter file is never offered as a LoRA), and under **Advanced** the knots (the six sigma steps, `1000, 750, 500,
250, 100, 40, 0`) and the adapter file.

The preview pane shows the latest preview frame, the step and the time left; once sampling is over the clip is decoded,
which is silent for about a minute and shows **Decoding**. The finished clip plays in the pane, with its sound.

**Clips** (1 to 8) makes several takes of the same settings. With a random seed each clip gets its own; with **Fixed**
and **Same as last** the seeds count up. When the gallery has clips of the same length and size from that card, a line
says about how long it will take. Finished clips stand side by side, labelled by seed, while the others still render.
Once all have ended, **Keep only this one** moves the others to the Recycle Bin, after asking.

</details>

What it needs:

- An **RTX 50 card** (the text encoder is nvfp4). RulZ Render never sends a clip to another card: a job waits, and a job
  pinned to another card fails with a message that says so.
- About **52 GiB of free RAM** on the server's PC: 40 GiB for the models plus the RAM safety margin in Settings (12 GiB by default).
- On the server: the **WAS node suite** (the `WASPikaH3FlexLoRA` and `WASPikaH3FlexSampling` nodes) and the **Pika H3
  Flex adapter** file in the server's `loras` folder. The recipe check names whatever is missing.

### Upscale a clip

Open a clip in the Gallery and press **Upscale**, or select several clips there. Choose **Full HD** or **2K** and **Fast** or
**Full**. [RulZ Video Upscaler](https://github.com/speedyrulz/RulZ-AI-Tools-Suite/wiki/Video-Upscaler) on the same PC makes
the clip larger and sharper. The result is a new clip in the Gallery with an **Upscaled** badge; **Show original** and **Show
upscaled clip** lead from one to the other. To have it done by itself, switch on **Upscale new clips** on the Video page.

- It needs RulZ Video Upscaler 0.5.0 or newer. Do one upscale in its own window first: it asks for the license and
  downloads the models there. RulZ Render never agrees to a license or downloads models for you.
- An upscale takes minutes to hours. The Queue page shows each clip with its progress, **Cancel** and **Try again**.

<details>
<summary>How it shares the graphics card, and the limits</summary>

Clips are upscaled one at a time. Each starts once no ComfyUI on this PC has had anything to do for 10 seconds, whoever gave
it work. RulZ Render then asks ComfyUI to unload its models and keeps its own jobs for this PC waiting until the clip is
done; waiting jobs go before the next clip. Rented cards and other computers go on working. RulZ Render cannot stop
another program from using ComfyUI meanwhile.

RulZ Render starts the upscaler minimized when it does not run, and closes it afterwards if nobody else used it. An
upscaler you opened yourself stays open and only gives the graphics memory back (from its version 0.6.1). A render of
your own in it is never stopped: the clip waits. If you close RulZ Render, the upscale goes on and its result is fetched
at the next start.

An upscaled clip cannot be extended or upscaled again. LoRA test clips are not upscaled by the switch, and neither are clips from
the Workflows page; those can be upscaled by hand. The phone shows upscaled clips but cannot start an upscale.

</details>

<details>
<summary>Clips in the Gallery</summary>

In the Gallery a clip has a player (with sound), its settings, **Use these settings** and **Same with a new seed** (both
go back to the Video page), rating, tags and the Recycle Bin. Image Tournament, Image Grid, Edit and Test take
pictures only, so they are switched off for clips. A clip has no thumbnail file: the tile shows its first frame in a
small muted player, and shows it only once it scrolls into view. Create, Edit and Test never list the video recipes.

</details>

## Servers

RulZ Render reads the servers set up in RulZ ComfyUI Launcher, and you can add others by address. Servers on this PC
(a Windows ComfyUI or one inside WSL) are treated as sharing one pool of RAM.

RulZ Render reads model sizes, LoRA types and trigger words from the server's ComfyUI folder, when that folder is on this
PC. **Settings, Servers** sets it, and **Settings, Models** shows which recipes are ready and which files are missing. It
does not download models.

<details>
<summary>New model files, the ComfyUI folder and the Models check</summary>

**New model files.** The round arrow on the LoRA and model cards of Create, Edit and Video reads the servers' lists again,
so a file you just copied shows up without a restart. The LoRA list shows the newest first (by when the file came to this
PC) or goes by name. A server whose ComfyUI folder is not on this PC gives no dates, so its list goes by name.

**The ComfyUI folder.** RulZ Render reads some things from disk: the size of the model files (for the RAM rule), the
header of each LoRA (its family and type), the LoRAs it can send to a rented card, and the trigger words RulZ Model
Library knows. For that it needs the server's ComfyUI folder on this PC:

- A launcher profile that runs ComfyUI on Windows (RulZ ComfyUI Launcher 2.1 and later, `backend: "windows"`) gives its
  folder, for example `C:\ai\ComfyUI`.
- A launcher profile in WSL gives the WSL folder, which RulZ Render reads over `\\wsl.localhost`.
- **Settings, Servers, ComfyUI folder on this PC** sets the folder by hand for any server on this PC (127.0.0.1,
  localhost or ::1), the launcher's or one you added. It wins over the launcher's profile, so a profile that still names
  a WSL that is gone can be put right here. RulZ Render checks that the folder exists and has a `models` folder inside,
  and tells you plainly when it does not.

A server with no folder (another computer) has nothing RulZ Render can read from disk: sizes, LoRA headers and trigger
words stay "unknown", and the RAM rule uses the recipe's own figure. An unreadable folder (a drive that is missing,
a file in use, a WSL that does not answer) is also "unknown", never a missing model. A PC with no WSL profile never
starts `wsl.exe`.

**Settings, Models** checks every recipe on every one of your own servers that answers (only read-only requests to
ComfyUI) and shows which are ready. For a model file that is missing it shows the folder and name, the recipes that need
it, and, for the files RulZ Render's own list knows (the same list the rental downloads from), the size and a link to
the file's page on Hugging Face, with a note when it is gated (a licence click on Hugging Face first).

It adds up the size of what is missing. For a server with a Windows folder, **Open models folder** opens it in Explorer.
RulZ Render does not download models. A rented card is handled on the Rental page and not listed here.

</details>

## Rental: a card on vast.ai

The **Rental** page rents one GPU machine on [vast.ai](https://vast.ai) with your own account, sets ComfyUI up on it
and uses it as one more card. It costs real money per hour, so RulZ Render asks before it rents and shows what it costs the
whole time.

**Once:** RulZ Render takes the vast.ai API key this PC already has for vast.ai's own command line program, or you paste one
on the Rental page (create it on vast.ai under Keys). RulZ Render uses the SSH key of
this PC and offers to add it to your account. Some models need a Hugging Face token. Both are kept encrypted by
Windows and are never sent to the rental.

**Renting**

1. Pick the models the rental should download, and the most it may cost: hours and dollars (4 hours and $5 unless you
   change them). The dollars are RulZ Render's own estimate of rent, disk and download.
2. Pick an offer. The list starts with the lowest cost of the **first hour**, the download of the models included,
   because some cheap cards charge more for the download than for the hours. Machines on the ignored list shared by the
   RulZ apps are never offered; favorites are marked.
3. Confirm the price. RulZ Render installs ComfyUI and the node packs, downloads the models and checks every file.

When it is ready, choose it as the card on the Create, Edit, Video or Test page. Only jobs you send to it run on it:
**Both** still means your own cards, and a job never moves from the rental to a card of this PC or back. LoRAs a job
needs are uploaded from this PC. Your own imported workflows do not run on a rental.

**How it ends**

- When its work is done, RulZ Render asks: **Destroy**, **Stop** or **Keep 1 more hour**. A rental that never got any work
  asks after 15 minutes. With no answer for 30 minutes it is destroyed if all its results are on this PC and checked,
  and stopped if not.
- A Windows notification says when the rental is ready, when its setup failed (it still costs money), when the 30 minutes
  start and what happens after them, when it stopped and when vast.ai no longer has it. Each is shown once, also over a
  restart; clicking one opens the Rental page. **Settings > Notifications** has the switch and a **Test** button.
- At its limit the rental stops itself, also when RulZ Render or this PC is off. A job still running then is lost. RulZ Render
  sends no new jobs in the last two minutes.
- **Stopped** costs less but not nothing: vast.ai charges for the disk until you destroy the rental, and your prompts
  and LoRAs stay on it. A stopped rental can be started again if its card is still free.
- If the connection is lost, the rental goes on and RulZ Render fetches the results when it is back. The same goes for
  closing RulZ Render, as long as the rental still runs when you open it again.

A rental cannot be seen or used from the phone.

## Send to: a LoRA from RulZ AI Trainer

RulZ AI Trainer can hand over a LoRA it has copied to ComfyUI: its **Send to** button asks the RulZ AI Tools Suite
launcher, which asks you and then opens RulZ Render. RulZ Render opens the Create page, reads the chosen server's LoRA list again
(not the cached one) and adds the LoRA to the LoRA list by its exact name. Nothing else of the recipe changes, and nothing
is rendered or queued.

- If ComfyUI does not list the LoRA (another server chosen, ComfyUI offline, or it needs a restart to see new files),
  RulZ Render says so and keeps it: press **Try again** after fixing that, or dismiss the message.
- If the LoRA was trained for another model than the recipe on the page, it is added anyway, with a warning, as when you
  add it by hand.
- If a window (a dialog) is open on another page, RulZ Render does not close it: the message has an **Open in Create** button
  for when you are ready.
- Nothing is moved, copied or deleted. A phone cannot see or start any of this.

The installer ships `resources\rulz-receive.json` (`{ "version": 1, "kinds": ["lora"] }`) beside the app, which is how the
launcher knows this version of RulZ Render can receive. The launcher's shared folder is used only by an installed RulZ Render; a run
from the source (or `STUDIO_NO_SERVERS=1`) follows `RULZ_SEND_DIR` only, and the tests set it blank.

## Phone access

Version 0.7.0 adds phone access for **RulZ Render for Android**. Phone access is off by default. When you turn it on,
your phone can do these things on this PC:

- start renders on the Create and Video pages
- watch the queue and cancel jobs
- browse the gallery, rate pictures, view them and download them

Every render still runs on your own ComfyUI servers.

**Set up Tailscale first.** Install Tailscale on this PC and on the phone, and sign in to the same account on both.
RulZ Render listens only on this PC's Tailscale address, never on your home network or the internet, so only your own
devices can reach it. Tailscale encrypts the traffic.

**Pairing**

1. In RulZ Render, go to Settings, **Phone access**, and turn on **Let my phone connect**. The first time, Windows may ask
   whether RulZ Render may use your networks. Allow it.
2. In the phone app, scan the QR code. You can also tap **Add computer** and type the address, port and pairing code
   that Settings shows.
3. Connected phones are listed under the QR code, each with a **Disconnect** button.

**New pairing code** makes a new code and disconnects every paired phone, which must then pair again. The port is
7422 by default (RulZ Coding Agent uses 7420 and RulZ LLM Suite 7421), and you can change it to any port from 1024
to 65535.

The phone can start and cancel jobs and rate pictures. It cannot delete pictures, change settings or open files on this
PC.

<details>
<summary>What the phone can and cannot do</summary>

**What the phone can and cannot do.** The phone can only call the short list of things above. It can:

- list the servers, recipes and models
- queue and cancel jobs
- rate gallery items
- read pictures by their gallery id
- upload one picture, a PNG, to use as a start frame

It cannot:

- move pictures to the Recycle Bin, or change tags
- change settings or servers
- open files or folders on this PC
- run LoRA tests or the prompt helper

RulZ Render's answers to the phone contain no file path on this PC and no workflow (the original file you share from the
phone can hold the workflow ComfyUI wrote into it). Servers are sent by name and id; the
id of a server you added by hand contains its address.

</details>

While phone access is on, closing the window hides RulZ Render to the tray. **Quit** in the tray menu stops it.

<details>
<summary>How the tray works</summary>

**The tray.** While phone access is on, closing the window hides RulZ Render to the tray. Renders keep going and phones
stay connected. To get the window back, click the tray icon or choose **Open RulZ Render**. To stop RulZ Render, choose
**Quit** in the tray menu.

Quitting from the tray waits for the queue to be saved, just like closing the window does when phone access is off. The
first time RulZ Render hides, it shows a short note saying so. With phone access off, closing the window quits RulZ
Render, as before.

</details>

<details>
<summary>Limits</summary>

| What | Limit |
| --- | --- |
| Wrong pairing codes | 10 wrong codes from one address lock that address out for 10 minutes |
| Web pages | Web pages in a browser cannot connect; only the app can |
| Message size | At most 4 MiB |
| File pieces | Files travel in pieces of at most 2 MiB |
| Uploads | One upload per phone and at most 4 at once in total, each at most 64 MiB. An upload is kept in a temporary file, and is dropped after 2 minutes without a new piece or when the phone disconnects. |
| Gallery pages | At most 60 items |
| Queue list | All unfinished jobs plus the newest 100 finished ones |
| Queue updates | At most twice a second |
| Previews | The phone's 1600 px previews are made once and kept in `%APPDATA%\RulZ Studio\phone-previews\`; the newest 300 are kept |

</details>

## How jobs are shared out

- **One job at a time per server.** RulZ Render keeps at most one of its jobs waiting in each server's queue, so it can
  still choose the best server for the next one, and your own ComfyUI jobs are never pushed back by a long list.

<details>
<summary>RAM, models already loaded and which card is picked</summary>

- **RAM rule.** All servers on this PC share its memory (all WSL servers share the WSL VM's), and two servers loading
  big models at once can crash it.

  Before a job that makes a server load models, RulZ Render checks that the server's free RAM (from ComfyUI's
  `/system_stats`, so a Windows ComfyUI is measured on Windows) covers what the recipe needs plus the safety margin (12
  GiB by default), counting what other loads RulZ Render just started still need. If not, the job waits, and the Queue
  page says why.
- **Free ComfyUI's memory.** ComfyUI keeps the models of earlier jobs in RAM, so a big job (a video after Krea 2, say)
  can wait for memory that nothing else will release. While that ComfyUI is idle, the waiting job has a **Free ComfyUI's
  memory** button, on the Queue page and under the live preview.

  It asks ComfyUI, and any other idle server on the same PC, to unload its models; the job then starts by itself once
  enough RAM is free. RulZ Render does this on your own servers only after that click, or before it upscales a clip (see
  [Upscale a clip](#upscale-a-clip)), and never while a job runs or waits there.

  If it was not enough, the job says so. (A rented card, which runs nothing else, is emptied without asking.)
- **Models already loaded.** A server that just finished a RulZ Render job with the same models gets the next one first,
  but only when the server shows it ran nothing else in between.
- **Free VRAM is not a rule.** ComfyUI keeps the last models on the card and frees them only when the next job asks,
  so free VRAM is shown on the Queue page but never makes a job wait.
- **nvfp4 recipes** (Krea 2 Turbo, MiniMax H3 Image) prefer an RTX 50 card; after that, the server measured faster
  for that recipe, then the one with fewer jobs. **Video recipes** are stricter: only an RTX 50 card, never another.

</details>

- **Notification.** When the render queue runs empty after at least a minute of work (not when you only cancelled), the RulZ
  AI Tools Suite launcher shows one notification for the whole queue.

## Where things are kept

- Settings, the job list, tests (`tests.json`), prompt sets (`prompt-sets.json`), looks (`looks.json`), wildcard lists (`wildcards.json`) and RulZ Render's trigger-word list:
  `%APPDATA%\RulZ Studio\` (this folder kept its old name from before version 0.15.0, so that your settings are found again). A damaged entry in the test, prompt-set, look or wildcard file is kept in a `.bad` file next to it.
- The rental: `rental.json` in the same folder (no keys in it); your vast.ai key and Hugging Face token are stored encrypted
  by Windows.
- Likeness: people in `likeness-people.json` (names and photo paths, no photos) and the scores of each test in
  `likeness\<test>.json`, in the same folder. Removing a test removes its scores; the numbers stay on the saved grid.
- Pictures: the library folder (default: `RulZ Render` in your Pictures folder; a library folder named `RulZ Studio` that already exists stays, and is used again if the settings file is lost), in `Library\<date>\`, each with a
  `.json` file holding every setting needed to make it again. The gallery's index can be rebuilt from those files
  (Settings, **Rebuild index**).
- ComfyUI also keeps its own copy of each picture in its output folder, under `RulZ Studio\` (this folder kept its old name too).
- Pictures and masks an edit reads: the library folder's `Inputs\` folder, one PNG (named by its content hash) plus a
  `.json` file each. Before an edit runs, RulZ Render uploads them into each server's ComfyUI **input** folder, under
  `rulz-studio\`. RulZ Render never removes them from there: clear that folder yourself when it gets big.
- Changing the library folder does not move your pictures. They stay in the old folder, and choosing it again shows them.
- When you change the library folder, RulZ Render **copies** (never moves) the `Inputs\` folder to the new one in the
  background. The copy resumes after a restart, and quitting waits up to 5 seconds for it. If the old folder is gone
  or unreadable (an unplugged drive), its inputs are not copied, and a job that needs one fails with "The picture to
  edit is gone from RulZ Render's input folder": open the picture on the Edit page again.

## Restarts

Jobs are saved before and after each one is sent. After a restart, or if RulZ Render was closed mid-batch, it finds
finished pictures on the servers and files them, resends jobs a server never received, and carries on with the rest.

## Development

```
npm install
npm run dev        # app with hot reload
npm test           # vitest
npm run typecheck
npm run build      # electron-vite build
npm run build:win  # Windows installer
```

`STUDIO_NO_SERVERS=1` starts the app without contacting any server. In a run from source, `STUDIO_TRAINER_DIR`,
`STUDIO_TRAINER_PYTHON` and `STUDIO_TRAINER_MODELS` point the likeness scores at another RulZ AI Trainer. What the two
apps say to each other is in RulZ AI Trainer's `docs/score-contract.md`. `STUDIO_UPSCALER_APP` (a program, or the source
folder of RulZ Video Upscaler) and `STUDIO_UPSCALER_DATA` (its data folder) do the same for the upscaler, whose side is in
its `docs/commands.md`.
