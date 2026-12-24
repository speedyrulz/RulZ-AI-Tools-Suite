# RulZ Music Trainer

Trains LoRAs for local music models from a folder of songs, with a guided WebUI. It renders sample songs while it
trains, with a player for each, and exports LoRAs that load in ComfyUI.

It trains **ACE-Step 1.5** (songs with lyrics) and **Stable Audio 3** (instrumental music and sound effects) on
your GPU or on GPUs rented from vast.ai.

<details>
<summary>Everything it does</summary>

It trains ACE-Step 1.5 (2B and XL, MIT weights) with LoRA, LoKr or DoRA, and Stable Audio 3 (Small music,
Small sound effects and Medium) with LoRA or DoRA, or fully fine-tunes either one. It writes the lyrics, captions, BPM and key a dataset is
missing, splits songs into vocal and instrumental stems, finds near-duplicate songs, scores probe songs while it
trains, lets you compare checkpoints by ear (blind if you like) and races settings against each other. It trains on
this PC's GPU or on GPUs rented from vast.ai, with a Fleet tab that queues runs and races over several of them, and
a run on vast.ai can render its sample and probe songs on this PC's GPUs while the rented GPU keeps training. It can
send you a text message when work ends, watch numbers on rented GPUs, keep track of what vast.ai costs, and put this
PC to sleep or shut it down once all work is done. It also trains [YuE2](#yue2-0200) and [HeartMuLa](#heartmula-0210),
so far checked on tiny test models only. MiniMax-Music3 is planned.

</details>

![The Monitor: progress, loss chart and a player for every sample](https://raw.githubusercontent.com/speedyrulz/RulZ-AI-Tools-Suite/main/catalog/music-trainer/screenshots/01-monitor.png)

## What you need

Windows or Linux, Python 3.10 to 3.12 and an NVIDIA GPU (16 GB is plenty for ACE-Step 1.5 2B), plus room for the model download and songs you have the rights to.

<details>
<summary>More details</summary>

- Windows or Linux, Python 3.10 to 3.12 and an NVIDIA GPU. A 16 GB card has room for ACE-Step 1.5 2B: on an
  RTX 5090, whole songs of 3 to 4 minutes trained in about 5 GB and 30 second crops in about 6.5 GB.
- About 4 GB for setup (CUDA PyTorch and libraries), plus the model the first run downloads into the Hugging Face
  cache: about 11 GB for ACE-Step 1.5, 3.5 GB for Stable Audio 3 Small, 10.5 GB for Medium.
- Songs you have the rights to train on: your own work, music licensed to you for this, or public-domain recordings.

</details>

## Getting started

Install it from the launcher, pick your song folder in the Wizard, let **Prepare** fill in what's missing, then press **Start** and listen on the Monitor.

<details>
<summary>Show the steps</summary>

1. Install it from the launcher, under **Training**, and launch it. An icon appears in the system tray (notification area) and the WebUI opens in your
   browser at `http://localhost:7880` (RulZ AI Trainer uses 7870, so both can run at once).
2. **Wizard:** choose your song folder. It counts the songs and their lyrics and captions, reads your GPU, and fills
   in the Train page with starting settings.
3. **Dataset:** press **Prepare missing only** to have lyrics, captions, BPM and key written for the songs that lack
   them (see below). Open a song to hear it, correct its caption and lyrics (**Save** writes them next to the song), and
   say where the music comes from under **Rights**. The rights are written into every LoRA trained on that folder.
4. **Train:** check the settings and press **Start training**.
5. **Monitor:** follow the loss and listen to the samples as they arrive. **Stop** ends early after saving a
   checkpoint and exporting the LoRA.

Right-click the tray icon for **Open in browser**, **Open log** and **Quit**. **Quit** asks first while a job is running, because it ends that job. The log is `logs\webui.log`. To run the WebUI in a console window as before, turn on **Show console window** in the launcher or start it with `run_webui.bat --console`.

The WebUI has eight tabs: **Wizard**, **Dataset**, **Train**, **Monitor**, **Compare**, **Rent GPUs**, **Fleet** and
**Settings**. Rent GPUs and Fleet are the vast.ai tabs; they are hidden when the WebUI runs on a vast.ai
instance itself. **Settings** holds the look (dark or light), the output folder,
a default dataset folder, the Hugging Face cache folder, the host and port (read only; set them with `--host` and
`--port` when starting the WebUI, or give the port as the first argument of `run_webui.bat`) and the notification channels. The
Stable Audio 3 licence is accepted in a dialog the first time you pick Stable Audio 3 on the Train page. The Wizard
only offers the **Style LoRA** goal; Voice, Instrument and Remix LoRA say "Coming later". The app keeps its own state
in `.webui_settings.json`, `.webui_notify.json`, `.webui_job.json`, `.webui_form.json` and `.webui_presets.json` in its
folder (`RULZMUSIC_APP_DIR` moves it).

</details>

## The song folder

One audio file per song, with a caption file and a lyrics file next to it. The app can write the missing ones for you.

<details>
<summary>More details</summary>

One audio file per song (WAV, FLAC, MP3, OGG, M4A, AAC or Opus), with ACE-Step's sidecar files next to it:

| File | What it holds |
| --- | --- |
| `song.caption.txt` | A description of the sound: genre, instruments, mood, tempo |
| `song.lyrics.txt` | The lyrics with section tags such as `[Verse]` and `[Chorus]`; `[Instrumental]` or an empty file for none |
| `song.json` | Optional: caption, bpm, keyscale, time signature, language, a custom tag |

Subfolders are scanned too, and `song.lyrics` is read when `song.lyrics.txt` is missing. A caption file that is not empty,
or any lyrics file (even an empty one), wins over the same field in `song.json`. Files and folders whose names start with a dot are skipped. The encoded copy of the songs is kept in `.rulz_cache`
inside the folder and is made again when a song or its sidecars change.

</details>

## Preparing a dataset

The **Prepare** card fills in what each song is missing: lyrics, language, a caption, BPM and key.

<details>
<summary>More details</summary>

The **Prepare** card on the Dataset page fills in what each song is missing:

- **Lyrics** with section tags, from ACE-Step's own transcriber (the default) or Whisper large-v3. With the lrclib
  switch on, published lyrics from lrclib.net are used when they match the transcript; it is off by default because
  it sends each song's artist and title to that public service.
- **Language** from the transcriber, a **caption** from ACE-Step's captioner, **BPM** from a beat tracker (Beat This),
  the **key** from the song's harmony, and the **duration**.

**Prepare all** does every song again (a field you dismissed stays dismissed while the song's audio is unchanged), **Prepare missing only** just the gaps, and **Prepare this song** one opened
song; **Stop** ends the job. **Save rights** stores where the music comes from (Own work, Licensed, Public domain or
Other). The **Encode** card turns the songs into the training cache (with a size estimate) before a run.

Your own text is never replaced: where a song already has a caption, lyrics or a JSON value, the prepared text waits
next to yours with **Accept** and **Dismiss**. Text from a model is marked **Read through** until you save the song or
press **Looks right**.

The models download the first time (the transcriber and the captioner about 22 GB each, Whisper about 3 GB) and load
one at a time; cards under 24 GB load them in 4 bit (about 10 GB in use). Preparation and training share the GPU, so
the WebUI runs one job at a time.

On 20 English benchmark songs, ACE-Step's transcriber missed 26.3% of the words and Whisper large-v3 28.4%, so ACE-Step
is the default; it also writes the section tags and the language itself. Whisper is about four times faster.

</details>

### Stems, duplicates and loudness

Optional extras, all off by default: split songs into vocal and instrumental tracks, and find songs that are near-copies of each other.

<details>
<summary>More details</summary>

Three more Prepare options, all off by default:

- **Stems (vocals and instrumental):** HTDemucs (Meta's Demucs v4, MIT) writes a vocal and an instrumental stem of each
  song into `.rulz_stems` inside the folder (about 340 MB of models the first time; about 7 s a song on an RTX 5090).
  An opened song shows a player for each stem, and training can use the instrumental stems.
- **Lyrics from the vocal stem:** on the benchmark it did not help (26.1% of words missed against 26.3% from the whole
  song), so it stays off.
- **Find duplicates:** compares every song with every other one using LAION's CLAP music-and-speech model (about
  780 MB) and lists pairs that sound almost the same under **Possible duplicates**, with two players and **Not the
  same song**. Nothing is deleted. On the 20 benchmark songs it found all 80 altered copies (re-encoded, cut, quieter
  or an excerpt) and flagged 1 of 270 comparisons of different songs.

</details>

### Bulk edit and trigger word (0.28.0)

Change the captions of many songs at once, or give the whole dataset a trigger word, with a preview and an undo.

<details>
<summary>More details</summary>

The **Bulk edit** card under the songs on the Dataset page has **Find and replace**, **Add to the start**, **Add to the
end** and **Remove a phrase**, for all songs or those the filter shows. **Preview** lists every change and writes nothing,
**Apply** writes them, and **Undo last bulk change** takes the last one back.

- The search text is taken literally, and lyrics are never changed. Added text is joined with a comma; Remove a phrase
  takes out whole words only, with the comma that is left over.
- The **trigger word** goes into each song's JSON file as `custom_tag` and **replaces a tag a song already has** (the
  preview shows it). Every model family puts it in front of the caption. An empty field takes it out again; while a
  song that was left out still has it, the dataset keeps it set. Songs added later do not have it yet: the card counts them
  and offers to add it.
- **Undo** puts the files back byte for byte. A song changed since then is left alone and named. If only something
  else in its JSON file changed, such as the BPM, the old tag is put back and the rest stays. It also works after a restart
  or a crash halfway.
- Songs with unsaved edits, and files that changed after the preview, are left out and named. While a job runs, Apply and
  Undo are refused.
- Only the songs whose text changed are encoded again by the next run; a trigger word changes all of them.
- The neutral probe stays without the trigger word, so it shows whether the style leaks. In prompts you type yourself, type
  the word too.

Checked so far with tests on the CPU and in a browser on Linux, not yet on Windows, on a real dataset or with a real
training.

</details>

### Exclude and trim songs (0.29.0)

Leave a song out of training, or use only a part of it. The audio files are never changed.

<details>
<summary>More details</summary>

- **Exclude** is a tick in each song's row, at each pair under **Possible duplicates** and at each song in the **Health
  check**. An excluded song is not encoded, trained on, held out or used for prompts. The last song that is left cannot
  be excluded.
- **Trim:** open a song and give a start and an end, as seconds or as minutes and seconds (1:23.5). An empty field keeps that
  end. **Fill from silence** fills them from the silence at the start and the end; **Trim silence** in the Health check does it
  in one click, and what your own trim already cuts stays cut. At least 5 s must be left.
- **The lyrics are not cut**, and the page says so: take out the lines sung in the part you cut. Lyric timings move along.
- Both are saved in the dataset folder and apply to every run that starts after that, also a queued or continued one. A
  race fixes its lists when it starts.
- Only a song whose trim changed is encoded again.
- **On vast.ai** the lists travel in the run's settings. An instance with an app version before 0.29.0 cannot read them: the
  app says so before anything is uploaded, as soon as it knows the version. The audio of an excluded song still goes up. On the
  command line, `rulz_fleet.py queue add --push FOLDER` puts the lists in too; `rulz_remote.py start --config` does not.
- Prepare, Bulk edit and the Health check still look at every song, and the style and memorization scores compare with the
  whole file of a trimmed song.

Checked so far with tests on the CPU only, not yet on Windows, on a GPU, on a real dataset or with a real training.

</details>

### Health check (0.18.0)

The **Health check** card on the Dataset page looks for songs that would train badly, on the CPU, without changing
anything: files that do not decode, very short or silent songs, clipping, long silences, very quiet files, low sample
rates, fake stereo, missing captions or lyrics, broken sidecars, and captions or lyrics shared by several songs. A
second check only reads songs that changed, and the wizard says what the last check found.

Since 0.24.11 it also flags captions and lyrics that are too long for the family chosen on the Train page: ACE-Step 1.5
reads 256 tokens of the prompt (caption, BPM, key and length) and 512 of the lyrics, Stable Audio 3 reads 256 of the
caption, and the rest is cut off. The count uses the model's tokenizer when it is already on the computer, else it is an
estimate and says so; the trigger word counts too. The trainer logs a warning when it cuts a text.

## Settings worth knowing

The settings that matter most: crop length, rank and learning rate, model variant, adapter type and base precision. The Wizard picks starting values for you.

<details>
<summary>More details</summary>

- **Crop length:** 30 seconds per step is about twice as fast as whole songs. The wizard picks 30 s on cards under
  24 GB and whole songs on bigger ones.
- **Rank 8, alpha 16, learning rate 1e-4:** ACE-Step's own starting values.
- **Batch size is always 1** (ACE-Step's model does not mask padding); use **Gradient accumulation** for a larger
  effective batch.
- **Samples:** a set at the start (the model before training), every N steps and at the end.
- **Variant:** train on **base** (recommended) or **sft**, of the 2B model or of **XL** (about 4B parameters, a 20 GB
  download). Turbo is for fast generation, not for training.
- **Adapter:** **LoRA** or **LoKr**, with **DoRA** optional on either. All load in ComfyUI; the PEFT folder is written
  for plain LoRA only. A LoKr wants a higher learning rate: start around 1e-3 (measured on 2B: 1e-4 barely changed
  the output, 1e-2 drifted away from the training songs).
- **Base weights:** **bf16**, or **int8** (about half the memory). XL with int8 trained, with probes, inside a 15 GB
  limit on a rented RTX 5090, so it is meant for 16 GB cards; the wizard suggests it for XL under 24 GB.
- **Train on:** full songs, or **Instrumental stems** for an instrumental LoRA (run Prepare with Stems first).
- **Loudness target (LUFS):** empty leaves the songs as they are; a value such as -14 brings each song to that loudness
  before encoding. The files are not changed.
- **Other Train page settings:** **Scheduler** (`constant`, `cosine` or `linear`), **Warm-up steps**, **Caption dropout**,
  **Seed**, **Save every (steps)** (0 turns off the regular saves; a checkpoint is still saved at the end, at each probe set
  of an adapter run with probes (not a full fine-tune), and when you stop the run) and a **Gradient checkpointing** switch. **Add prompt**
  adds your own sample prompts (a name of up to 64 letters, digits, dots, dashes or underscores that starts with a letter or digit, a caption and
  lyrics); with **Probes and scores** on
  they are probed and scored too, otherwise they render as plain samples. **Config (read-only)** shows the YAML the run will use.
- **Weight average (EMA decay, 0.19.0):** 0 (off) trains as before. A value such as 0.999 keeps a running average of
  the adapter weights; the samples, probes, checkpoints and the final export use the average, which is often smoother
  than the last step's weights. LoRA and LoKr only, not a full fine-tune. Not yet measured on real songs.
- **Run on:** the **This PC** / **vast.ai** switch at the bottom of the Wizard and Train page. With **vast.ai** chosen, the
  Wizard's **Create run** becomes **Send to vast.ai**; on the Train page **Start training** becomes **Send to
  vast.ai** and **Add to the fleet queue** appears.

</details>

### Section crops (0.19.0)

With 30 s crops, each crop is normally paired with the lyrics of the whole song, so the model hears a chorus while
reading lyrics that start with the first verse. **Section crops** (ACE-Step 1.5, off by default) pairs each crop with
the lines sung in it:

1. Tick **Time lyric lines** on the Prepare card. Whisper transcribes each song with timestamps and the song's own
   lyrics are matched to it line by line (the lyrics are not changed). A song whose transcript matches fewer than half
   of its lines gets no timings. They are made again when the lyrics or the song change, and a run on vast.ai takes
   them along.
2. Turn on **Section crops** on the Train page. Each crop then starts at a section (`[Verse]`, `[Chorus]` and so on)
   with that section's lyrics. Songs without timings, and songs no longer than one crop, train as before.

Turning it on or off encodes the songs again. Whether it trains better LoRAs has not been measured yet.

## Continue a run (0.25.0)

Finish a run that was stopped or crashed, or train a finished one further, with **Continue** on the Monitor.

<details>
<summary>More details</summary>

**Continue** shows for a run on this PC that is not running and saved a checkpoint. It always makes a new run folder
(`my-style` becomes `my-style-2`) and never writes to the old one.

- **Finish it** (for a run that ended early) trains to the original number of steps with the same settings. With the same
  songs, the result is what the run would have given without the stop.
- **Train more** takes a new total number of steps (50% more is filled in) and, if you like, an older checkpoint, another
  learning rate or the constant schedule.
- **The learning rate can go up again:** a `cosine` or `linear` schedule covers the new total. A finished cosine run of
  1,000 steps with 50 warm-up steps starts again at about 27% of its rate when extended to 1,500 steps. The dialog shows
  the rate it starts at. To train on gently, choose **Constant** and a low rate.
- **After a crash** it goes on from the last saved checkpoint; the steps after that are trained again.
- **The songs are read as they are now**, and the old run's held-out songs stay held out. If your Held out ticks would now
  put one of them into training, the dialog says so and does not start.
- **A full fine-tune** trains on from its saved delta file: you give the steps to add, and it starts a new schedule with a
  fresh optimizer (not an exact resume).
- A run of a race can be continued by itself; the race is not extended. Runs trained on vast.ai cannot be continued on
  this PC, and neither can a run whose dataset folder is gone.

Checked so far with tests on a tiny model on the CPU only, not yet with a real model, on a GPU or on Windows.

</details>

## Run queue (0.26.0)

Let several runs train one after another on this PC, with **Add to the queue** on the Train page.

<details>
<summary>More details</summary>

You can add runs while something else is running. The app has to stay open; the browser can be closed.

- **The settings are fixed when you add a run**; the dataset is read when it starts. A name that is taken gets a number
  (`my-style-2`), so no run is overwritten.
- **Prepare the dataset first** fills in what is missing before the run, with the choices on the Dataset page's Prepare
  card. **The text it writes is trained on before you have read it.** If songs could not be prepared, the run is marked
  failed and names them, unless you ticked **Train anyway when songs could not be prepared**. Songs that were added while
  a prepared run waited are prepared before it starts.
- **The Run queue card on the Monitor** shows each run and why the queue waits, with buttons to move, remove, **Pause** and
  **Resume**, and **Stop** on a run that is being prepared.
- **It waits for the GPU:** for any other job of the app, and while Render on this PC has a model loaded. With **Also
  start while Render on this PC works on another GPU** ticked, only a render on the GPU that trains is waited for, or on one that
  cannot be told apart from it.
- **A failed run is marked and the next one starts.** **Stop** on a queued run pauses the queue, and so does a restart of
  the app: press **Resume** to go on. A run that was training when the app closed is never started a second time.
- **When all work is done** waits until the queue is empty; a paused queue does not hold it back. Windows is kept from going
  to sleep by itself while a queued run or preparation works.
- Races cannot be queued, and runs do not train side by side on several GPUs.

Checked so far with tests and stand-in jobs on the CPU only, not yet with a real training, on a GPU or on Windows.

</details>

## Reuse settings (0.27.0)

The Train page reopens as you left it, and **Settings from** at the top loads the settings of a past run or a saved
preset.

<details>
<summary>More details</summary>

- **Nothing is replaced until you press Load** (or **Use these settings** on a run's Monitor page).
- **A past run** gets a new name (`my-style` becomes `my-style-2`), the output folder on the page stays, and the dataset
  folder is the run's when it is still on this computer. Runs trained on vast.ai can be loaded too.
- **A preset** (**Save as preset**) holds no run name, dataset or output folder, so it works on any dataset.
- **A note says what was loaded** and lists every setting of the run that could not be carried over, with the value the
  run used and the value the page will use now. Read it before you start.
- **A run's timestep mode** is loaded too. When it is not the default, a line in the Model card says so, with **Use the
  default** to set it back.
- **Never loaded, and not there after a restart:** the Race group, a fine-tune's delta, a checkpoint to resume from, a
  fixed list of held-out songs, the rights of the songs (read from the dataset folder) and a licence acceptance. A YuE2
  form asks again before it can be trained, queued, sent or encoded, and Stable Audio 3 needs its licence accepted on
  this computer as always.

Checked so far with tests on the CPU only, not yet on a GPU or on Windows.

</details>

## Probes and scores

While it trains, the app renders a fixed set of test songs and scores them, so you can see whether the LoRA is learning your style.

<details>
<summary>More details</summary>

With **Probes and scores** on (the default), every sample step renders a fixed set of probe songs at 4 seeds and
scores them: the first training song's caption with and without vocals, a neutral caption, and each held-out song's
own caption and lyrics. One song in eight is held out of training automatically (6 songs or more); the **Held out**
tick on the Dataset page changes the pick. Songs in a possible-duplicate pair (from the duplicate report; with no report
nothing is excluded) are never picked automatically; if the one-in-eight rule picks none, the eligible song with the
smallest hash is held out, and at least one song always stays for training. The Train page also has **Seeds**, a **Neutral caption**, a **Score device** (`auto` or `cpu`) and a tick
for each score.

Each render gets a style score (CLAP: how close it sounds to the training and held-out songs), a memorization check
(does a 10 s stretch of its melody, in any key, or its sung words match a training song), lyric accuracy (Whisper,
change since step 0) and Audiobox Aesthetics scores. The Monitor's **Scores** card shows each step's numbers with
their spread over seeds, a drift chart and the step's renders with players.

There is no automatic best checkpoint: on a rented RTX 5090, style similarity on the in-style and held-out probes moved
less with training than between seeds. The measurable sign of a LoRA learning the style was the neutral probe drifting
toward the training songs. Compare by ear on the **Compare** page: a step is worth keeping when drift rises clearly
above its spread and nothing is flagged. A probe set added about 55 s per sample step and peaked at 9.5 GB of GPU memory.

</details>

## Compare and keep

Play two test renders side by side (blind if you like), vote, and keep the checkpoint you like best.

<details>
<summary>More details</summary>

The **Compare** page plays two probe renders of the same probe and seed side by side: two steps of one run, or the same
step of two runs. One play button and seek bar drive both, **A** / **B** (or **F**) picks which one you hear, and both
play at the same loudness. **Blind mode** hides which is which until you vote (keys 1, 2, 3); the **Votes** panel
tallies blind votes per run and step.

Every scored step keeps a checkpoint (about 66 MB). **Keep this one** exports that step's LoRA next to the run as
`<run name>-chosen.safetensors`. For ACE-Step a plain LoRA also gets `<run name>-chosen_peft/` (LoKr and DoRA have only
the single file). Stable Audio 3 writes no PEFT folder: it writes the ComfyUI file, `<run name>-chosen_sa3.safetensors`,
the Notice and the licence copy, for LoRA and DoRA alike. These are the same files as the run's own export. The step's checkpoint must be on this PC: for a vast.ai run, download the
checkpoints first; for Stable Audio 3 the base model must also be in this PC's Hugging Face cache. The **Keep this
one** buttons sit in the **Votes** panel, outside blind mode.

</details>

## Knockout (0.30.0)

Find one favorite among 2 to 8 checkpoints by ear, one blind pair at a time.

<details>
<summary>More details</summary>

The **Knockout** card on the **Compare** page plays the probe renders your runs already made, so it uses no GPU.

1. Pick a run and tick its steps, or pick a race and a step, and tick its runs. Up to 8 steps spread over the run are
   ticked for you. Once you change a tick, no more are ticked for you and what is ticked stays when you pick another run,
   so entrants can come from different runs (a continued run and the one it came from, say). Step 0, the untrained model,
   cannot enter. Steps without a checkpoint on this PC are marked: they can take part, but cannot be kept until the
   checkpoint is downloaded.
2. Press **Start knockout** and vote **X is better**, **Y is better** or **Same** (keys 1, 2, 3). A match is up to three
   different probes or seeds and ends as soon as the rest cannot change it, so 8 entrants need at most 21 votes. A level
   match goes to the earlier step. At the same step, two runs of one race go by the race's order, other runs by name.
3. Names appear at the end, with every match and **Keep this one** for the winner.

While you vote, the page shows no run or step names. **Leave for now** (or closing the page) keeps the knockout, and
**Resume** goes on from the same song. Until it is finished or discarded, the **Votes** panel is hidden, because it would
say who was who. The votes also count in that panel. A song whose render file is gone is skipped.

</details>

## Try it (0.19.0)

The **Try it** page renders a run's LoRA from your own prompts without a training run: pick a run and a checkpoint,
write up to four prompts (caption and lyrics) and press **Render**. Each prompt is rendered without the LoRA first and
then at each strength, all with the same seed, so the only difference is the LoRA. **Strength sweep** fills in 0.5,
0.75, 1 and 1.25: a LoRA that sounds best below 1 was trained too hard, one that needs more than 1 too little.
It is a GPU job like training. For a full fine-tune, use one of its extracted LoRAs as a
[LoRA file](#try-a-lora-file-0310). Not yet run with real models.

**ComfyUI workflow at X** (ACE-Step 1.5 and Stable Audio 3; one button per prompt and strength) writes a workflow for
what you heard: that checkpoint, strength, prompt, seed, length, sampler steps and guidance. A checkpoint that is not the
run's final one is exported first as `<name>-step<step>.safetensors`; copy the LoRA the message names into
`ComfyUI/models/loras`. ComfyUI runs its own sampler, so the song is close, not identical, and ACE-Step's node gets the
first training song's BPM, key and time signature. Checked on the CPU only, not yet loaded into ComfyUI.

### Try a LoRA file (0.31.0)

Choose **LoRA files** at the top of the Try it page, then paste the path of a `.safetensors` file or pick one under **From
your runs**. The page says what the file is, or why it cannot be used. The model and its variant come from the file.

- **What works:** files this app made for ACE-Step 1.5 (LoRA, LoKr) and Stable Audio 3 (LoRA, DoRA), also the LoRAs
  extracted from a full fine-tune. Stable Audio 3 needs `<name>_sa3.safetensors`; choosing `<name>.safetensors` uses the
  `_sa3` file next to it.
- **Two at once:** a second file for the same model keeps one fixed strength while the first goes through the strengths
  under **Render**. The base model is rendered with neither.
- **What does not:** ACE-Step DoRA, YuE2 and HeartMuLa files (use the run's checkpoint), files from other tools, and files
  that do not fit the model completely.
- Only real safetensors files are read, checked by their contents, and nothing in a file is ever run.

The songs go to `_lora_files/tryit` in the output folder. Tested on the CPU only, with tiny stand-in models.

### Publish to Hugging Face (0.19.0)

The **Publish to Hugging Face** card at the bottom of the Try it page uploads one of a run's LoRAs to a model
repository on your Hugging Face account (signed in with `HF_TOKEN` or `hf auth login`): the LoRA, its ComfyUI
workflow, Stable Audio 3's licence files when it has them, and a model card with the base model, the settings, the
custom tag and the rights you recorded. **Preview** shows the card and the files first; nothing is uploaded before you
confirm. A new repository is private unless you turn **Private** off. Your songs, captions, lyrics and local paths are
never uploaded; sample renders only when you tick them. A run whose rights are unknown is refused. Checked with tests
only: nothing has been uploaded to Hugging Face yet.

## Races

Train the same songs 2 to 4 times with one setting changed and compare the results.

<details>
<summary>More details</summary>

The **Race** group on the Train page trains the same dataset 2 to 4 times with one setting changed (LoRA rank, learning
rate, crop length, timestep mode, steps, or the adapter: LoRA against LoKr for ACE-Step, LoRA against DoRA (rows) for Stable Audio 3, with a learning
rate per value such as
`lokr@1e-3`), one run after another, each with the same probes, seeds and held-out songs.
With rank, alpha follows it so the LoRA's strength stays the same. The Monitor follows the current run; **Stop** ends it
and cancels the rest. Compare the runs on the Compare page.

</details>

## Stable Audio 3

The second model: instrumental music and sound effects from a caption, no lyrics. Its licence is free below US$1M a year after registering.

<details>
<summary>More details</summary>

Choose **Stable Audio 3** at the top of the Train page or in the wizard. It makes instrumental music and sound effects
from a caption; lyrics are not used, so there are no lyric probes or scores.

- **Licence:** the weights are under the Stability AI Community License (free for research, non-commercial use and
  commercial use below US$1M a year after
  [registering with Stability](https://stability.ai/community-license)); the text encoder is under the Gemma Terms
  of Use. The app shows a summary with links the first time and downloads nothing until you accept. A LoRA you share
  must travel with the Notice file and licence copy the app writes next to it, and say "Powered by Stability AI".
- **Variants:** Small music and Small sound effects (about 0.6B parameters, up to 120.7 s) and Medium (about 2.3B, up
  to 380.4 s). **Adapter:** LoRA (rank 16) or DoRA.
- **Training** follows Stability's own LoRA training (its timestep sampling, 10% of steps without the caption, its
  masks, AdamW without clipping), on whole songs up to the variant's length in the example config. The WebUI starts at 30 s crops, and the Wizard picks whole songs only when the card reports 23.5 GiB or more (so 24 GB cards count).
- **Measured on a rented RTX 5090:** the model, text encoder, audio codec and training loss match Stability's code
  exactly on the real weights of all three variants. Small trained whole songs in about 2.2 GB; a Medium run on whole
  songs with probes peaked at 10.1 GB. A 16 GB card has not been tried.
- **Captions matter:** Stable Audio 3 renders from the caption alone, so songs with one shared caption give identical
  in-style and held-out probes.

</details>

## YuE2 (0.20.0)

Choose **YuE2** at the top of the Train page (the wizard offers ACE-Step 1.5 and Stable Audio 3 only). YuE2-3B makes
songs with vocals from a caption and lyrics in two stages: one expert writes the song as codec tokens, a second turns
them into 48 kHz audio. One LoRA trains both (rank 16, 60 s crops by default).

- **Licence:** the weights are under CC BY-NC 4.0: a LoRA trained on them, and the songs made with it, may not be used
  commercially. Choosing YuE2 shows this and asks you to confirm; nothing is downloaded before that. The first run
  downloads about 8 GB.
- **Training:** batch size 1, no caption dropout. Songs need captions and lyrics.
- **Exports:** `<name>.safetensors` with ComfyUI's YuE2 key names. Keep this one and Try it work as for the other
  families; **Render on this PC** does not support YuE2 yet.
- **Not checked yet:** YuE2 has only been run on a tiny model in the tests, not on the real weights, and its LoRA has
  not been loaded in ComfyUI.

## HeartMuLa (0.21.0)

Choose **HeartMuLa** at the top of the Train page. HeartMuLa-oss-3B makes songs with vocals from style tags and
lyrics, frame by frame (HeartCodec's 8 codebooks at 12.5 frames a second). One LoRA trains its backbone and its
codebook decoder (rank 16, 120 s from the start of each song by default).

- **Licence:** Apache-2.0. The first run downloads about 24.5 GB.
- **Training:** HeartMuLa published no training code, so the app trains on what its generation code reads: the
  caption as tags, the lyrics, then the song's codec tokens. Every crop starts at the song start; 10% of steps train
  without the prompt so guidance keeps working.
- **Exports:** `<name>.safetensors` and a `<name>_peft/` folder (HeartMuLa has no LoRA format of its own and ComfyUI
  has no built-in HeartMuLa nodes). Keep this one and Try it work; **Render on this PC** does not support HeartMuLa
  yet.
- **Not checked yet:** only run on a tiny model in the tests, not on the real weights.

## The LoRA

What each run saves: a `.safetensors` file for ComfyUI, plus a format for the model's own tools.

<details>
<summary>More details</summary>

Each ACE-Step run writes `<name>.safetensors`, which loads with ComfyUI's LoRA loader on ACE-Step 1.5, and
`<name>_peft/`, a PEFT adapter folder for ACE-Step's own tools. A Stable Audio 3 run writes `<name>.safetensors` for
ComfyUI, `<name>_sa3.safetensors` for Stability's own code, `<name>.NOTICE.txt` and `<name>.LICENSE.md`. In ComfyUI,
Stable Audio 3 DoRA files load exactly on the base model they were trained on and closely on the tuned models. All
record the base model, the training settings and the dataset's rights.

Since 0.18.0 every exported LoRA (the run's own, each kept checkpoint and each **Keep this one**) also gets
`<name>.workflow.json`: a ComfyUI workflow with the base model, the LoRA at strength 1 and a first prompt from your
samples or your first song. Drag it into ComfyUI; a note in it lists the model files it expects. These workflows have
not yet been run in ComfyUI itself.

</details>

## Full fine-tune

Instead of a LoRA, train the model's own weights, a window of layers at a time so it fits your card.

<details>
<summary>More details</summary>

Instead of a LoRA, the **Full fine-tune** card on the Train page (or `finetune: {enabled: true}` in a config) trains the
model's own Linear weights: the decoder's attention for ACE-Step 1.5 (bf16 or int8 base), the DiT's Linear layers for
Stable Audio 3. The weights train **a window of layers at a time**:

- **Window size** is Auto by default: the GPU memory free after the model loads, less a reserve. When everything fits
  one window nothing rotates; otherwise each window trains **Steps per window** steps (at least 25), and the next one
  comes up with a fresh optimizer while the learning-rate schedule goes on.
- Turning it on sets lr 1e-5 and Adafactor (both can be changed; 1e-5 is not yet measured for music). **Anchor** pulls
  the weights a little toward the original after each step.
- LoRA rank, LoKr, DoRA and races are switched off, and there are no checkpoint folders. A save writes
  `finetune-delta.safetensors` (the weight change, several GB) and one LoRA per **extract rank** (default 64) through
  the usual ComfyUI and official exports. A final save is named `<name>-ft-r<rank>`, an intermediate one
  `<name>-ft-step<NNNNNN>-r<rank>`; ACE-Step writes `.safetensors` plus a `_peft` folder, Stable Audio 3 the ComfyUI
  file, the `_sa3.safetensors` file, the Notice and the licence copy. **Reserve (GB)**
  sets the memory kept for activations and sample renders, **Optimizer** is Adafactor (lowest memory) or AdamW, and
  **Keep the delta file** can be switched off. To continue a run, press **Continue** on its Monitor page or pick a saved
  delta (a fresh optimizer, not an exact resume).
- **Extract a LoRA from a delta** (Train page, or `python -m rulzmusic.extract_finetune <delta> --rank 32 64`) makes
  other ranks without loading the model.
- On vast.ai the delta is its own download kind (**Fine-tune delta**, off unless chosen); the extracted LoRAs come
  with the exported LoRA.

Measured on a rented RTX 5090, 30 s clips, batch 1: ACE-Step 1.5 base (2B) trains 604M weights in one window of
6.75 GiB at about 0.45 s per step (1.2 GB delta, int8 base the same); Stable Audio 3 Small trains 459M weights in one
window of 5.1 GiB at about 0.36 s per step (0.9 GB delta). A forced 3-window run rotated on schedule, and extracted
files matched ComfyUI's key map on every layer. In one short comparison (ACE-Step 2B, 10 songs, 200 steps) the
fine-tune and a rank-64 LoRA moved the renders toward held-out songs by about as much, so do not assume either is
better. Not yet run on a GPU: ACE-Step XL and Stable Audio 3 Medium (several windows).

</details>

## Training on vast.ai

Train on a GPU rented from vast.ai: this PC keeps the songs and results, the rented GPU only trains.

<details>
<summary>More details</summary>

The app can train on a GPU rented from [vast.ai](https://vast.ai). The PC keeps the dataset, the settings and the
results; the instance only trains, reached over ssh. You need a vast.ai account with credit, its API key stored with
`vastai set api-key <key>` (the Rent GPUs page shows how), and this PC's ssh key on the account (the app offers to add
it).

- **Rent GPUs** lists offers with their price, rents from a confirmed click after reading the price again (it refuses a
  rise above 0.5%), and starts, stops or destroys this app's own instances. Instances bill while idle; a stopped one
  still bills for its disk.
- **Send to vast.ai** on the Train page or in the wizard sends one run to an instance you pick or a new rental. The
  dialog shows what goes up (the dataset with its stems; the encode cache stays here), the settings that change, what
  happens after the run (stop the instance, destroy it, or leave it running, always after every result is downloaded)
  and the cost; a safety stop on the instance tries to stop it after idle minutes (default 60, 10 to 1440; shown for Stop and
  Destroy), and if the instance cannot stop itself the app warns you to keep this PC on until the run is done.
  Pick **vast.ai** in the **This PC** / **vast.ai** switch first: that turns **Start training** into **Send to vast.ai**. A Stable Audio 3 send carries
  your licence acceptance, and the instance downloads the weights with the `HF_TOKEN` from your vast.ai account's
  environment variables.
- **A machine this PC never reaches stops itself** (0.23.0). A machine rented with stop or destroy carries a timer in
  its own start-up: when this PC does not connect within the idle minutes of the dialog (never less than 30), because
  it went off or lost its connection right after the rent, the machine stops itself and the send says so. Once the Music
  Trainer is installed there, the safety stop above takes over. The timer runs again each time such a machine is started
  later, for as long as this PC does not connect; **Keep running** switches it off for good. While the app is open and
  sees the machine, that counts as connected: one you start by hand and then leave idle keeps billing until you stop
  it. The timer never stops a machine on which a RulZ trainer is working (a run, a race, dataset preparation, Try it), and it
  never destroys one: the disk of a stopped machine still bills until you destroy it. Other work of yours there (a
  terminal, Jupyter) it cannot see: leave the app open while you do that. *Leave it running* and a rent from the Rent
  GPUs page without a run have no timer, and the dialogs say so. They also say when the timer cannot be added to your own
  vast.ai template, and when a stopped machine you start has none. On a machine RulZ AI Trainer rented, this app
  switches nothing on or off: that app's own timer stays, and knows that this PC is there while this app works on it.
- **An interrupted instance** (a lost bid or a host reboot) that comes back with no run going fails the send, which
  says what **Retry** does: before the run started it goes on from the failed step; after it, it never trains again.
  Saved checkpoints stay on the instance's disk until you destroy it (**Download files** on the Fleet tab).
- **Install:** an instance without the Music Trainer gets it after a confirm (into `/workspace/RulzMusicTrainer`, with
  its own Python environment, about 10 minutes).
- **Results:** the run shows on the Monitor and Compare pages while it trains; logs, samples and the exported LoRA
  download into `<output folder>/<run name>/`. **Stop** on the Monitor stops that run on the instance and keeps its
  export.
- **With RulZ AI Trainer on the same account:** the apps keep their state apart and never take each other's instances
  (this app's rentals are labelled `rulz-music-...`; RulZ AI Trainer 4.12.2 and newer skip them). On a RulZ AI Trainer
  instance the Music Trainer installs beside it, always leaves it running, never relabels it, and does not start a run
  while RulZ AI Trainer trains there.
- **Races on vast.ai:** Send to vast.ai with the Race group filled sends the whole race to one instance (its runs one
  after another). On the Fleet tab a race can also be split: each run on its own instance, at the same time. The
  Monitor shows the race with its runs and a **Stop the whole race** button; Compare groups its runs. A race counts as
  finished only when every run is downloaded, so an after-run stop or destroy never comes between runs.
- One send per instance at a time.
- **Spend** (Rent GPUs page): what vast.ai costs, recorded from the account reads the page already makes (billed
  charges at most every 15 minutes, Refresh at most once a minute). Today, 7 and 30 days for the whole account; tables
  per instance and per run for this app's own rentals only (an instance shared with RulZ AI Trainer is listed once and
  marked). A **daily budget** and a **credit alert** send a notification; both are about the whole account. Nothing
  is recorded while the WebUI is closed.
- **Models from a Hugging Face bucket:** a template made with `MODEL_BUCKET=<namespace/name>` syncs that bucket into
  `/workspace/RulzMusicTrainer/models/bucket` in the background on first boot. A private bucket needs `HF_TOKEN` in
  the account's environment variables. A run uses the files only when its model folders point there, and such a run
  keeps its sample and probe sets on the instance.
- **Checked on rented RTX 5090s:** in 0.8 on one set up by RulZ AI Trainer's template (the install beside RulZ AI
  Trainer, an ACE-Step run, an instrumental-stems run stopped from the Monitor, a Stable Audio 3 Small run); in 0.9 on
  two from this app's own template (first boot, the Fleet tab, a split race, a whole race, Stop the whole race, a run
  report, Remove into the Recycle Bin). Not yet tried: renting from the app, the after-run stop or destroy, and Update
  and Reboot from the Fleet tab.

</details>

### Favorite and ignored machines (0.13.0)

Mark a vast.ai machine as a favorite or ignore it. The lists are shared with every RulZ app that rents on vast.ai.

- **Favorite:** the star on an offer lists that machine first in later searches. **Ignore** hides it from every later search. Both take an optional note.
- **Show hidden machines:** "N ignored · Show" brings the hidden ones back, with **Un-ignore** on each. A machine you ignored after searching is refused at **Rent**.
- **Machines you already rent:** **Your instances** has **Favorite** and **Ignore this machine**. They only change the list; the instance keeps running.
- **What is marked:** the machine (vast.ai's machine id), not the single offer. A machine is on one list only.
- **See and edit the lists:** the **vast.ai machines** card lists both.
- **Shared file:** the lists live in `%APPDATA%\RulZ AI Tools Suite\vast-machines.json` (on Linux
  `$XDG_CONFIG_HOME/rulz-ai-tools-suite/vast-machines.json`, or `~/.config/...` when that is not set;
  `RULZ_VAST_MACHINES_FILE` replaces the whole path). If the file cannot be read, nothing is hidden or listed first, and the app says so.

### The Fleet tab

All your rented instances in one place, with a queue that hands out runs and races to them.

<details>
<summary>More details</summary>

- **Instances:** every instance with this app, found from your account or joined by a send, with its GPU, price, disk,
  version and run (step, loss, latest scores). **Open WebUI** (through vast.ai's portal), **Update and restart its
  WebUI** and **Reboot** each ask first; on a RulZ AI Trainer instance Reboot and Open WebUI are not offered.
- **Fleet queue:** **Add a run** from the Train page's settings, a past run or a settings file; it is planned like a
  send (instance paths, rights and held-out songs, the Stable Audio 3 licence) and goes to the first idle instance, or
  a race goes whole to one instance or split over them. Waiting runs can be moved, removed, paused or cleared.
- **Past runs:** cost, state and last scores; **Download files**, **Open folder**, **Run report**, **Compare**,
  **Forget this run** and **Remove and delete files** (to the Recycle Bin, only from the output folder, never on a
  network drive; nothing on the instance is touched).
- **Automatic downloads** per kind (logs, samples, exported LoRA, checkpoints), also per run.
- **Watches and events:** an event when a number crosses a value: loss, step, peak VRAM, the last probe set's style
  drift, held-out similarity, lyric WER change, audio quality (PQ) or memorization flags, or free disk and GPU
  temperature, use or memory; optionally for a job name pattern or one instance, once per run or every time. A score
  not produced yet never fires. Lists the watches and the last 20 events. Watches fire only while this WebUI or the
  Fleet daemon looks at the fleet.
- **Other controls:** **Find instances**, **Look now**, **Open downloads folder**, **Pause queue**, **Clear queue** and
  **Stop the run** (stops the run, not the instance). Downloads follow a rule per kind (Logs and settings, Samples,
  Exported LoRA, Checkpoints, Fine-tune delta): **Never**, **When the run ends** or **While it runs**. Watches can
  also use the average loss, the total steps and the estimated seconds left.
- The tab never rents, starts, stops or destroys an instance.

</details>

### Run report

A picture and a PDF that sum up a finished run: settings, loss, scores and spectrograms.

<details>
<summary>More details</summary>

**Run report** on the Fleet tab, or `python -m rulzmusic.runreport <run folder>`, writes a picture and a PDF into the
run's `report/` folder: the settings that differ from the defaults, the loss, the probe scores, spectrograms, the
exports and the rights note; the PDF adds every score per probe and seed, the dataset and its captions, the held-out
songs and the log's warnings. A race's report puts its runs side by side without picking a winner.

</details>

### Render on this PC

Lets your own GPUs render the sample and test songs of a run on vast.ai, so the rented GPU keeps training.

<details>
<summary>More details</summary>

Sample songs and likeness probes take the rented GPU away from training while they render. **Render on this PC**, on
each instance's card on the Fleet tab, hands those sets to this PC's GPUs instead, so the instance keeps training.

- Pick one or several GPUs (remembered by UUID) and turn the switch on; that is what lets the helper use them, until
  you turn it off or close the WebUI. Several GPUs split each set between them.
- The helper downloads the same model into this PC's Hugging Face cache the first time and checks itself against the
  instance's step-0 songs before the instance sends anything: the typical song must sound within 0.02 of the
  instance's (CLAP distance) and the furthest within 0.08. Two different cards never render exactly alike (an RTX
  5060 Ti and an RTX 5090 measured 0.001 to 0.020 apart, against 0.18 for a different seed). This PC and the
  instance must run the same version: update the instance from the Fleet tab after updating the app.
- A set goes to this PC only if this PC renders it before the next one is due. An RTX 5060 Ti needs about 3 minutes
  for the default probe set, so it helps when probe sets come every 400 steps or more; with sets closer together the
  instance keeps rendering them itself.
- The instance always renders the first and the last set itself. A late or wrong answer is taken back and rendered
  on the instance from the same weights; after two misses the instance renders every set itself. Nothing the helper
  does can stop or slow down training.
- Runs on their own model files (`dit_dir`, `vae_dir`, `text_encoder_dir`, `model_dir`) and runs with
  `remote_render: off`, and full fine-tune runs, keep every set on the instance. Each score row says where its song was rendered.
- Checked on a rented RTX 5090 with the helper on the instance's own GPU (probe sets handed over and back in about 44 s
  each while training went on). On a Windows PC with an RTX 5060 Ti the switch, GPU picker, helper, model download and
  self-check work; a set actually rendered there, and several GPUs at once, are not yet checked. Songs rendered on
  this PC can score slightly differently in style similarity (up to 0.0075), which can show in the style drift of
  those sets.

</details>

## Notifications and the end of the work

Get a text message when runs finish or fail, and let the PC sleep or shut down when all the work is done.

<details>
<summary>More details</summary>

**Notifications** (Settings, only from a browser on this computer) send short text messages to ntfy, a Discord
webhook or a JSON webhook: runs on this PC finished, failed or stopped (one message per race), everything finished, a
power countdown started, vast.ai runs done, failed or lost, an instance down, a watch that fired, a send that needs
you, the daily budget and the credit alert. Each channel has a **Type** (ntfy, Discord webhook or Generic JSON webhook), a **URL** (starting `http://` or
`https://`), an **Enabled** switch and tick boxes for the events, grouped as This PC, Fleet and Spend; use **Add
channel**, **Send a test**, **Remove** and **Update channels**. A new channel starts with the main events ticked
(finished, failed, all done, countdown, vast.ai run done or lost, watch, budget, credit low). Channel URLs are private: shown only by their last 4 characters and never
logged. Messages carry run names, steps and instance numbers, never folder paths.

**When all work is done** (Monitor, only from a browser on this computer) puts this PC to sleep, hibernates it, shuts
it down or runs your command once nothing is left: no run, race, encode, preparation, Try it render or Compare export here, no vast.ai run training
or waiting in the Fleet queue, no run waiting in this PC's run queue (unless it is paused), no send or instance stop or destroy in progress, no download running or due, and Render
on this PC idle. Anything it cannot read counts as not done. Arm it while work runs; when all is done it checks that it
stays done for 90 seconds, then counts down 60 seconds with **Cancel**. New work pauses it (it stays armed); a sleep of
the PC restarts the countdown. It acts once, then goes back to Do nothing. Rented instances are not stopped by it: the
card and the messages say how many are still rented and their cost per hour. `RULZMUSIC_POWER_DRY_RUN=1` only logs
what it would do.

Checked with tests and in a browser on a test copy (dry run, a real account read for Spend). Not yet checked: a message
to a real ntfy topic, a watch firing on a real run, an actual sleep or shutdown, a bucket sync on a real instance.

</details>

## Command line

The WebUI starts the same trainer you can run yourself, in the app's folder with its `venv`:

```bat
python -m rulzmusic.train configs/acestep15-example.yaml
python -m rulzmusic.train my-run.yaml --encode-only
python -m rulzmusic.prepare <song folder>
python -m rulzmusic.extract_finetune <delta> --rank 32 64
python -m rulzmusic.runreport <run folder>
```

More options: `python -m rulzmusic.train <config> --check` only checks the config and prints one JSON line (nothing is
created); `--job-dir <folder>` makes the run report to a run folder, as the WebUI does. `python -m rulzmusic.export_checkpoint
<run folder> --step <n> [--name <name>]` exports one checkpoint's LoRA, `python -m rulzmusic.race <race folder>` runs a
written race, `python -m rulzmusic.runreport <folder> --pdf` (or `--png`) writes one format only, and
`python -m rulzmusic.extract_finetune` also takes `--out`, `--config` and `--name`. `python webui.py --open` opens the
browser; a `--host` that is not this PC prints a warning, since anyone who can reach the port can start runs.

`configs/acestep15-example.yaml` lists the settings; `configs/stableaudio3-example.yaml` does the same for Stable Audio 3
(it downloads nothing until you set `license_accepted: true` after accepting both licences). The `*-finetune-example.yaml`
files are the same runs as full fine-tunes.

## Recent versions

- **0.31.0:** **Try any LoRA file.** The Try it page also renders with a LoRA file this app made, not only with a run's
  checkpoint, and can combine two files, with one strength changing and the other fixed. It works for ACE-Step 1.5 (LoRA,
  LoKr) and Stable Audio 3 (LoRA, DoRA), also with LoRAs extracted from a full fine-tune. See
  [Try a LoRA file](#try-a-lora-file-0310).
  - Tested on the CPU only, with tiny stand-in models, not yet with real models, on a GPU or on Windows.
- **0.30.0:** **Blind knockout.** A **Knockout** card on the Compare page: tick 2 to 8 checkpoints or race runs, vote on
  one blind pair at a time, and see the names only at the end, with **Keep this one** for the winner. You can leave and
  resume. See [Knockout](#knockout-0300).
  - Tested on the CPU only, with test tones in a browser on Linux, not yet on Windows or with the renders of a real run.
- **0.29.0:** **Exclude and trim songs.** Tick **Exclude** on the Dataset page to leave a song out, also right at a possible
  duplicate or a health check finding, or give a song a start and an end so only that part is used; a button fills them from
  the silence. The files are not changed, and only a song whose trim changed is encoded again. It applies to runs, races, the
  run queue, Continue and vast.ai (the instance needs 0.29.0 too).
  See [Exclude and trim songs](#exclude-and-trim-songs-0290).
  - Tested on the CPU only, not yet on Windows, on a GPU, on a real dataset or with a real training.
- **0.28.0:** **Bulk caption editing and a trigger word.** The **Bulk edit** card on the Dataset page finds and replaces, adds
  or removes text in many captions at once, and sets one trigger word for all songs (in place of a tag they already have).
  Every change shows in a preview first and the last one can be undone. Only songs whose text changed are encoded again.
  See [Bulk edit and trigger word](#bulk-edit-and-trigger-word-0280).
  - Tested on the CPU only, not yet on Windows, on a real dataset or with a real training.
- **0.27.0:** **Reuse settings.** The Train page reopens as you left it. **Settings from** loads a past run's settings or a
  saved preset, and **Use these settings** on the Monitor does the same for a run. A note lists whatever could not be
  carried over. See [Reuse settings](#reuse-settings-0270).
  - Tested on the CPU only, not yet on a GPU or on Windows.
- **0.26.0:** **A run queue for this PC.** **Add to the queue** on the Train page lets runs train one after another, each
  with an optional **Prepare the dataset first**. The Monitor shows the queue, why it waits, and buttons to move, remove,
  pause and resume. A failed run is marked and the next one starts. See [Run queue](#run-queue-0260).
  - **When all work is done** also waits for the queue, and Windows is kept awake while a queued run works.
  - Tested on the CPU with stand-in jobs only, not yet with a real training, on a GPU or on Windows.
- **0.25.0:** **Continue a run.** A **Continue** button on the Monitor finishes a stopped or crashed run, or trains a
  finished one further, from its checkpoint (a full fine-tune: from its delta file). It makes a new run folder and leaves
  the old one as it is, and shows the learning rate it starts at. See [Continue a run](#continue-a-run-0250).
  - Runs also record their step, sample and encoding times and the GPU's name in `status.json`, for a time estimate in a
    later version. Nothing shows them yet.
  - Tested on the CPU with a tiny model only, not yet with a real model, on a GPU or on Windows.
- **0.24.11:** **Four fixes.** Checked with tests on the CPU only: not yet on a GPU, in ComfyUI or on a rented instance.
  - **Try it:** the ComfyUI workflow button is now for what you heard (the rendered checkpoint, prompt and settings), not
    the run's final export with the first song's prompt.
  - **Health check:** captions and lyrics too long for the model are flagged, and training logs when it cuts one.
  - **vast.ai:** the message after an interrupted instance no longer points to a page that does not exist, and says what
    Retry really does.
  - **Cache:** clearing an out-of-date cache deletes only the cache's own files, not other `.pt` files in a `cache_dir`
    you set by hand.
- **0.24.10:** **Less VRAM and RAM, from an audit; training, songs and scores come out the same.**
  - VRAM, training: YuE2's lyrics-and-melody loss no longer keeps about 0.75 MB per token (an estimated 4 GB on a 4 minute
    song), HeartMuLa's loss no longer keeps extra full-size copies of its output, and gradients are freed before samples
    render and checkpoints save (this matters most for full fine-tunes).
  - VRAM, samples: ACE-Step has its condition encoder on the GPU only while it runs, Stable Audio 3 loads its audio
    decoder without the encoder and never twice, and HeartMuLa waits in system RAM while its audio decoder runs when less
    than 10 GB of VRAM is free (slower, but it fits). The CLAP, Whisper and Audiobox scoring models take turns.
  - RAM: `int8` base weights are made without keeping the originals, stem separation needs less than half as much, and
    Stable Audio 3, HeartCodec and Audiobox load without a second copy.
  - A PC that helps with renders needs this version too.
- **0.24.9:** **HeartMuLa: preparing songs works again with newer transformers.** With transformers 5.16 to 5.19 (what a
  new install gets) turning songs into tokens stopped with "'NoneType' object is not subscriptable".
- **0.24.8:** **Faster start, less repeated work.**
  - The WebUI answers about 1 second after it is started instead of 3.5 to 4.5, and uses about 110 MB of RAM instead of
    370 to 400: it no longer loads PyTorch, which only the jobs it starts need.
  - Monitor: opening a run with 320 samples a second time takes 0.4 s instead of 7 s, the first time about half.
  - Fleet: while a run trains, only its own row under Past runs is drawn again (100 runs: 75 ms instead of 307 ms).
  - Training with DoRA works out each layer's weight norm once per step instead of up to 8 times. **Keep this one** for
    ACE-Step takes 2.2 s instead of 3.5 s.
  - Stable Audio 3 and HeartMuLa's audio codec load 2 to 9 s sooner: their weights are no longer filled with random
    numbers first. (All measured on a 4-core PC without a GPU.)
- **0.24.7:** **Compare page: early choices count.** A run, step or probe picked while the Compare page is still loading is
  no longer ignored.
- **0.24.5:** **Less GPU memory held, faster Stable Audio 3 renders.** After a sample set, HeartMuLa's audio codec (6.2 GB)
  and YuE2's (0.5 GB) move to system RAM instead of staying on the GPU for the rest of the training. Preparing songs for
  HeartMuLa needs under 0.3 GB for the codec's token table instead of 6.2 GB. Stable Audio 3 sampling takes 26 to 59 %
  less time with an adapter when enough GPU memory is free (measured on an RTX 3090). Lyric scoring takes half the system
  RAM between sample sets, and a render helper whose model failed to load gives its GPU memory back.

- **0.24.4:** **Quit really ends everything.** Quit in the tray icon menu now also ends a program that the app started
  while it was shutting down. Before, such a program could stay running after the app was gone.
- **0.24.2:** **Faster, and fewer leftovers.** From an audit for repeated work:
  - Probe scores: the reference songs are analysed once and kept with the dataset, not at every run and resume.
  - Prepare: with Whisper lyrics and timings together, each song is transcribed once. A stopped song check keeps what it
    read, and another model family no longer means reading every song again.
  - The Monitor, Dataset, Try it and Fleet pages read and redraw only what changed, also with many runs.
  - A run going to vast.ai no longer rewrites its record every 3 seconds.
  - DoRA renders work out each layer's norm once. YuE2 loads without first filling the model with random numbers, so it
    needs much less system RAM; with the same seed, a new YuE2 run starts from other LoRA weights than before.
  - HeartMuLa's audio codec also loads on PyTorch 2.16. Two prompts named *Song* and *song* no longer share one file name
    when a PC renders for a rented GPU.
  - Render helpers and encodes clean up their temporary folders. A PC that renders for a rented GPU needs the same
    version as the instance.

- **0.24.1:** **Two fixes for runs sent to vast.ai.** When an upload of a changed dataset failed and the folder was put
  back as it was before **Retry**, the run was told to read a dataset that is not on the instance, or an older copy. It
  now reads the right one. A download from your Hugging Face bucket no longer stops after 10 dropped connections in
  total, only after 10 in a row.
- **0.24.0:** Fixes from an audit of the whole app (about 120 bugs). Among them:
  - **Training:** Try it works for Stable Audio 3 again, and shows the lyrics for YuE2 and HeartMuLa. Samples render
    during a Stable Audio 3 full fine-tune. **Keep this one** never uses the weight average of an earlier run in the
    same folder. A resumed run also leaves out songs held out since. An interrupted race started again trains the cut
    run again. Mono songs are encoded at full level (only those are encoded again).
  - **Preparing:** one song that cannot be read or written no longer ends the whole job, lrclib lyrics work for
    languages in other scripts, and timings are made again when the song itself changes.
  - **vast.ai:** Retry takes back a stop that was still waiting and starts a failed install again, runs and races are no
    longer marked lost while they train, the settings and name you choose in the Fleet tab are the ones that run, and
    section crops work on rented GPUs. An instance cannot be removed from the fleet while a run goes there.
  - **When all work is done** also waits for Try it renders and Compare exports.
  - **Publish to Hugging Face** accepts LoRAs whose rights were set on the Dataset page.
- **0.23.1:** **Starts behind a proxy again.** On a PC with an HTTP proxy set, the tray icon asked the proxy about
  this PC, took a free port for a taken one and did not start the app. It now asks this PC directly. A program on the
  port that is not a web server no longer stops the tray icon with an error.
- **0.23.0:** **A rented machine this PC never reaches stops itself.** Until now the safety stop on a vast.ai machine
  started only after this PC had connected and the app was installed there, so a PC that went off right after a rent left
  the machine billing. Machines rented with stop or destroy after the run now carry a timer from their own start-up (see
  [Training on vast.ai](#training-on-vastai)).
- **0.22.0:** Testing without interrupting you: when a coding agent such as Claude starts the app to test it, it sets
  `RULZ_BACKGROUND=1`, and the app then opens no browser tab by itself. Started the usual way, nothing changes.
- **0.21.2:** The module copied from RulZ AI Trainer for out-of-memory recovery follows its current version again (save intervals with their own steps or epochs unit). Training, saved settings and existing runs work as before.
- **0.21.1:** **Stop and Quit always close the tray icon.** If the icon's right-click menu was open while the app was stopping, the app ended but its tray icon stayed, the launcher kept saying it was still running, and every later Stop was ignored. The tray now closes its menu and then itself. The modules copied from RulZ AI Trainer were also checked against its current version; training, saved settings and existing runs work as before.
- **0.21.0:** **HeartMuLa** as a fourth model family (see [HeartMuLa](#heartmula-0210)), checked with tests on a tiny model only.
- **0.20.0:** **YuE2** as a third model family (see [YuE2](#yue2-0200)), checked with tests on a tiny model only.
- **0.19.0:** A **Try it** page with a **Strength sweep** (see [Try it](#try-it-0190)), **Publish to Hugging Face**,
  a **Weight average (EMA)** setting, and **Section crops** that pair each crop with the lyrics sung in it (see
  [Section crops](#section-crops-0190)).
- **0.18.0:** A **Health check** card on the Dataset page (see [Health check](#health-check-0180)), and a ComfyUI
  workflow (`<name>.workflow.json`) next to every exported LoRA, also downloaded from vast.ai.
- **0.17.0:** The launcher (1.43.0 or newer) tells you when a training run or a race ends, on this PC or on vast.ai: a Windows
  notification and a line in its list. A race is one message with its done and failed runs. Runs you stopped are not
  reported. Messages to ntfy, Discord and webhooks are unchanged. See [Job notifications](Settings-and-Launcher-Updates#job-notifications).
- **0.16.2:** More protection for the Fleet's state file and downloads (the same fixes as RulZ AI Trainer 4.113.1).
  - A state file that parses but has the wrong shape (for example an empty queue or race list written as `null`) or is nested too deeply counts as damaged: the backup copy is used, or nothing is changed, instead of the app crashing or empty races being written.
  - The damaged file is set aside once, before anything acts on the restored state, and the downloads folder you chose is still used while the state file is damaged.
  - While the state file is damaged with no good backup, the Fleet says so (every 30 seconds in the WebUI) instead of looking as if nothing were queued.
  - A download that cannot be put in place for any reason keeps the complete copy in its hidden `.rulz_partial-...` folder and names it; cleanup removes only folders the download made itself.
- **0.16.1:** Fixes from a full audit.
  - **Runs survive bad steps.** A step whose loss or gradients are not finite is left out instead of spoiling the weights. status.json counts them as `skipped_steps`, and a run stops after 25 bad steps in a row and saves a checkpoint.
  - **Nothing is lost on a broken file or connection.** A damaged Fleet state file is kept aside instead of being overwritten with an empty queue. A download that drops partway no longer replaces a good checkpoint or export with a cut-off one. A damaged settings or votes file is kept aside instead of being overwritten by the next save.
  - **Edits are kept.** Unsaved caption and lyric edits survive filtering, Show more and redraws. Settings saved from two tabs no longer undo each other.
  - **A run is not started twice.** When an instance gives an unclear answer to a start, the Fleet asks it before trying another instance, so the run is not trained and billed twice.
  - **Faster:** finding duplicates is about 3 times faster (300 songs: 16.4 s → 5.5 s), and the Monitor no longer re-reads every run each second.
  - **Clearer errors:** a broken `song.json`, an unreadable audio file or a bad BPM names the file instead of stopping the whole step.
  - **Look:** charts, buttons and focus rings now follow the RulZ design guide.
  - **Change for command-line ACE-Step 1.5 runs:** a config without `timestep_mode` now trains with the model's own reference timesteps, as the WebUI always did. Set `timestep_mode: logit_normal` under `train:` to keep the old behaviour.
- **0.16.0:** The launcher's **Stop** button (launcher 1.39.0) closes the app through its own tray icon, the same way as the tray's **Quit**.
- **0.15.0:** **Quit stops the app properly.** Tray **Quit** now asks the app to shut down on its own first and waits for it (up to 10 seconds) before it falls back to ending it by force, so the app can close its connections and clean up. Then it ends anything the app started that is still running. Quit now also asks first while a **Compare export** or a **Fleet download** is running.
- **0.14.1:** The shared vast.ai machine lists (favorite and ignored machines) are safer when several RulZ apps save
  at once: an app that finds an old, abandoned lock no longer removes a lock another app has just taken, so a
  starred or ignored machine is not lost.
- **0.14.0:** **Tray icon instead of a console window.** The app now runs with an icon in the system tray (notification area) instead of a console window on the taskbar. Right-click the icon for **Open in browser**, **Open log** and **Quit**; Quit asks first while a job is running (it ends that job), then stops the app and everything it started. Starting it a second time opens the browser instead of a second copy. Output goes to a log file in the app's `logs` folder. The launcher's **Show console window** switch (or `--console`) brings the console back. An install made before this version keeps the console until its next update.
- **0.13.1:** Nothing changes in use. The modules the Music Trainer shares with RulZ AI Trainer are in step with
  its 4.71.0 again: the four it does not use yet were copied again, and the three it has changed for audio models
  were checked against what changed there. The test that guards these copies passes again.
- **0.13.0:** Favorite and ignored vast.ai machines: star a machine to list it first, or ignore it to hide it from
  every later search. The lists are shared with the other RulZ apps that rent on vast.ai.
- **0.12.1:** Stable Audio 3 sample and probe renders load the T5Gemma text encoder only for a caption not seen
  before (it used to load for every seed of every probe set) and free it before the songs render. SAME, the audio
  codec, is read from disk once and kept in system RAM between render sets instead of being read again each time.

- **0.12.0:** Full fine-tune of ACE-Step 1.5 and Stable Audio 3, trained a window of layers at a time, with LoRA
  extraction from the saved delta (also without the model) and a Fine-tune delta download kind on vast.ai.

- **0.11.1:** a send to vast.ai that is refused shows its reason instead of only "The send could not be made."


<details>
<summary>Older versions</summary>

- **0.11.0:** notifications (ntfy, Discord, JSON webhook), Fleet watches on probe scores, the Spend panel, the "When
  all work is done" action, and models from a Hugging Face bucket on an instance's first boot.

- **0.10.1:** Render on this PC's self-check judges the typical song (within 0.02) and the furthest (within 0.08)
  instead of refusing when any one song differs by more than 0.02, which refused every real PC. Its result lists the
  distance of each song and both sides' GPU and torch versions.

- **0.10.0:** Render on this PC: a run on vast.ai hands its sample and probe sets to this PC's GPUs (one or several,
  picked on the Fleet tab) and keeps training; the instance takes late or failed sets back.

- **0.9.0:** the Fleet tab (instances, a queue over several instances, past runs, downloads), races on vast.ai (whole
  or split over instances, Stop the whole race), and a run report (picture and PDF).

- **0.8.0:** Rent GPUs and Send to vast.ai: runs on rented GPUs with their progress and files on this PC, the app
  installed on an instance from a confirm, and RulZ AI Trainer's instances shared safely.

- **0.7.0:** Stable Audio 3 (Small music, Small sound effects, Medium) with LoRA or DoRA, matching Stability's own
  training on the real weights; a licence summary to accept before the first download; exports with the Notice and
  licence files; songs encoded in chunks so Medium fits in about 10 GB.

- **0.6.0:** ACE-Step XL; LoKr and DoRA adapters (all loading in ComfyUI); int8 base weights for XL on 16 GB cards;
  races between LoRA and LoKr with a learning rate per run.

- **0.5.0:** a Compare page with synced players, loudness matching and blind votes; Keep this one exports any scored
  step's LoRA; races of 2 to 4 runs with one setting changed.

- **0.4.0:** probes and scores while training (style, drift, memorization check, lyric accuracy, aesthetics), held-out
  songs, a Scores card on the Monitor; the duplicate finder uses a corrected CLAP model.

- **0.3.0:** vocal and instrumental stems (HTDemucs), training on instrumental stems, a loudness target, and a
  Possible duplicates list (CLAP); "Prepare missing only" covers them too.

- **0.2.0:** dataset preparation. Lyrics with section tags, language, captions, BPM, key and duration from a Prepare
  card; your own text is kept and new text is offered as a suggestion; optional lrclib lookups; one GPU job at a time.

- **0.1.0:** first release. ACE-Step 1.5 LoRAs; WebUI with Wizard, Dataset, Train, Monitor and Settings; samples
  during training with players; Stop at any point; ComfyUI-ready export.

</details>

[README (full reference)](https://github.com/speedyrulz/RulZ-AI-Tools-Suite/blob/main/apps/rulz-music-trainer/README.md#readme)
