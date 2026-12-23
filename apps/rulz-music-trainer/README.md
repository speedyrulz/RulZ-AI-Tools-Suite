# RulZ Music Trainer

A LoRA trainer for local music models, with a guided WebUI. It is a sister app of RulZ AI Trainer and installs and
runs on its own.

It trains LoRAs for these models from a folder of your songs, on this PC's GPU or on GPUs rented from vast.ai:

| Model | Makes | Adapters | Weights licence |
| --- | --- | --- | --- |
| **ACE-Step 1.5** (2B and XL) | Songs with lyrics | LoRA, LoKr or DoRA | MIT |
| [**Stable Audio 3**](#stable-audio-3) (Small music, Small sound effects and Medium) | Instrumental music and sound effects | LoRA or DoRA | Stability AI Community License |
| [YuE2](#yue2) | Songs with lyrics | LoRA | CC BY-NC 4.0, **non-commercial** |
| [HeartMuLa](#heartmula) | Songs with lyrics | LoRA | Apache-2.0 |

YuE2 and HeartMuLa are so far checked on tiny test models only. MiniMax-Music3 is planned. ACE-Step 1.5 and Stable
Audio 3 can also be [fully fine-tuned](#full-fine-tune).

The [wiki page](https://github.com/speedyrulz/RulZ-AI-Tools-Suite/wiki/Music-Trainer) has a shorter guide and the list of versions.

<details>
<summary>Everything it does</summary>

- **Prepares the songs:** writes the lyrics, captions, BPM and key that are missing, splits songs into vocal and
  instrumental stems, and finds near-duplicate songs.
- **Trains and listens:** renders and scores probe songs while it trains, lets you compare checkpoints by ear (blind if
  you like) and race settings against each other, and exports a LoRA that loads in ComfyUI.
- **Rented GPUs:** a Fleet tab queues runs and races over several GPUs from vast.ai. A run there can render its sample
  and probe songs on this PC's GPUs while the rented GPU keeps training.
- **Watches the work:** sends you a text message when work ends, watches numbers on rented GPUs, keeps track of what
  vast.ai costs, and puts this PC to sleep or shuts it down once all work is done.

</details>

| Monitor | Dataset |
| --- | --- |
| ![The Monitor: progress, loss chart and a player for every sample](docs/screenshots/01-monitor.png) | ![The Dataset page: a song opened with its waveform player, caption and lyrics](docs/screenshots/02-dataset.png) |

| Wizard | Train | Light look |
| --- | --- | --- |
| ![The wizard: dataset, GPU, model and goal](docs/screenshots/03-wizard.png) | ![The Train page filled in by the wizard](docs/screenshots/04-train.png) | ![The Monitor in the light look](docs/screenshots/05-monitor-light.png) |

## Install

You need:

- **Windows or Linux**, Python 3.10 to 3.12 and an NVIDIA GPU.
- **Room for the downloads:** setup downloads about 4 GB, and the first training run downloads the model into the
  Hugging Face cache (Settings can point it at another folder):

| Model | First download |
| --- | --- |
| ACE-Step 1.5 | about 11 GB (the XL model alone is a 20 GB download) |
| Stable Audio 3 Small | about 3.5 GB, with its T5Gemma text encoder |
| Stable Audio 3 Medium | about 10.5 GB, with its T5Gemma text encoder |
| YuE2 | about 8 GB |
| HeartMuLa | about 24.5 GB |

Install it from the RulZ AI Tools Suite launcher, or by hand:

- **Windows:** double-click `install.bat`, then `run_webui.bat`.
- **Linux:** `./install.sh`, then `./run_webui.sh`.

The WebUI opens at `http://localhost:7880` (RulZ AI Trainer uses 7870, so both can run at once).

<details>
<summary>What the installer does, and start options</summary>

- `install.bat` creates `venv\`, installs CUDA PyTorch for your NVIDIA driver and the requirements. Pass an index URL as
  the first argument to choose the PyTorch build, e.g. `install.bat https://download.pytorch.org/whl/cu128`.
- A CUDA build of PyTorch 2.9 or newer that is already in `venv\` is kept, so updates and repairs do not download it
  again.
- `run_webui.bat [port] [--console]` takes the port as an optional first argument.
- `./run_webui.sh [port] [host]` takes the port (7880) and the address to listen on (127.0.0.1).

</details>

<details>
<summary>Tray icon, console window and log</summary>

The WebUI runs with a system tray icon and no console window.

- Right-click the icon for **Open in browser**, **Open log** and **Quit**.
- **Quit** asks first while a job is running (a Compare export and a Fleet download to this computer count too), because
  it ends that job.
- To run it in a console window as before, start it with `run_webui.bat --console` or turn on **Show console window**
  for it in the launcher.
- The log is in `logs\webui.log`.

</details>

### Opening it from another computer

The WebUI listens on this computer only and has no password.

- **Warning:** with `--host` (or the second argument of `run_webui.sh`) set to an address that is not this computer,
  anyone who can reach the port can start training runs and read your audio folders.
- While it listens on this computer only, it refuses every other host name with "This address is not allowed". To reach
  it through a reverse proxy or a hosts-file name, put that name in the environment variable
  `RULZ_MUSIC_ALLOWED_HOSTS` (several: comma separated).
- **Warning:** `RULZ_MUSIC_ALLOWED_HOSTS=*` turns that check off. Any web page in your browser could then reach the app
  through a trick called DNS rebinding.

## A first LoRA

1. **Wizard:** choose your song folder. It counts the songs and their lyrics and captions, reads your GPU, and fills
   in the Train page with starting settings for a style LoRA.
2. **Dataset:** press **Prepare missing only** to have the lyrics, captions, BPM and key written for the songs that
   lack them (see below). Open a song to hear it, read and correct its caption and lyrics (**Save** writes them next
   to the song; nothing changes until you press it), and say where the music comes from under **Rights**.
3. **Train:** check the settings and press **Start training**.
4. **Monitor:** follow the loss, listen to the samples as they come in, and press **Stop** to end early (it saves a
   checkpoint and exports the LoRA first).

The run folder then holds:

| File | What it is |
| --- | --- |
| `<name>.safetensors` | The LoRA, for ComfyUI's LoRA loader |
| `<name>_peft/` | A PEFT adapter folder for ACE-Step's own tools (plain ACE-Step LoRA only, not LoKr or DoRA) |
| `<name>.workflow.json` | A ComfyUI workflow to drag into ComfyUI (see [ComfyUI workflow](#comfyui-workflow)) |

The other models write other files: see [Stable Audio 3](#stable-audio-3), [YuE2](#yue2) and [HeartMuLa](#heartmula).

### ComfyUI workflow

Every ACE-Step 1.5 and Stable Audio 3 export writes `<lora name>.workflow.json`; YuE2 and HeartMuLa have none. Copy the
LoRA into `ComfyUI/models/loras`, drag the workflow into ComfyUI and press Queue.

The workflows were checked against ComfyUI's templates (node names and widgets), not yet by running them in ComfyUI.

<details>
<summary>What is in the workflow</summary>

- **Which exports get one:** the run's own, **Keep this one**, and each rank a full fine-tune extracts.
- **What it loads:** the base model the LoRA was trained on and the LoRA at strength 1.0. It saves an mp3.
- **The prompt:** the caption and lyrics of your first own sample prompt. Without one, those of the first training song
  (held-out songs are skipped), with the run's custom tag in the caption. ACE-Step also gets that song's BPM and key.
- **The graph** follows ComfyUI's own ACE-Step 1.5 and Stable Audio 3 templates (December 2026) with a LoRA loader added.
- **A note node** lists the model files and where they go (Comfy-Org's `ace_step_1.5_ComfyUI_files` and
  `stable-audio-3`). ACE-Step's 2B sft model has no ComfyUI file, so its workflow loads the 2B base model and the note
  says so.
- **When you publish** a LoRA to Hugging Face, the caption and lyrics in the uploaded copy are emptied. Your own file
  stays as it is.

</details>

## The song folder

One audio file per song (`.wav`, `.flac`, `.mp3`, `.ogg`, `.m4a`, `.aac`, `.opus`), in any sub-folders, with
ACE-Step's sidecar files next to it:

| File | What it holds |
| --- | --- |
| `song.caption.txt` | A description of the sound: genre, instruments, mood, tempo |
| `song.lyrics.txt` | The lyrics, with section tags such as `[Verse]` and `[Chorus]`; `[Instrumental]` or an empty file for none. `song.lyrics` is read when this file is missing |
| `song.json` | Optional: `caption`, `lyrics`, `bpm`, `keyscale`, `timesignature`, `language`, `custom_tag` (a caption or lyrics file wins over the same field here) |

Files and folders whose names start with a dot are skipped. The trainer keeps its encoded copy of the songs in
`.rulz_cache` inside the folder, and encodes a song again when the song or its sidecars change.

## Preparing a dataset

The **Prepare** card on the Dataset page (or `python -m rulzmusic.prepare <folder>`) fills in, for every song:

| Field | Where it comes from |
| --- | --- |
| Lyrics, with section tags | ACE-Step's transcriber (`ACE-Step/acestep-transcriber`, MIT) by default, or Whisper large-v3 (Apache-2.0). With the lrclib switch on, published lyrics from lrclib.net are used when they match the transcript. |
| Language | The transcriber |
| Caption | ACE-Step's captioner (`ACE-Step/acestep-captioner`, MIT) |
| BPM | Beat This (MIT), a beat tracker; librosa's when Beat This cannot load |
| Key | The song's chroma compared with key profiles |
| Duration | The file |

- **Your text is never replaced.** A field is written only when the song has no sidecar or JSON key for it. Where you
  already have one, the prepared text waits next to yours on the Dataset page with **Accept** and **Dismiss**.
- Text from a model is marked **Read through** until you save the song or press **Looks right**: transcripts make
  mistakes, most often in fast or quiet vocals.
- lrclib is off by default, because it sends each song's artist and title to that public service.
- The models download the first time: the transcriber and the captioner about 22 GB each, Whisper about 3 GB. They load
  one at a time; below 24 GB of GPU memory they load in 4 bit (about 10 GB in use).
- Preparation and training are GPU jobs: the WebUI runs one at a time.

<details>
<summary>Why ACE-Step's transcriber is the default</summary>

It was measured on the 20 English songs of the JamendoLyrics benchmark (used for the measurement only):

| Transcriber | Words missed (word error rate) | Time per song on an RTX 5090 |
| --- | --- | --- |
| ACE-Step's transcriber | 26.3% | 19 s |
| Whisper large-v3 | 28.4% | 5 s, about four times faster |

ACE-Step's also writes the section tags and the language itself. `tools/eval_lyrics.py` repeats the measurement on songs
of your own with reference lyrics.

</details>

### Stems, duplicates and loudness

Optional extras on the Prepare card, all off by default: split songs into vocal and instrumental tracks, read the lyrics
from the vocal track, and find songs that are near-copies of each other. Nothing is deleted.

<details>
<summary>What each option does</summary>

**Stems (vocals and instrumental)**

- HTDemucs (Meta's Demucs v4, MIT; the fine-tuned four-model version) writes a vocal and an instrumental stem of each
  song into `.rulz_stems` inside the folder. It downloads about 340 MB the first time.
- On an RTX 5090 it took about 7 s per song and under 1 GB of GPU memory.
- The Dataset page shows a player for each stem of an opened song, and training can use the instrumental stems (see
  **Train on** below).

**Lyrics from the vocal stem**

- The transcriber reads the vocal stem instead of the whole song.
- On the benchmark above it did not help (ACE-Step 26.1% of words wrong against 26.3% from the mix, with more letters
  wrong), so it is off by default.

**Find duplicates**

- Compares every song with every other one using CLAP (LAION's music-and-speech model, Apache-2.0, about 780 MB).
- Lists the pairs that sound almost the same under **Possible duplicates**, each with two players and a **Not the same
  song** button.
- A song is compared at the same loudness, in 10 s windows, so a re-encoded copy, a quieter copy or an excerpt of a song
  is found.
- On the 20 benchmark songs it found all 80 altered copies and flagged 1 of 270 comparisons of different songs (whole
  songs or 30 s excerpts).

"Prepare missing only" also runs these when they are ticked and something is missing (a song without stems, a song not
yet compared, or a song added or changed since the last comparison).

**Loudness** is a Train page setting: see **Loudness target** under [Settings worth knowing](#settings-worth-knowing).

</details>

### Health check

The **Health check** card on the Dataset page (or `python -m rulzmusic.prep.health <folder>`) looks for songs that
would train badly, on the CPU, without changing anything:

| Severity | What it finds |
| --- | --- |
| Problem | A file that does not decode or holds samples that are not numbers, a song under 5 s, a song that is silent all through, a JSON sidecar that does not parse |
| Check | Clipping (over 0.1% of samples at full scale, in runs), silence of 3 s or more at the start or end or 5 s in the middle, a very quiet file (peak below -20 dBFS), a sample rate below 32 kHz, no caption, half or more of the songs sharing one caption, the same lyrics in several songs |
| Note | Mono or fake stereo, a song longer than ACE-Step 1.5 encodes (240 s: the rest is not used), no lyrics (trains as an instrumental) |

The results are kept in `.rulz_health.json` in the folder, so a second check only reads songs that changed. The wizard
says what the last check found, or that the folder was never checked.

## Settings worth knowing

The wizard picks starting values for you. The ones that matter most are the crop length, the rank and learning rate, the
model variant, the adapter and the base weights.

| Setting | Start with |
| --- | --- |
| Crop length | 30 s, or whole songs on a card with 24 GB or more |
| Rank, alpha, learning rate | 8, 16 and 1e-4 (ACE-Step's own starting values) |
| Variant | **base** |
| Adapter | **LoRA** |
| Base weights | **bf16**; **int8** for XL on cards under 24 GB |

<details>
<summary>Crops, rank, batch size, seed and samples</summary>

- **Crop length:** each training step uses up to this many seconds of a song. 30 s is about twice as fast per step
  as whole songs (240 s). On an RTX 5090, training on whole songs of 3 to 4 minutes took about 5 GB of GPU memory and
  30 s crops about 6.5 GB including encoding, so both fit a 16 GB card; the wizard picks 30 s below 24 GB.
- **Rank 8, alpha 16, learning rate 1e-4:** ACE-Step's own starting values.
- **Batch size is always 1.** ACE-Step's model does not mask padding, so songs of different lengths cannot share a
  batch; **Gradient accumulation** gives the effect of a larger batch.
- **Timesteps** follow the model's own training distribution, not the 8-step table of the turbo model.
- **Samples:** a set of renders at the start (the model before training), every N steps and at the end. With no
  prompts of your own, it renders the first song's caption and lyrics, and the same caption as an instrumental.
- **Seed** must be 0 or above.

</details>

<details>
<summary>Model variant, adapter and base weights</summary>

- **Variant:** train on **base** (recommended) or **sft**, of the 2B model or of **XL** (a decoder of about 4B parameters,
  5B with its encoders; a 20 GB download). The turbo models are for fast generation, not for training.
- **Adapter:** **LoRA** (rank 8, alpha 16 by default) or **LoKr** (LyCORIS Kronecker factors; **LoKr factor** 8).
  **DoRA** adds a learned magnitude to either.
- **Where they load:** all of them load in ComfyUI (checked against ComfyUI's own loader on tiny weights, for all four
  combinations). The PEFT folder for ACE-Step's own tools is written for plain LoRA only.
- **A LoKr wants a higher learning rate than a LoRA.** Measured on 2B over 100 steps: 1e-4 barely changed the output,
  1e-3 changed it clearly, 1e-2 drifted away from the training songs. Start around 1e-3, or [race](#races) a few rates
  (`lokr@1e-3`).
- **Base weights:** **bf16**, or **int8**, which stores the decoder's weights in about half the memory (quantized on
  the CPU when the model loads, so the full-size copy never reaches the GPU).
- **XL with int8** trained, with probes and all four scores, inside a 15 GB limit on a rented RTX 5090 (8.5 GB at its
  peak); the wizard suggests int8 for XL on cards under 24 GB.

</details>

<details>
<summary>Stems, loudness, bad steps and weight average</summary>

- **Train on:** **Full songs**, or **Instrumental stems** for an instrumental LoRA (run Prepare with Stems first; the
  lyrics are then `[Instrumental]`). A caption that describes vocals is worth editing for an instrumental LoRA.
- **Loudness target (LUFS):** empty (off) leaves the songs as they are. A value such as -14 brings each song to that
  loudness before it is encoded, so loud and quiet recordings weigh the same; the files are not changed. ACE-Step 1.5
  and Stable Audio 3 only.
- **Bad steps are left out:** a step whose loss or gradients are not finite (NaN or infinite) changes nothing; the log
  says so and `status.json` counts it (`skipped_steps`). After 25 such steps in a row the run stops, saves a checkpoint
  of the weights from before it went wrong, and says to try a lower learning rate.
- **Weight average (EMA decay):** 0 (off) trains as before. A value such as 0.999 keeps a running average of the adapter
  weights next to the trained ones.
  - The samples, probes, checkpoints and the final export use the average, which is often smoother than the last step's
    weights.
  - It warms up over the first examples, so it is not stuck near the untrained start.
  - LoRA and LoKr only, not a full fine-tune. Not yet measured on real songs.

</details>

### Section crops

**Section crops** (ACE-Step 1.5, off by default) pairs each 30 s crop with only the lyric lines sung in it. Whether it
trains better LoRAs has **not been measured** yet.

1. Tick **Time lyric lines** on the Prepare card (or `python -m rulzmusic.prepare <folder> --timing`).
2. Turn on **Section crops** on the Train page. Turning it on or off encodes the songs again.

<details>
<summary>How it works</summary>

Normally every crop is paired with the lyrics of the whole song, so the model sees a chorus while reading lyrics that
start with the first verse.

**Timing the lines**

- Whisper large-v3 transcribes each song with timestamps and the song's own lyrics are matched to it line by line; the
  lyrics are not changed.
- The timings are kept in `.rulz_prep` and made again only when the lyrics or the song change; a run on vast.ai takes
  them along.
- A song whose transcript matches fewer than half of its lines gets no timings.
- With **Lyrics from the vocal stem** ticked and stems made, Whisper reads the vocal stem.

**Training on sections**

- When the cache is encoded, each song gets one condition per section (a window starting at the song start and at each
  `[Verse]`, `[Chorus]` and so on, up to 12), holding only the lines sung in that window. Each section adds about 3 MB to
  the song's cache entry.
- A crop then starts at a section, with that section's lyrics.
- Songs without timings, and songs no longer than one crop, train as before.

</details>

## Stable Audio 3

Choose **Stable Audio 3** at the top of the Train page or in the wizard. It makes instrumental music and sound effects
from a caption; lyrics are not used, so there are no lyric probes or lyric scores.

**Licence**

- The weights are under the Stability AI Community License: free for research, non-commercial use and commercial use
  below US$1M annual revenue after registering with Stability
  ([stability.ai/community-license](https://stability.ai/community-license)). The text encoder (T5Gemma) is under the
  Gemma Terms of Use.
- The first time you choose Stable Audio 3 the app shows a summary with links and asks you to accept; nothing is
  downloaded before that.
- **A LoRA you share is a derivative:** it must travel with the Notice file and the licence copy the app writes next to
  it, and say "Powered by Stability AI".

<details>
<summary>Variants, training and exports</summary>

- **Variants:** **Small music** and **Small sound effects** (about 0.6B parameters, up to 120.7 s) and **Medium**
  (about 2.3B, up to 380.4 s). The base models are trained on; the tuned models are for generating.
- **Adapter:** **LoRA** (rank 16, alpha 16 by default) or **DoRA** (the official DoRA-rows).
- **Training** follows the official LoRA training: the same timestep sampling (shifted by song length), 10% of steps
  without the caption, the same masks that train the model to continue and fill in audio, AdamW with betas (0.9, 0.95)
  and no gradient clipping. Batch size is 1.
- **Crop length:** a config file without `max_seconds` uses the variant's maximum, so most songs train whole. The WebUI
  starts at 30 s crops, and the wizard picks whole songs only when the card reports 23.5 GiB or more (so 24 GB cards
  count).
- **Captions:** Stable Audio 3 renders from the caption alone. When every song shares one caption, the in-style and
  held-out probes render the same thing; give songs their own captions to make held-out probes useful.

Each run writes four files for the LoRA in the run folder, plus the ComfyUI workflow; Keep this one writes the same files:

| File | For |
| --- | --- |
| `<name>.safetensors` | ComfyUI's LoRA loader |
| `<name>_sa3.safetensors` | Stability's own code (`load_lora`) |
| `<name>.NOTICE.txt` and `<name>.LICENSE.md` | Must go along when you share the LoRA |
| `<name>.workflow.json` | [ComfyUI workflow](#comfyui-workflow) |

In ComfyUI, LoRA files load exactly; DoRA files load exactly on the base model they were trained on and closely on the
tuned models.

</details>

<details>
<summary>Measurements (rented RTX 5090, 32 GB)</summary>

- The app's model, text encoder, audio codec and training loss match Stability's own code exactly on the real weights
  of all three variants (float32, every weight loaded). The codec adds a little noise of its own on every call, as the
  official code does; with the same random seed the results are identical.

| Training whole songs | Time per step | GPU memory |
| --- | --- | --- |
| Small | about 0.1 s | 2.2 GB |
| Medium (380 s) | about 0.5 s | 7.9 GB |

- **Encoding:** songs are encoded in 128-frame chunks, as the official training code encodes them: 8 songs of 3 to 4
  minutes peaked at 6.4 GB with Medium (a whole 380 s song in one piece took 14.8 GB).
- **A whole run:** a Medium run on whole songs with probes and all scores peaked at 10.1 GB; a 16 GB card has not been
  tried.
- **Test runs:** runs of 100 to 300 steps on all three variants with both adapters, with probes, finished and exported.
  Nothing was flagged as copied, and Keep this one matched the run's own export.
- **Effect:** the probe renders moved away from the base model's (CLAP similarity to the step-0 render about 0.93 for
  Small and 0.86 for Medium).

</details>

## YuE2

Choose **YuE2** at the top of the Train page (the wizard offers ACE-Step 1.5 and Stable Audio 3 only). YuE2-3B makes
songs with vocals from a caption and lyrics.

- **Licence:** the weights are under CC BY-NC 4.0: a LoRA trained on them, and the songs made with it, **may not be used
  commercially**. Choosing YuE2 shows this and asks you to confirm; nothing is downloaded before that.
- **Download:** the first run downloads about 8 GB.
- **Not checked yet:** YuE2 has only been run on a tiny model in the tests. It has not been trained on the real weights,
  its LoRA has not been loaded in ComfyUI, and its memory use is not measured.
- **Render on this PC** does not support YuE2 yet.

<details>
<summary>How it trains and what it writes</summary>

- **Two stages:** an autoregressive expert writes the song as codec tokens and a second expert turns them into 48 kHz
  audio. One LoRA trains both (rank 16, alpha 16, 60 s crops by default); `experts: nar` or `experts: ar` in the config
  trains only one.
- **What is downloaded:** the ComfyUI bf16 checkpoint (`Comfy-Org/YuE2`), MERT-v2-FullSong (pinned to one reviewed
  revision) and the community tokenizer head. The model code is adapted from ostris/ai-toolkit (MIT).
- **Training:** batch size 1, timesteps `logit_normal` or `uniform`, no caption dropout. The loss is the audio expert's
  flow loss plus the token expert's next-token loss (`ar_loss_weight`). Songs need captions and lyrics.
- **Exports:** `<name>.safetensors` with ComfyUI's YuE2 key names; Keep this one and Try it work as for the other
  families.
- **Example:** `configs/yue2-example.yaml`.

</details>

## HeartMuLa

Choose **HeartMuLa** at the top of the Train page. HeartMuLa-oss-3B makes songs with vocals from style tags and lyrics.

- **Licence:** weights and code are under Apache-2.0.
- **Download:** the first run downloads about 24.5 GB.
- **No ComfyUI:** ComfyUI has no built-in HeartMuLa nodes.
- **Not checked yet:** only run on a tiny model in the tests. It has not been compared with heartlib's own code, run on
  the real weights, or measured for memory.
- **Render on this PC** does not support HeartMuLa yet.

<details>
<summary>How it trains and what it writes</summary>

- **The model:** a Llama backbone writes the song frame by frame (HeartCodec's 8 codebooks at 12.5 frames a second) and a
  small decoder fills in each frame's codebooks 1 to 7. One LoRA trains both (rank 16, alpha 16); `parts: backbone` or
  `parts: decoder` in the config trains one only.
- **What is downloaded:** the 3B model (released in float32, loaded in bf16), HeartCodec's decoder and encoder, and the
  tokenizer.
- **Training:** HeartMuLa published no training code, so this follows what its generation code reads: the caption as
  lower-case tags, the lyrics, then the song's HeartCodec tokens, with next-token cross entropy on every codebook.
- **Crops:** every crop starts at the song start (generation always does), 120 s by default and at most 600 s. After a
  whole song the model learns to end it; that rule is our guess.
- **Without the prompt:** 10% of steps train without the prompt so classifier-free guidance keeps working.
- **Less memory:** `decoder_frames` below 1 trains the decoder on fewer frames.
- **Samples:** top-k 50, temperature 1 and guidance 1.5, as heartlib generates, then HeartCodec with 10 flow steps.
- **Exports:** HeartMuLa has no LoRA format of its own, so two layouts are written: `<name>.safetensors` (heartlib's
  parameter names, `.lora_A` / `.lora_B`, alpha folded in) and `<name>_peft/` for `peft.PeftModel.from_pretrained` on
  heartlib's model. Keep this one and Try it work.
- **The model code** is a plain-PyTorch rewrite of heartlib's (which needs torchtune). The tests show that training reads
  exactly what generation reads, on a tiny model.
- **Example:** `configs/heartmula-example.yaml`.

</details>

## Probes and scores

With **Probes and scores** on (the default), every sample step renders a fixed set of probe songs at several seeds
(4 by default, at most 64) and scores them while training waits.

There is **no automatic best checkpoint**: compare by ear on the [Compare](#compare-and-keep) page. A step is worth
keeping when drift rises clearly above its spread and nothing is flagged.

The scoring models download the first time: CLAP about 780 MB, Whisper large-v3 about 3 GB, Audiobox Aesthetics about
420 MB.

<details>
<summary>The probe songs and the scores</summary>

| Probe | What it is |
| --- | --- |
| in_style | The first training song's caption and lyrics |
| instrumental | The same caption, no vocals |
| neutral | A fixed caption unlike most datasets (editable): how far its renders drift toward your songs shows the LoRA learning their style |
| held_out_N | A held-out song's own caption and lyrics |

**Held-out songs** are left out of training so there is something new to compare with: one song in eight is picked
automatically in a folder of 6 or more, and the **Held out** tick on the Dataset page changes the pick.

Each render gets:

- **Style** (CLAP): how close it sounds to the training songs and to the held-out songs; **drift** is the neutral
  probe's change since step 0.
- **Memorization check**: whether a 10 s stretch of its melody matches a training song (chroma, in any key), and
  whether its sung words repeat a training song's lyrics. A flag names the song.
- **Lyric accuracy**: Whisper's transcript compared with the probe's lyrics (word error rate, change since step 0).
- **Aesthetics**: Meta's Audiobox Aesthetics (CC-BY-4.0), four 1-to-10 scores; the Monitor shows production quality.

The Monitor's **Scores** card shows each step's numbers with their spread over seeds, a drift chart, and the renders of a
step with players.

</details>

<details>
<summary>What the scores can and cannot tell</summary>

Measured on a rented RTX 5090:

- **Style similarity** on the in-style and held-out probes moved less with training than between seeds (with a LoRA
  trained on 3 songs, +0.01 against a seed spread of 0.05 to 0.08), so these numbers are shown, not used to choose.
- **The measurable effect** was the neutral probe drifting toward the training songs (2 to 3 times its spread).
- The memorization flag sits at 0.975: a re-encoded, transposed or plain copy of a song scored 0.982 or more, while the
  base model's own renders reached 0.957 against training songs by chance. A copy sped up by 6% is not always found.
- The base model's 30 s renders often have unclear vocals: Whisper then hears stray words, so the word error rate
  starts near 1.0 and only its change says anything.
- A probe set of 4 probes at 4 seeds with all four scores added about 55 s per sample step and peaked at 9.5 GB of
  GPU memory (300 steps with 4 probe sets: about 5 minutes).

</details>

## Compare and keep

Play two probe renders side by side (blind if you like), vote, and press **Keep this one** on the step you like best. It
exports that step's LoRA next to the run; a kept LoRA from before is only replaced once the new files are written.

<details>
<summary>How comparing works</summary>

The **Compare** page plays two probe renders of the same probe and seed side by side: two steps of one run, or the same
step of two runs (a race). One play button and one seek bar drive both; **A** / **B** (or the **F** key) picks which one
you hear. Both play at the same loudness: the louder one is turned down, because the louder one usually wins.

**Blind mode** hides which is which (they become X and Y, in a random order) and hides the scores and names until you
vote **X is better**, **Y is better** or **Same** (keys 1, 2, 3). The **Votes** panel tallies blind votes per run and
step, the latest vote of each comparison counting.

</details>

<details>
<summary>What Keep this one writes</summary>

Every scored step keeps a checkpoint. **Keep this one** exports that step's LoRA, the same files as the run's own export:

| LoRA | Files |
| --- | --- |
| ACE-Step LoRA | `<run name>-chosen.safetensors`, `<run name>-chosen_peft/` and `<run name>-chosen.workflow.json` |
| ACE-Step LoKr or DoRA | `<run name>-chosen.safetensors` and `<run name>-chosen.workflow.json` |
| Stable Audio 3 | The four files of its own export (see [Stable Audio 3](#stable-audio-3)) and the workflow |
| HeartMuLa | `<run name>-chosen.safetensors` and `<run name>-chosen_peft/` |
| YuE2 | `<run name>-chosen.safetensors` only |

It runs on the CPU in a few seconds and is refused while that run is still training.

</details>

## Try it

The **Try it** page renders a run's LoRA from your own prompts without a training run. It is a GPU job like training, is
refused for a full fine-tune, and has not yet been run with real models.

1. Pick a run and a checkpoint (the latest by default).
2. Write up to four prompts (caption and lyrics).
3. Press **Render**.

<details>
<summary>Strengths, results and workflow</summary>

- **Fair comparison:** every prompt is rendered without the LoRA first (strength 0, the base model) and then at each
  strength, all with the same seed, so the only difference is the LoRA.
- **Strength sweep** fills in 0.5, 0.75, 1 and 1.25: a LoRA that sounds best below 1 was trained too hard, one that needs
  more than 1 too little.
- **Results** stay in the run's `tryit` folder.
- **ComfyUI workflow at X** writes a workflow with that strength next to the LoRA.
- A checkpoint with a **weight average** (EMA) renders the average.

</details>

### Publish to Hugging Face

The **Publish to Hugging Face** card at the bottom of the Try it page uploads one of a run's LoRAs to a model repository
of your Hugging Face account, signed in with `HF_TOKEN` or `hf auth login`.

- **Preview** shows the card and the file list first, and nothing is uploaded before you confirm.
- **A new repository is private** unless you turn **Private** off; an existing one keeps its visibility.
- **Never uploaded:** the songs, their captions and lyrics, and local paths. The caption and lyrics in the ComfyUI
  workflow are emptied in the uploaded copy; your own copy does not change.
- **Only when you tick them:** the step's sample renders (samples of the first song sing its lyrics) and your rights
  note.
- A run whose rights are unknown is refused.
- **Not checked yet:** tests only, nothing has been uploaded to Hugging Face yet.

<details>
<summary>What is uploaded, and the command</summary>

- The LoRA, its ComfyUI workflow, and Stable Audio 3's licence and notice files when the LoRA has them.
- A model card: the base model, the adapter and training settings, the custom tag to put in a caption, and the rights
  you recorded.
- By command: `python -m rulzmusic.publish <run> <lora file> <user/name>` (options under
  [Command line](#command-line)).

</details>

## Races

The **Race** group on the Train page trains the same dataset 2 to 4 times with one setting changed, so you can compare
the results on the Compare page. The runs train one after another, each for the full steps: a race of 3 takes about 3
times as long.

<details>
<summary>Settings you can race, and how it runs</summary>

| Setting | Notes |
| --- | --- |
| LoRA rank | Alpha follows it (rank 8 with alpha 16 becomes rank 16 with alpha 32), so the LoRA's strength does not change with the rank |
| Learning rate | For example 5e-5, 1e-4, 2e-4 |
| Crop length | Seconds per song |
| Timestep mode | `reference`, `logit_normal` or `uniform` |
| Steps | Each run trains for its own number of steps |
| Weight average (EMA decay) | 0 is off; for example 0, 0.98 |
| Adapter | LoRA against LoKr (`lora`, `lokr`) for ACE-Step, LoRA against DoRA (`lora`, `dora-rows`) for Stable Audio 3. Each value can have its own learning rate after an @, such as `lokr@1e-3` |

- Everything else stays as on the Train page, and every run gets the same probes, seeds and held-out songs.
- The Monitor follows the current run and shows the race's progress; **Stop** ends the current run (it saves and exports
  as usual) and cancels the rest.
- Only one job uses the GPU at a time: training, a race, preparation or encoding.

</details>

## Full fine-tune

Instead of a LoRA, the **Full fine-tune** card on the Train page (or `finetune: {enabled: true}` in a config) trains the
model's own Linear weights, **a window of layers at a time** so they fit your card. It works for ACE-Step 1.5 (the
decoder's attention projections) and Stable Audio 3 (the DiT's Linear layers).

- **It needs much more GPU memory than a LoRA.**
- **It writes no checkpoint folders.** What you can continue from is the delta file: several GB, and replaced at each
  save.
- **It cannot be resumed exactly.** Continuing from a delta starts a new schedule with a fresh optimizer.
- **Not better by default:** in one short comparison it moved the renders about as much as a rank-64 LoRA did.

<details>
<summary>Windows, learning rate and what is switched off</summary>

- **Window size** is **Auto** by default: the GPU memory that is free after the model has loaded, less a **reserve** for
  activations and sample renders (the family's measured figure, or the one you enter). Enter a size in GB to choose it
  yourself.
- **Rotation:** when every weight fits in one window nothing rotates. Otherwise each window trains **Steps per window**
  optimizer steps (at least 25), then the next one comes up with a **fresh optimizer** (the Monitor counts the resets)
  and the learning-rate schedule goes on.
- **Learning rate:** turning it on sets the learning rate to 1e-5 and the optimizer to Adafactor. Both can be changed;
  the 1e-5 comes from RulZ AI Trainer's measurements on an image model and has not been measured for music.
- **Anchor** pulls the weights a little toward the original model after each step (0 turns it off).
- **Switched off:** LoRA rank, alpha, LoKr, DoRA and races do not apply. Remote render is off for such a run (a PC would
  not have the weights).
- **Continuing:** `resume_from` is refused (checkpoints hold adapters). Pick a saved **delta** under *Continue from a
  delta* instead.

</details>

<details>
<summary>Files, saves and extracting LoRAs</summary>

- **The delta:** `finetune-delta.safetensors` in the run folder is the change of the weights from the base model (bf16,
  several GB; replaced at each save).
- **The LoRAs:** from the delta it extracts one LoRA per **extract rank** (default 64) through the family's usual
  export: `<name>-ft-r64.safetensors` (ACE-Step: also the `_peft` folder; Stable Audio 3: also the official file, notice
  and licence).
- **When it saves:** at **Save every** steps, at a stop and at the end. With several windows a periodic save waits for
  the end of a cycle so every layer has trained alike. A save inside a cycle (a stop, or a run that ends mid-cycle) is
  labelled **partial**.
- **Extract a LoRA from a delta** (Train page, or `python -m rulzmusic.extract_finetune <delta> --rank 32 64
  [--out DIR] [--config CFG]`) makes LoRA files at other ranks from a saved delta without loading the model.
- **On vast.ai** the delta is its own download kind (**Fine-tune delta**, never downloaded unless you ask, and raised to
  "when the run ends" when you choose to destroy the instance, like checkpoints); the extracted LoRA files are under
  **Exported LoRA**. A delta to continue from is sent to the instance like a checkpoint to resume from.
- **Example configs:** `configs/acestep15-finetune-example.yaml` and `configs/stableaudio3-finetune-example.yaml`.

</details>

<details>
<summary>Measurements</summary>

Measured on an RTX 5090 (32 GB), 30 s clips, batch 1 (2026-12-02):

| Model | Trained weights | Window | Speed | Delta file |
| --- | --- | --- | --- | --- |
| ACE-Step 1.5 base (2B), attention | 604M in 192 layers | one window of 6.75 GiB (of 21.9 GiB available) | about 0.45 s per step | 1.2 GB |
| ACE-Step 1.5, base in int8 | the same | one window | about 0.45 s per step | 1.2 GB |
| Stable Audio 3 Small | 459M in 190 layers (2 Conv1d skipped) | one window of 5.1 GiB | about 0.36 s per step | 0.9 GB |

- Each save extracts the LoRAs on the CPU (about a minute for two ranks of ACE-Step 2B).
- Weights that do not fit one window (ACE-Step XL, Stable Audio 3 Medium, or a smaller card) rotate; a forced 3-window
  run rotated on schedule.
- Extracted ACE-Step and Stable Audio 3 files were checked against ComfyUI's own key map: every layer matched.
- A LoRA extracted from a fine-tune is the best low-rank approximation of the weight change. In one short comparison
  (ACE-Step 2B, 10 songs, 200 steps) the fine-tune at 1e-5 and a rank-64 LoRA at 1e-4 moved the renders toward the
  held-out songs by about as much (CLAP 0.36 to 0.52 and 0.55; the seed spread is about 0.04), so do not assume either
  is better.

</details>

## Training on vast.ai

The app can train on a GPU rented from [vast.ai](https://vast.ai) instead of this PC. The PC keeps the dataset, the
settings and the results; the instance only trains. Everything goes over ssh.

**You need**

- a vast.ai account with credit;
- its API key stored on this PC with `vastai set api-key <key>` (the Rent GPUs page shows how);
- an ssh key on that account (the app offers to add this PC's key);
- for Stable Audio 3, an `HF_TOKEN` in your vast.ai account's environment variables: the instance downloads the gated
  weights with it.

**What keeps costing money**

- Instances bill while they sit idle, and a stopped one still bills for its disk until you destroy it.
- *Leave it running*, and a rent from the Rent GPUs page without a run, have no timer that stops the machine.
- An instance you start by hand and then leave idle keeps billing until you stop it, as long as the app is open.
- The stop timer cannot see other work of yours on the machine (a terminal, Jupyter): leave the app open while you do
  that.

<details>
<summary>Renting and sending a run</summary>

- **Rent GPUs** lists offers with their hourly price, rents one from a confirmed click, and starts, stops or destroys
  this app's own instances. Before renting it reads the price again and refuses if it went up by more than 0.5%.
- **Send to vast.ai** (Train page, or the wizard's vast.ai switch) sends one run to an instance: one you pick or a new
  rental. One send runs per instance at a time.
- **The dialog shows:**
  - what goes up: the dataset, with its stems in `.rulz_stems/`; the encode cache stays here;
  - which settings change for the instance: paths become instance paths; the rights note and the held-out songs are
    pinned so they stay as on this PC;
  - what happens after the run (stop the instance, destroy it, or leave it running) and what it costs.
- **After-run stop or destroy** waits until every result is downloaded.
- **Safety stop:** an optional one on the instance itself stops it after a number of idle minutes in case this PC is off.
- **Install:** an instance without the Music Trainer gets it installed first (about 10 minutes, after a confirm), into
  `/workspace/RulzMusicTrainer` with its own Python environment. Rentals from this app use the RulZ Music Trainer
  template, which installs it on first boot.
- **Results:** the instance's run shows on the Monitor and its samples and scores on the Compare page while it trains.
  Logs, samples, the exported LoRA and checkpoints download into `<output folder>/<run name>/`, the same folder a run on
  this PC would use.
- **Stop** on the Monitor stops that run on the instance (it saves and exports first).
- **Stable Audio 3:** a send carries your licence acceptance from this PC (the dialog says so).
- **ssh key:** set `RULZMUSIC_VAST_KEY` to the private key's path if ssh's own choice is not the right one; that key's
  public half must then be the one on the account.

</details>

<details>
<summary>A machine this PC never reaches stops itself (0.23.0)</summary>

A machine rented with stop or destroy carries a timer in its own start-up.

- **When it stops:** this PC does not connect within the idle minutes of the dialog (never less than 30), because it went
  off or lost its connection right after the rent. The machine then stops itself and the send says so.
- **After the install:** once the Music Trainer is installed there, the safety stop above takes over.
- **Later starts:** the timer runs again each time such a machine is started later, for as long as this PC does not
  connect; **Keep running** switches it off for good.
- **What counts as connected:** the app is open and sees the machine.
- **What it never does:** it never stops a machine on which a RulZ trainer is working (a run, a race, dataset
  preparation, Try it), and it never destroys one.
- **What the dialogs say:** when there is no timer, when it cannot be added to your own vast.ai template, and when a
  stopped machine you start has none.
- **Machines RulZ AI Trainer rented:** this app switches nothing on or off there. That app's own timer stays, and knows
  that this PC is there while this app works on it.

</details>

<details>
<summary>Races on vast.ai</summary>

- **One instance:** with the Race group filled, **Send to vast.ai** sends the whole race to one instance (its runs one
  after another, as on this PC).
- **Split:** on the Fleet tab each run can go to its own instance, and they train at the same time.
- **Watching it:** the Monitor shows the race with its runs and a **Stop the whole race** button (the current run saves
  and exports first; the rest is cancelled); the Compare page groups a race's runs.
- **When it is finished:** only when every one of its runs is downloaded, so an after-run stop or destroy never comes
  between runs.

</details>

<details>
<summary>Favorite and ignored machines (0.13.0)</summary>

- **Favorite:** the star on an offer marks its machine as a favorite (listed first from then on).
- **Ignore** hides the machine from every later search. Both take an optional note.
- "N ignored · Show" brings hidden ones back with **Un-ignore**.
- **Your instances** has **Favorite** and **Ignore this machine** for a rented machine (it keeps running); the **vast.ai
  machines** card lists both.
- The lists are shared with every RulZ app that rents on vast.ai
  (`%APPDATA%\RulZ AI Tools Suite\vast-machines.json`).

</details>

<details>
<summary>Spend, daily budget and credit alert</summary>

**Spend** (Rent GPUs page) keeps a record of what vast.ai costs.

- **Where it comes from:** the account reads the page already makes once a minute, plus vast.ai's own billed charges,
  read at most every 15 minutes. Refresh works at most once a minute.
- **What it shows:** today, 7 and 30 days for the whole account, and tables per instance (7 days) and per run (30 days)
  for this app's own rentals only. An instance shared with RulZ AI Trainer is listed once and marked.
- **Alerts:** a **daily budget** and a **credit alert** (the credit would last fewer than N hours) send a notification;
  both are about the whole vast.ai account.
- **Gaps:** the record is kept in `~/.rulz_music_vast/ledger.jsonl`; while the WebUI is closed nothing is recorded, and
  the panel says how many hours it did not see.

</details>

<details>
<summary>Models from a Hugging Face bucket</summary>

- A template made with `MODEL_BUCKET=<namespace/name> scripts/vast/create_template_music.sh` gives its instances
  `RULZMUSIC_MODEL_BUCKET`.
- On first boot they sync that bucket into `/workspace/RulzMusicTrainer/models/bucket` in the background (log
  `models/bucket_download.log`, done when `models/bucket/.download_complete` exists).
- A private bucket needs `HF_TOKEN` in your vast.ai account's environment variables (never in the template).
- A run uses those files only when its model folders point there (`dit_dir`, `vae_dir`, `text_encoder_dir` for ACE-Step,
  `model_dir` for Stable Audio 3).
- Such a run keeps its sample and probe sets on the instance (Render on this PC needs the same model from Hugging Face on
  both sides).

</details>

### The Fleet tab

The **Fleet** tab shows every vast.ai instance with this app (found from your account, or joined by a send) and queues
runs and races over them. It never rents, starts, stops or destroys an instance; that is the Rent GPUs page and a send's
after-run step.

- **Remove and delete files** deletes a past run's folder on this PC: it asks first and names the folder, which goes to
  the Recycle Bin.
- **Reboot** restarts an instance's container; a running run is killed only if you choose that.
- **Watches only fire** while something looks at the fleet: this WebUI, or `scripts/vast/rulz_fleet.py daemon`.

<details>
<summary>Instances, queue, past runs and downloads</summary>

**Instances**

- Each card shows its GPU, price, free disk, installed version and its run with step, loss and latest probe scores.
- **Open WebUI** opens the instance's own WebUI through vast.ai's portal.
- **Update and restart its WebUI** brings the instance to the newest release.
- These, and **Reboot**, ask first. On an instance of RulZ AI Trainer, Reboot and Open WebUI are not offered.

**Fleet queue**

- **Add a run** takes the Train page's settings, a past run's or a settings file, plans it like a send (instance paths,
  rights and held-out songs pinned, the Stable Audio 3 licence) and queues it.
- The next waiting run goes to the first idle instance. A race can go whole to one instance or be split over the
  instances.
- Waiting runs can be moved, removed (asks first), paused or cleared.
- A past run whose dataset folder is not found on this PC asks for it.

**Past runs**

- Every run any instance ran, with its cost, state and last scores: **Download files** per kind, **Open folder**, **Run
  report**, **Compare**, **Forget this run** (the files stay) and **Remove and delete files**.
- Files are removed only from the output folder, never on a network drive, and nothing on the instance is touched.

**Automatic downloads**

- By default: logs and samples while a run trains, the exported LoRA when it ends, checkpoints never.
- Each kind can be changed, also per run.

</details>

<details>
<summary>Watches and events</summary>

- **A watch** raises an event when a number crosses a value.
- **From the run:** its loss, step or peak VRAM.
- **From the last probe set:** style drift, held-out similarity, lyric WER change, audio quality (PQ) or memorization
  flags. A score the run has not produced yet never fires.
- **From the machine:** free disk, GPU temperature, use or memory.
- **Optional:** only for jobs matching a name pattern or one instance, once per run or every time (Repeat).
- **The section** lists the watches with how often they fired, and the last 20 Fleet events. It says so when nothing
  looks at the fleet.

</details>

### Run report

**Run report** (Fleet tab, or `python -m rulzmusic.runreport <run folder>`) sums up a run in a picture and a PDF:
`<run>/report/<run>_report.png` and `<run>_report.pdf`.

<details>
<summary>What is in the report</summary>

- **Both** come from the run's own files: the settings that differ from the defaults, the loss, the probe scores as a
  table, spectrograms of the first and last scored step, the exports and the rights note.
- **The PDF adds** every setting, every score per probe and seed, the dataset with its captions (a run trained on this
  PC), the held-out songs and the log's warnings.
- **A race folder** gives its runs side by side, without picking a winner.

</details>

### Render on this PC

A run's sample songs and likeness probes take the rented GPU away from training while they render. **Render on this PC**
(on each instance's card on the Fleet tab) hands those sets to this PC's GPUs instead, so the instance keeps training.

- The same code version must run on both sides: update the instance (Fleet tab) after updating this app.
- It uses this PC's GPUs from when you turn the switch on until you turn it off or close the WebUI.
- YuE2 and HeartMuLa are not supported yet.

<details>
<summary>How it works</summary>

**Choosing GPUs**

- Pick one or several of this PC's GPUs (the list comes from `nvidia-smi`; GPUs are remembered by their UUID), then turn
  the switch on.
- With several GPUs the songs of each set are split between them, and a GPU that fails is left out while the others go
  on.

**The self-check**

- The helper downloads the same model (family and variant) into this PC's Hugging Face cache the first time.
- It then renders the step-0 probes with the untrained LoRA and compares them with the instance's own step-0 scores.
- Only when they agree does the instance start sending sets (the typical song within a CLAP distance of 0.02, the worst
  within 0.08; a different card renders slightly differently, a wrong model far more).

**When a set comes here**

- The instance only sends a kind of set when this PC renders one faster than such sets come due, so a slower PC card
  helps only when sets are far apart.
- Measured: an RTX 5060 Ti needs about 3 minutes for an 8-song probe set with its scores (an RTX 5090 about 45 s), so
  probe sets every 150 steps (about 2 minutes apart on a 5090) stay on the instance; a set every 400 steps or more would
  go to this PC.
- The instance always renders the first set (step 0) and the last one itself.

**When something goes wrong**

- If the helper is late, stops sending its heartbeat or returns something wrong, the instance takes the set back and
  renders it from the same weights; after two such misses it renders every set itself for the rest of the run.
- Nothing the helper does can stop or slow down training.

**When it is off**

- A run that uses its own model files (`dit_dir`, `vae_dir`, `text_encoder_dir` or `model_dir` set) keeps every set on
  the instance, because this PC would load a different model.
- `remote_render: off` in the settings does the same for any run.

Score rows say where each song was rendered (`rendered_on`).

</details>

<details>
<summary>RulZ AI Trainer on the same account</summary>

- **Kept apart:** the two apps keep their state apart (`~/.rulz_music_vast` and RulZ AI Trainer's `~/.rulz_vast`) and
  never take each other's instances. This app's rentals are labelled `rulz-music-...`, and RulZ AI Trainer 4.12.2 and
  newer skip them.
- **Sharing an instance:** the Music Trainer can install beside RulZ AI Trainer on one of its instances. It then always
  leaves that instance running after the run, never relabels it, and does not start a run while RulZ AI Trainer is
  training there.
- **An unlabelled instance** that belongs to neither app gets a `rulz-music-...` label after the install.

</details>

## Notifications and the end of the work

Get a text message when runs finish or fail, and let this PC sleep or shut down when all the work is done. Both can be
set only from a browser on this computer.

- **A channel URL is private:** anyone who knows an ntfy topic can read it.
- An address with a user name and password in it (`https://user:password@...`) is refused.
- **Rented vast.ai instances are not stopped** when this PC sleeps or shuts down. Use a send's after-run stop or destroy
  for those.

<details>
<summary>Notifications</summary>

**Notifications** (Settings page) sends short text messages to [ntfy](https://ntfy.sh) (a free push service with a phone
app), a Discord webhook or any JSON webhook. **Send a test** sends one message.

Each channel picks its events:

| Where | Events |
| --- | --- |
| This PC | A run finished, failed or stopped (a race sends one message with every run's result), everything finished, a power countdown started |
| vast.ai | A run done, failed or lost, an instance down, a watch that fired, a send that needs you |
| Spend | The daily budget and the credit alert |

- **The URL:** the page shows only its last 4 characters and it never appears in a log.
- **What a message holds:** run names, steps and instance numbers, never folder paths; a JSON webhook gets the title, the
  text and a few plain fields.

</details>

<details>
<summary>Launcher notifications</summary>

When a training or a race ends, the app also leaves a small job note for the RulZ AI Tools Suite launcher, which shows it
as a Windows notification and in its news list. It needs the launcher but no channel.

- **Which ones:** done or failed, here or on a vast.ai instance the Fleet follows; not one you stopped, not one under a
  minute.
- A race is one note with its done and failed runs.
- A note has no error text and no path.

</details>

<details>
<summary>When all work is done</summary>

This card on the Monitor page puts this PC to sleep, hibernates it, shuts it down or runs a command of yours once nothing
is left to do. All of this must be over:

- on this PC: a run, race, encode or preparation, a Try it render, a Compare export, Render on this PC;
- on vast.ai: a run training or starting, a run waiting in the Fleet queue, a send, an instance stop or destroy in
  progress, a download running or still due.

Anything it cannot read counts as not done.

- **Arm** it while work runs. Armed with nothing running, it waits for the next work to finish; it never acts on a
  state it found at start-up.
- When everything is done it checks that it **stays** done for 90 seconds (a race between two runs, a queue handing
  out the next run), then counts down 60 seconds on the card with **Cancel**. Work that starts again pauses it; it
  stays armed and starts over once all is done again. A countdown also starts over after the PC was asleep.
- It acts **once** and then goes back to Do nothing (saved before it acts, so a restart cannot repeat it).
- The card and the messages say how many of this app's instances are still rented and what they cost per hour. Rented
  instances do not hold it back.
- Set `RULZMUSIC_POWER_DRY_RUN=1` to try it: it then only logs what it would do.

</details>

## Rights

Train only on music you have the rights to use: your own work, music licensed to you for this, or public-domain
recordings. What you enter under **Rights** on the Dataset page is written into every LoRA trained on that folder.

## Command line

The WebUI starts the same trainer you can run yourself, from this folder with its `venv`:

```
python -m rulzmusic.train configs/acestep15-example.yaml
python -m rulzmusic.train my-run.yaml --encode-only
```

| Command | What it does |
| --- | --- |
| `python -m rulzmusic.train <config>` | Trains a run |
| `python -m rulzmusic.prepare <folder>` | Writes missing lyrics, captions, BPM and key |
| `python -m rulzmusic.prep.health <folder>` | The health check |
| `python -m rulzmusic.export_checkpoint <run folder> --step <n>` | Exports one checkpoint's LoRA, like Keep this one |
| `python -m rulzmusic.extract_finetune <delta>` | Makes LoRAs from a fine-tune's delta |
| `python -m rulzmusic.race <race folder>` | Runs a race the WebUI wrote |
| `python -m rulzmusic.runreport <run folder>` | Writes the run report |
| `python -m rulzmusic.publish <run> <lora file> <user/name>` | Uploads a LoRA to Hugging Face |
| `python webui.py` | Starts the WebUI |

**Careful:** `rulzmusic.publish` uploads at once, without a preview. Run it with `--dry-run <folder>` first: that only
writes what would be uploaded into the folder.

<details>
<summary>All options</summary>

| Command | Options |
| --- | --- |
| `rulzmusic.train` | `--encode-only` fills the cache and stops; `--check` only checks the config and prints one JSON line (nothing is created); `--job-dir <folder>` reports to a run folder, as the WebUI does |
| `rulzmusic.prepare`: what to make | `--lyrics auto`, `acestep`, `whisper` or `none`; `--captions acestep` or `none`; `--no-analysis` skips BPM, key and duration; `--stems`; `--lyrics-from mix` or `vocals`; `--duplicates`; `--timing` |
| `rulzmusic.prepare`: which songs | `--only <song> ...` (paths relative to the dataset folder); `--redo` prepares them again, even if done |
| `rulzmusic.prepare`: how | `--precision bf16` or `nf4` (default: nf4 below 24 GB of GPU memory); `--device cuda`, `cuda:N` or `cpu`; `--hf-cache-dir <folder>`; `--job-dir <folder>` |
| `rulzmusic.prep.health` | `--long-seconds <n>` notes songs longer than this (0 turns it off); `--json` |
| `rulzmusic.export_checkpoint` | `--step <n>` (required); `--name <name>` |
| `rulzmusic.extract_finetune` | `--rank 32 64` (default 64); `--out <folder>`; `--config <config>`; `--name <name>` |
| `rulzmusic.runreport` | `--pdf` or `--png` writes one format only |
| `rulzmusic.publish` | `--public` (default: private); `--samples` also uploads the step's sample renders; `--rights-note` also puts your rights note in the card; `--dry-run <folder>` |
| `webui.py` | `--port <n>` (7880); `--host <address>` (see [Opening it from another computer](#opening-it-from-another-computer)); `--open` opens the browser |

</details>

<details>
<summary>Example configs and rules</summary>

| File | What it is |
| --- | --- |
| `configs/acestep15-example.yaml` | Lists the settings |
| `configs/stableaudio3-example.yaml` | The same for Stable Audio 3; it downloads nothing until you set `license_accepted: true` after accepting both licences |
| `configs/yue2-example.yaml` and `configs/heartmula-example.yaml` | YuE2 and HeartMuLa |
| `configs/acestep15-finetune-example.yaml` and `configs/stableaudio3-finetune-example.yaml` | The same runs as full fine-tunes (see [Full fine-tune](#full-fine-tune)) |

- **The run's name** becomes a file name. One that cannot be a file name (for example with `/`, `:` or `?` in it, or over
  120 characters) is refused before the run starts.
- **Timesteps since 0.16.1:** an ACE-Step 1.5 config without `timestep_mode` trains with the model's own reference
  timesteps, as the WebUI and the example config always did (before, such a config fell back to logit-normal). A run
  resumed from an older checkpoint continues with reference timesteps; set `timestep_mode: logit_normal` under `train:`
  to keep the old behaviour.

</details>

### Continue an interrupted run

A LoRA, LoKr or DoRA run that was cut off can go on from its last checkpoint. The WebUI has no button for this; it takes
a config file.

1. Find the newest folder in `<run folder>/checkpoints/`, for example `checkpoint-002000`. It must hold a `state.json`.
2. Copy the run's config (`config.yaml` in the run folder of a WebUI run) and add this line at the top level:

```yaml
resume_from: D:/runs/my-style/checkpoints/checkpoint-002000
```

3. Run `python -m rulzmusic.train <your copy>`. Add `--job-dir <run folder>` to see it on the Monitor.
   If you had stopped the run, first delete the file `STOP` from its folder, or it stops again at once.

<details>
<summary>Good to know</summary>

- It trains on up to `steps`, which counts from the start of the first run: with `steps: 3000` it trains the last 1000.
  Raise `steps` to train a finished run for longer.
- Keep the model and adapter settings as they were. A checkpoint that does not fit them is refused.
- With the same `output_dir`, new checkpoints and the final LoRA go into the same run folder; the final LoRA replaces an
  earlier one of the same name.
- With probes on, it keeps the held-out songs, seeds and neutral caption of the run it continues.
- A full fine-tune cannot be continued this way: use *Continue from a delta* (see [Full fine-tune](#full-fine-tune)).

</details>

## What has been checked

Most of the app was run on rented RTX 5090s. **Not yet checked:**

| Part | What is still open |
| --- | --- |
| YuE2 and HeartMuLa | Checked with tests on a tiny model only (see [YuE2](#yue2) and [HeartMuLa](#heartmula)) |
| ComfyUI | The exported files load in ComfyUI's own loader; no song has been generated in ComfyUI with Stable Audio 3 files |
| 16 GB cards | XL with int8 trained inside a 15 GB limit; a real 16 GB card has not been used |
| vast.ai | Renting from the app, labelling an instance of neither app, the after-run stop or destroy, the safety stop on the instance, Update and Reboot from the Fleet tab |
| Render on this PC | Real rounds rendered on a Windows PC, and several GPUs at once |
| 0.11 | A message sent to a real ntfy topic or webhook, a watch firing on a real run, the sleep or shutdown actually happening, a real sleep and wake during a countdown, a bucket synced on a real instance |
| 0.19.0 | Weight average, Try it, strength sweep, section crops and Publish with real models on a GPU, the Try it page in a browser, a real upload to Hugging Face, and whether the weight average or section crops train better LoRAs |

<details>
<summary>Models, training and exports</summary>

- **Versions:** 0.20.0 adds YuE2 and 0.21.0 adds HeartMuLa.
- **Two model families:** ACE-Step 1.5 (2B and XL, base and sft; LoRA, LoKr and DoRA) and Stable Audio 3 (Small music,
  Small sound effects and Medium, base; LoRA and DoRA).
- **Stable Audio 3:** its measurements are in its section above. Its ComfyUI files were checked with ComfyUI's own loader
  on tiny weights.
- **ACE-Step, measured on a rented RTX 5090:** the training step matches ACE-Step's own training code, a LoRA changes
  what the model generates, and the exported file loads in ComfyUI with every key matched.
- **XL:** its model code matches the official code exactly (in float32) with all 829 weights loaded.

</details>

<details>
<summary>Preparing, probes, compare and races</summary>

- **Dataset preparation, stems and duplicate finding** were run on the same card. The BPM and key were checked only for
  plausibility, not against reference values. The stems were checked only by how closely vocals plus instrumental add
  back up to the song, not by listening.
- Probes and scores were run on the same card, including a resumed run. The lyric overlap part of the memorization
  check (30% of the sung 6-word runs) has not been measured.
- The Compare page was checked in a browser (synced playback, the A/B switch, blind mode and votes) with test runs.
- A two-run race, a race stopped during its first run, and Keep this one were run on a rented RTX 5090: the kept LoRA
  matched the run's own export exactly. Each kept checkpoint (one per scored step) takes about 66 MB of disk.

</details>

<details>
<summary>vast.ai and the Fleet tab</summary>

**Sends**, checked from the WebUI on a rented RTX 5090 that RulZ AI Trainer's template had set up:

- the install beside RulZ AI Trainer (which stayed untouched and unlabelled);
- an ACE-Step run to the end with its files downloaded and shown on the Monitor and Compare pages;
- an instrumental-stems run with stems made on this PC and stopped from the Monitor (its LoRA exported and downloaded);
- a Stable Audio 3 Small run to the end with the licence acceptance carried over (exports, licence and notice files
  downloaded).

**The Fleet tab**, checked on two rented RTX 5090s set up by this app's own template (both installed themselves on first
boot):

- both found from the account, and Open WebUI through the portal;
- a race split over the two instances (one run on each), and a whole race on a chosen instance;
- Stop the whole race during its first run (the rest cancelled, every run's files fetched);
- the downloads, a run report, and Remove and delete files into the Recycle Bin.

</details>

<details>
<summary>Render on this PC</summary>

**On a rented RTX 5090**, with the helper running on the instance's own GPU (the real helper, bridge and trainer code;
only its connection was local instead of over ssh):

- it loaded ACE-Step and the four scorers, and its self-check matched the instance's step-0 scores;
- the probe sets of steps 150, 300 and 450 went to it and came back rendered and scored (about 44 s each) while training
  went on; steps 0 and 600 rendered on the instance;
- from this PC, the bridge read a live run over ssh and the hashes of both sides matched.

**0.10.1, on a Windows PC with an RTX 5060 Ti** against a rented RTX 5090:

- the Fleet tab's switch, GPU picker and status, starting and stopping the helper, the first-time model download and
  loading all worked;
- 0.10.0's self-check refused every run (it judged the worst song against 0.02; the measured distances were 0.001 to
  0.020); 0.10.1's passes (typical 0.002, worst 0.020);
- the PC was too slow for its sets (see above), so no set was handed over;
- songs rendered on the PC score slightly differently from the instance's own (style similarity up to 0.0075 apart in the
  self-check), which can show in the style drift of the sets rendered there.

</details>

<details>
<summary>0.11 and 0.19.0</summary>

- **0.11** (notifications, watches, spend, the end-of-work action, models from a bucket) was checked with tests and in a
  browser on a test copy of the WebUI: the Notifications card, arming and disarming on the Monitor (in dry-run mode),
  adding and removing a watch, and the Spend panel reading a real vast.ai account.
- **0.19.0** (weight average, Try it, strength sweep, section crops, Publish to Hugging Face) was checked with tests on
  the CPU, with tiny models, fake transcripts and a fake Hugging Face.

</details>

## Run the tests

From this folder: `python -m pytest tests -q`. The tests run on the CPU.

## Licence

The app itself is MIT (see `LICENSE`). It includes model code from others, and downloads weights under their own terms:

| Part | Code | Weights | Folder |
| --- | --- | --- | --- |
| ACE-Step 1.5 | Apache-2.0 | MIT | `rulzmusic/families/acestep15/vendor/` |
| Stable Audio 3 | MIT | Stability AI Community License; its text encoder: Gemma Terms of Use | `rulzmusic/families/stableaudio3/vendor/` |
| YuE2 | MIT (Ostris, ai-toolkit) | CC BY-NC 4.0, **non-commercial** | `rulzmusic/families/yue2/vendor/` |
| HeartMuLa | Apache-2.0 | Apache-2.0 | `rulzmusic/families/heartmula/vendor/` |
| Demucs v4 (stems) | MIT (Meta) | No separate statement from Meta; its README calls Demucs MIT | `rulzmusic/prep/vendor/demucs/` |
| Audiobox Aesthetics (scores) | CC-BY-4.0 (Meta) | CC-BY-4.0 | `rulzmusic/scores/vendor/audiobox/` |

- Each folder holds a `NOTICE.md` or a `LICENSE` with the details.
- The app shows the Stable Audio 3 and YuE2 terms before the first download.
- Powered by Stability AI.
- The RulZ name and logo are not under the MIT licence (see `LOGO-NOTICE.md`).
