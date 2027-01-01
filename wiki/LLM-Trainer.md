# RulZ LLM Trainer

A LoRA trainer for local language models, with a WebUI. It is a sister app of RulZ AI Trainer and RulZ Music Trainer and
installs and runs on its own.

It trains LoRA adapters on one or two 16 GB NVIDIA cards, on Windows or Linux, and exports them for RulZ LLM Suite and
llama.cpp. It is built for long agent sessions.

- **Data:** the Reverse Engineering export of RulZ LLM Suite, or chats, writing or plain text.
- **Long samples:** up to 16,384 tokens a sample for an 8B model on a 16 GB card, with the base held in int8, 4 bit or
  bf16.
- **Two cards:** faster training, or a larger model. The cards may be different models.
- **Fit planner:** tells you before you start whether a setting fits your card or cards.
- **Safe to stop:** it measures a held-out loss while it trains and saves checkpoints you can resume from exactly.
- **Export:** a PEFT folder and a GGUF adapter.
- **Evaluation:** probe prompts, preference accuracy, blind A/B votes and Task scores (see
  [Evaluating a run](#evaluating-a-run)).

The app has six pages: **Data**, **Train**, **Monitor**, **Compare**, **Export** and **Settings**. Pictures of every page
are on the app's catalog page in the launcher.

## Install

You need:

- Python 3.12 or newer and an NVIDIA GPU.
- About 4 GB of downloads for the setup, plus the base model: Qwen3-8B is about 16 GB. Models come from Hugging Face the
  first time a run needs them, or from a folder on your disk.
- Git, for GGUF export. Without git, name a llama.cpp source folder in **Settings** (one with `convert_lora_to_gguf.py`).
  An engine folder that holds only programs is not enough.

Install it from the RulZ AI Tools Suite launcher, or by hand:

- **Windows:** double-click `install.bat`, then `run_webui.bat`.
- **Linux:** `./install.sh`, then `./run_webui.sh`.

The installer creates `venv\` and installs CUDA PyTorch, the requirements and the Liger kernels. With git it also fetches
llama.cpp's GGUF converter into `llama.cpp\`. If something goes wrong, run it again: it repairs what is there.

<details>
<summary>What the installer does, updates and repairs</summary>

- **PyTorch:** a CUDA build of PyTorch 2.14 or newer that is already in `venv\` is kept, so an update or a repair does not
  download it again. Pass an index URL as the first argument to choose another build, for example
  `install.bat https://download.pytorch.org/whl/cu130`. That always replaces PyTorch.
- **Python environment:** an install that was interrupted can leave `venv\` without pip. Run the installer again: it puts
  pip back, and makes the environment anew only when that fails.
- **llama.cpp:** a new version is downloaded next to the old one and replaces it only when it is complete. When an update
  fails, or git is missing, a `llama.cpp\` folder that works is kept.
- **Logits check on Linux:** when `git`, `cmake` and a C++ compiler are present, `install.sh` also builds llama.cpp's
  `llama-perplexity`, which the GGUF logits check needs. Without them it says so and GGUF export still works.
- **Logits check on Windows:** RulZ LLM Suite's llama.cpp engine folder already includes `llama-perplexity`.

</details>

## Start, stop and the port

The WebUI opens at `http://localhost:7890`.

| | Windows | Linux |
| --- | --- | --- |
| Start | `run_webui.bat` | `./run_webui.sh` |
| Another port | `run_webui.bat 8000` | `./run_webui.sh 8000` |
| Another host | `venv\Scripts\python webui.py --host <address> --port 8000` | `./run_webui.sh 8000 <address>` |
| Stop | **Quit** on the tray icon | Ctrl+C in the terminal |

**Warning:** with a host other than `127.0.0.1`, anyone who can reach the port can start training runs on this computer
and read its data folders. There is no password.

- **On Windows** the WebUI runs with an icon in the system tray (notification area) and no console window. Right-click
  the icon for **Open in browser**, **Open log** and **Quit**. The log is `logs\webui.log`.
- **On Linux** it runs in the terminal, which has to stay open.
- **Quit** asks first while a job is running, because it ends that job.

<details>
<summary>Console window on Windows, and port rules</summary>

To run the WebUI in a console window as before, start it with `run_webui.bat --console` or turn on **Show console
window** on its page in the launcher.

The port is a number from 1 to 65535. `run_webui.bat` refuses a port that is not a number and says so. The start scripts
take the port as a plain value; `--host` and `--port` are options of `webui.py` itself.

</details>

## A first LoRA

1. **Data:** choose the model (a Hugging Face repo id such as `Qwen/Qwen3-8B`, or a folder) and the files or folders to
   train on, then press **Check data**. No weights are loaded and no GPU is used.
2. **Train:** check the settings, press **Estimate fit** and then **Check fit on the GPU**, then press **Start training**.
3. **Monitor:** follow the loss, the held-out loss, the speed and the memory. **Stop** finishes the step, saves a
   checkpoint, exports and ends; **Resume** continues a stopped, failed or interrupted run from its newest checkpoint.
4. **Export:** pick a checkpoint and press **Export** for a PEFT folder and a GGUF adapter. **Copy GGUF to folder**
   puts the adapter where RulZ LLM Suite loads models from.

Training writes its own export at the end of a run, so step 4 is only needed to export another checkpoint.

<details>
<summary>What the checks show</summary>

- **Check data** reads the files with the model's tokenizer only. It shows how many rows it read, refused, kept, cut and
  dropped, how the split into train and held-out went, how many assistant turns will be trained, and a histogram of the
  sample lengths against your token limit.
- **Estimate fit** gives an instant estimate.
- **Check fit on the GPU** gives the real number: it loads the model and runs one step on the longest sample. Nothing is
  saved.

</details>

When a run ends, the launcher can tell you: see
[Job notifications](Settings-and-Launcher-Updates#job-notifications).

If a run was copied from another PC, the Monitor lists its checkpoints with a note ("not on this PC") for the ones whose
folders are missing, and the Export page says they cannot be exported. A fit check or an export that takes too long can be
ended with **Force stop**; nothing it had not finished is kept.

### Looking into the data

Below the result of **Check data** you can open every sample as training sees it, with the trained text marked. Filter by
file, train or held out, cut or whole, or a task ID, and see which rows were refused or cut and why.

For sessions exported from RulZ LLM Suite it also counts the trained turns that answered a tool result LLM Suite shortened
later: the model learns to answer there from text it can no longer see. The newest check's samples are kept in the app's
`data_inspection` folder on your PC, as plain readable data.

### Keeping the right checkpoint

A run keeps its newest checkpoints (**Checkpoints kept**, 3 by default) and deletes older ones. These stay as well:

- **Keep the best checkpoint** (Train page, on for new runs) keeps the one with the lowest held-out loss. When a new
  best is measured between two saves, it is saved there and then. That needs disk space for one more checkpoint.
- **Pin** on the Monitor and Export pages: a pinned checkpoint is never deleted by the run. When the list of pins cannot
  be read, the run deletes nothing.

Two more settings on the Train page, both off by default:

- **Stop early after** (4 is a good start) ends the run when that many held-out measurements in a row bring no
  improvement. The learning rate follows the planned steps either way, so the steps before that are the same with and
  without it. To go on after all, run the trainer's `--resume` on a config with it raised or off.
- **Also export the best checkpoint** writes a second export into `exports/` when the best checkpoint is not the last one.

The held-out loss needs held-out samples. Without them, keeping the best, stopping early and exporting the best do
nothing, and the training log says so.

### Queueing runs

**Add to queue** on the Train page keeps a run with its settings and starts it by itself once nothing else
uses the cards: no training, fit check, export or Task scores, and enough free memory, so it also waits for a model loaded
in another program. The **Run queue** card on the Monitor page shows what is waiting and why. There you can change the
order, remove runs (it asks first), pause the queue or press **Start anyway** when only the free memory is in the way.

- After a restart of the app the queue is paused until you press **Continue**. It also pauses after a run that vanished
  without a message, after three failed runs in a row, and when you stop a run and choose to pause.
- A run is held back when its data files changed or are gone, or when its name was taken in the meantime. The card says so
  and offers a way on. The runs behind it go on.
- The app must be running. While the queue is active, the PC is kept awake for a run that is about to start, and **Quit**
  asks first when runs are waiting. Only new runs can be queued, not resumes.

### Using settings again

- **Use these settings** on a run in the Monitor's list fills the Data and Train pages with that run's settings under a
  new run name. The Train page then lists what could not come along (a data file that is gone, for example).
- **Presets** on the Train page keep the model, longest sample, LoRA, training, memory, export and GPU settings under a
  name. They never change the data sources or the held-out settings.
- What you filled in on both pages is still there after the app restarts. **Reset to defaults** clears it.

### Continuing from an earlier run

**Continue from this run** on the Monitor page fills the form with that run's settings and starts the new run with its LoRA
instead of from the base model. Use it when you have new data and do not want to train everything from the start. The run
needs a complete checkpoint: without one the button is off, and the Run card says so.

- **Starting point** on the Train page shows the run and its checkpoint. The one with the lowest held-out loss is chosen; you
  can take another. **Start from the base model instead** undoes it.
- **All rows** (the default) trains every row in your data files except the held-out ones. Keep the old files on the Data page:
  training the old rows again protects against forgetting. **Only new rows** leaves out what the earlier run already trained.
- Rows the earlier run held out stay held out, and rows it trained are never held out, so the held-out loss keeps measuring
  text the LoRA has not seen. Only new rows are split.
- Rank, alpha, rsLoRA, layers and base weights stay as in the earlier run, as it is the same LoRA. Learning rate, epochs and
  the rest are free.
- Step 0 of the new run is the earlier run's adapter, not the base model. Its export is a whole adapter by itself.
- The earlier run is only read. The new run keeps a copy of what it needs in its `start` folder, so you can delete the earlier
  run once the new one has started. A queued run pins the checkpoint it starts from; unpin it when you no longer need it.

A run made before 0.14.0 has no list of its rows. The trainer then finds them again in that run's data files. If some are gone,
it refuses to continue, because the held-out loss could look better than it is. **Continue without this check** goes on anyway.

### Keeping the PC awake

The trainer, the fit check, the export and Task scores ask Windows not to go to sleep while they run. The screen may still
turn off, and closing a laptop lid or choosing Sleep still sleeps. Turn it off with **Keep the PC awake while a job
runs** in **Settings**, or on the command line with `RULZLLM_KEEP_AWAKE=0`.

## Settings of a run

The defaults suit an 8B model on a 16 GB card. The Train and Data pages write them as a YAML config into the run folder.

<details>
<summary>Every training setting, with its YAML key and default</summary>

**Data page**

| Setting | YAML key | Default | Meaning |
| --- | --- | --- | --- |
| Model | `model.path` | none | A Hugging Face repo id or a model folder |
| Revision (optional) | `model.revision` | empty (`main`) | The branch, tag or commit a new run starts on |
| File or folder, Kind | `data.sources` | none, `auto` | The files to train on (`path`) and their `kind` |
| (no field) | `data.detect` | `head` (`all` for new runs from the page) | How **auto** finds task IDs: in a file's first rows, or anywhere in it |
| Longest sample (tokens) | `data.max_tokens` | 16384 | The token limit of a sample, at least 256 |
| Longer sessions | `data.long_sessions` | `cut` | `cut`, `parts` (also trains the turns after the cut), `drop` or `middle` (drops middle turns) |
| Hold out one in | `data.held_out.every` | 8 | Holds out about 1 in this many tasks, documents or rows. 0 turns it off |
| Keep chats together | `data.held_out.stable` | off | Holds out whole chats, sessions and documents, with the ones that share text |
| Leave out exact copies | `data.duplicates` | `keep` | `drop` uses only the first of the samples that are the same |
| Held-out ids | `data.held_out.ids` | empty | Sample ids, task ids or document names to hold out as well. An id that matches nothing gives a warning |
| Window, Overlap (tokens) | `data.text_window`, `data.text_overlap` | 4096, 256 | How plain text is cut |

**Train page: Starting point**

| Setting | YAML key | Default | Meaning |
| --- | --- | --- | --- |
| Starting point | `start.run` | empty | The folder of an earlier run to continue from. Empty starts from the base model |
| Checkpoint | `start.step` | empty | Which checkpoint of it. Empty takes the best one |
| Rows to train | `start.data` | `all` | `new` leaves out rows the earlier runs already trained |
| Continue without this check | `start.unchecked` | off | Goes on although it is not known what the earlier run trained |

**Train page: LoRA**

| Setting | YAML key | Default | Meaning |
| --- | --- | --- | --- |
| Base weights | `model.base_format` | `int8` | `bf16`, `int8` or `4bit` |
| Rank | `lora.rank` | 16 | The size of the LoRA. Higher can learn more and needs more memory |
| Alpha | `lora.alpha` | 32 | The LoRA's strength: it is scaled by alpha / rank |
| rsLoRA | `lora.rslora` | off | Scales by alpha / square root of the rank instead |
| Layers, Module names | `lora.targets` | `all-linear` | All linear layers, or a list of module names such as `q_proj, v_proj` |
| Leave out | `lora.exclude` | empty | Module names to skip |

**Train page: Training**

| Setting | YAML key | Default | Meaning |
| --- | --- | --- | --- |
| Epochs | `train.epochs` | 2 | Passes over the data. A fraction such as 0.5 works, and 0 when **Maximum steps** is set |
| Maximum steps | `train.max_steps` | empty | Ends the run earlier when the epochs would take more steps |
| Tokens per step | `train.tokens_per_step` | 16384 | Whole samples are packed into a step up to this many tokens |
| Learning rate | `train.lr` | 0.0001 | How big each change is |
| Warmup steps | `train.warmup_steps` | 10 | The learning rate climbs over this many steps |
| Schedule | `train.schedule` | `cosine` | `cosine` or `linear` go down to 0; `constant` stays |
| Seed | `train.seed` | 1234 | Fixes the order of the data and the LoRA's start values |
| Held-out loss every (steps) | `train.eval_every` | 25 | Also measured at step 0 and at the end. 0: only at the end |
| Save every (steps) | `train.save_every` | 25 | A checkpoint, also at the end and on Stop. 0: only then |
| Weight decay | `train.weight_decay` | 0 | Pulls the LoRA's values towards 0 |
| Gradient clip | `train.max_grad_norm` | 1.0 | Limits how big one step's change can be. 0 turns it off |
| Checkpoints kept | `train.keep_checkpoints` | 3 | The newest ones are kept, older ones are deleted |
| Keep the best checkpoint | `train.keep_best` | off (on for new runs from the page) | The one with the lowest held-out loss stays too |
| Stop early after | `train.early_stop` | 0 | Ends the run after this many held-out measurements in a row without a new best. 0 turns it off |

**Train page: Memory and loss**

| Setting | YAML key | Default | Meaning |
| --- | --- | --- | --- |
| Memory limit (GiB) | `memory.vram_limit_gb` | 14.8 on the page, none in YAML | The most a card may use. Left out of the YAML: what the card has free |
| MLP tile (tokens) | `memory.tile_mlp` | 2048 | The MLP runs over slices of this many tokens. 0 turns it off |
| Block swap (layers) | `memory.block_swap` | 0 | Layers whose frozen weights wait in RAM |
| Activation offload | `memory.activation_offload` | on | Checkpointed layer inputs wait in RAM |
| Layers that keep activations | `memory.keep_blocks` | `auto` | Measured before step 1, or a fixed number |
| Loss kernel | `memory.loss` | `liger` | `liger` (fused, fastest) or `chunked` (fallback) |
| Loss chunk (tokens) | `memory.ce_chunk` | 1024 | The slice size of the chunked loss |

**Train page: GPUs, Evaluation and Export**

| Setting | YAML key | Default | Meaning |
| --- | --- | --- | --- |
| Mode | `gpus.mode` | `one` | `one`, `two_copies`, `split` or `train_helper` |
| Primary card, Second card | `gpus.devices` | `[0]` | Card numbers as `nvidia-smi` shows them, the primary first |
| Balance | `gpus.balance` | `auto` | Two copies only: `auto` or `even` |
| Split plan | `gpus.split_plan` | empty | Split only, for example `cuda:0=0-17;cuda:1=18-39`. Empty: by free memory |
| Probes file | `eval.probes` | empty | The prompts to answer |
| Probe every (checkpoints) | `eval.probe_every` | 1 | Answer at every Nth checkpoint |
| Max answer tokens | `eval.max_new_tokens` | 256 | 1 to 8192 |
| Preference pairs files | `eval.pairs` | empty | A list of `pairs.jsonl` files |
| Preference pairs every (steps) | `eval.pairs_every` | 0 | 0: at the held-out loss steps |
| Also write the GGUF adapter | `export.gguf` | on | At the end of training |
| Check the GGUF adapter | `export.logits_check` | on | The logits check after that export |
| Also export the best checkpoint | `export.best` | off | A second export, into `exports/`, when the best is not the last one |

`model.prepared_dir` (where the prepared base goes), `export.llama_cpp_dir`, `name` and `output_dir` are the other keys.

</details>

A setting the trainer cannot use is refused, and the message names its key (the WebUI names the field): an unknown key, a number that is not finite
(`.nan`, `.inf`), or a fraction where a whole number is needed (`rank: 4.7`; `4.0` is read as 4). Only
`train.max_grad_norm` may be `.inf`, which means no clipping.

## What it trains on

Each source is one file or folder, with a kind. **auto** reads the first rows and decides; a new
run also searches the whole file for task IDs.

| Kind | What it is |
| --- | --- |
| `re` | The Reverse Engineering export of RulZ LLM Suite (`train.jsonl`): long agent sessions with tools. A task is held out whole, so no task is split between train and held out. |
| `chat` | Chats: OpenAI `messages` rows (with optional `tools`), ShareGPT `conversations` rows and Alpaca `instruction` rows, also mixed in one file. A `.json` file holding one array of rows works too. |
| `sharegpt` | Only ShareGPT rows: `conversations` of `{from, value}`. |
| `alpaca` | Only Alpaca rows: `instruction`, `input` and `output`. |
| `writing` | The Writing export of RulZ LLM Suite. Its `pairs.jsonl` is counted but not trained yet (DPO is planned). |
| `text` | Plain `.txt` and `.md` files, or a folder of them, cut into windows with an overlap. Every token is trained. |

For chats and sessions only the assistant's turns are trained: reasoning, tool calls, answers and the end token.

A session longer than **Longest sample** is cut at the last assistant turn that fits (the default), split into
parts (see below), dropped, or has middle turns dropped, which loses context.

**Refused rows.** A row the trainer cannot use is left out, and **Check data** shows how many were refused and why.

<details>
<summary>Why a row is refused, and what it means for older runs</summary>

| Reason | Detail |
| --- | --- |
| Empty or missing answer | The last assistant turn of the row holds no text, reasoning or tool call. A blank turn earlier in a session is allowed. |
| Content that is not text | A message whose content is a number or an object, or holds pictures or sound. A tool's answer may be an object. |
| Tool-call arguments | They are not a JSON object. |
| Broken text | Half of an emoji, invalid JSON, or JSON nested too deeply to read. |
| File name that is not UTF-8 | In a folder of text files that file is left out. For the other kinds the check stops and asks you to rename the file. |

Versions before 0.9.7 trained rows with an empty, missing or non-text answer as empty answers. Leaving them out can change
the data's fingerprint, so an older run whose data had such rows cannot be resumed with this version. Start a new run
for it.

</details>

<details>
<summary>Turns left untrained: Not prefix-stable</summary>

The trainer renders each turn with the model's own chat template. A turn the template renders differently once later turns
follow (Qwen3 drops the reasoning of earlier turns, for one) cannot be trained from the whole session without
teaching the model something the template never shows it. It is left untrained and counted as **Not prefix-stable**
on the Data page.

</details>

<details>
<summary>How task IDs are found</summary>

With the format on **Auto**, a new run searches each whole file for task IDs, so an RE export merged behind other chats
keeps its tasks together when samples are held out. Runs made before 0.12.0 looked at the first 50 rows only and go on
doing so when you resume them. In a config of your own, set `data.detect: all`.

</details>

### The same rows in several exports

A new export of LLM Suite holds the old chats again, and a duplicated chat gives the same rows twice.

**Check data** says how many rows are exact copies of another one, how many samples come out the same, and which chats
went on after an earlier export. A copy has the same messages and tools, or the same document text.

Its title, rating, file and line do not count. Two switches on the Data page act on this. Both are off, so nothing
changes unless you turn them on:

- **Leave out exact copies** uses only the first of them. A row that brings a new task ID stays, and so does a row that only has
  the same ID as another one but other content. Rows left out are counted under **Refused**.
- **Keep chats together** holds out whole chats and sessions instead of single rows. A chat export has a row for each rated
  reply, so without it one chat can be trained and held out at once, and the held-out loss looks better than it is. Chats that
  share text stay together too. With a few dozen chats or more, nearly all stay on their side when you export again.
  - The held-out loss does not compare with runs made with the switch off, as other rows are held out.
  - Nothing is held out when all rows belong to one chat or share text. **Check data** says so.

### Training a long session in parts

With **Longer sessions** set to **Split into parts** (Data page), the turns after
the cut are trained too. The first part is the same sample as with the cut. Each later part has the start of the session,
the question being answered, a few earlier turns as context and the next turns, and every turn is trained once at most.
What came in between is not in the part. A question that makes the chat template hide earlier reasoning starts a new part.

- An epoch gets many more steps and takes longer, so **try 1 epoch first**. **Check data** shows how many samples the parts
  add. Memory use stays the same, as no part is longer than **Longest sample**.
- The held-out loss is measured on first parts only, so it can be compared with a run that cuts its sessions. Later parts
  of held-out sessions are not used.
- LLM Suite's chat export has one row for every rated reply. The later parts of such a row train only that reply and the
  tool calls that led to it, as the other rated replies have rows of their own.

## Models and base weights

| Model | State |
| --- | --- |
| Qwen3 (dense) | Tested on real weights: Qwen3-8B, Qwen3-14B |
| Gemma 4 (dense), Granite 4.1, Qwen3.6 (dense, hybrid) | Load and are tested on tiny test models only; not run on real weights yet |

MoE models, DPO and full fine-tuning are planned, not available yet.

The frozen base can be held as:

| Format | Size | Preparation |
| --- | --- | --- |
| **int8** (the default) | 8 bits a weight, about half of bf16 | Once on the CPU, about a minute for an 8B model |
| **4 bit** | The smallest | Once on the CPU, the same way |
| **bf16** | Full precision, two bytes a weight | None |

The LoRA factors and the optimizer stay in fp32 whichever base you pick.

**Choose the original model, not a quantized one.** A model that is already quantized (FP8, GPTQ, AWQ, bitsandbytes and so
on) is refused, because the trainer makes its own int8 or 4 bit base from the full weights.

<details>
<summary>Where a prepared base is kept</summary>

A prepared base is cached next to the model with a manifest of checksums, so a later run loads it directly. When its
files are damaged, the message names the folder to delete, and the next run prepares it again.

</details>

## Memory

The aim is 16,384 tokens a sample on a 16 GB card for an 8B model. Measured on an RTX 5060 Ti with 16 GB, with
Qwen3-8B and the default limit of 14.8 GiB:

| Base | Tokens a sample | Peak GPU memory |
| --- | --- | --- |
| int8 | 16,384 | 11.4 GiB |
| 4 bit | 16,384 | 9.3 GiB |
| int8 | 32,768 | 13.3 GiB |

With an int8 base and a rank 16 LoRA on every decoder layer, training ran at about 540 tokens a second at 16,384 tokens a
sample (27 to 28 seconds a step of that size).

The **Fit planner** on the Train page tells you which settings fit. Treat its estimate as an estimate, and press **Check fit
on the GPU** for a measured number.

<details>
<summary>What keeps the memory down</summary>

- **Memory limit (GiB)** on the Train page (14.8 on the page; `memory.vram_limit_gb` in YAML, where leaving it out means
  no cap) caps what the training process may take on each card, so the display and other programs keep their share. The
  Monitor shows memory as numbers against that limit.
- The MLP is cut into **tiles** of tokens, the checkpointed layer inputs wait in RAM (**Activation offload**), and the
  frozen weights of some layers can wait there too (**Block swap**).
- **Layers that keep activations** is measured before step 1 (**Auto**), at the length of your longest training sample: as
  many layers as the memory limit allows keep their activations instead of recomputing them, which is faster.
- If a step still runs out of memory, the trainer halves the number of kept layers and repeats the step. At zero it stops
  and says what to change.
- The loss is computed in a fused kernel (Liger) that never builds the full logits; a chunked fallback exists.

</details>

<details>
<summary>What the Fit planner answers</summary>

It estimates the peak per card for each base format and the chosen GPU mode from the model's configuration alone (no
weights, no GPU), shows Split's layer ranges and suggests a mode and setting that fit. **Check fit on the GPU** then
measures each card. The estimate has been compared with Qwen3-8B and Qwen3-14B.

</details>

## Two GPUs

It uses one or two NVIDIA cards in the same PC, on Windows or Linux. The two cards do not need to be the same model. Pick
the mode in the **GPUs** card on the Train page:

| Mode | In YAML | What it does | Use it when |
| --- | --- | --- | --- |
| **One card** | `one` | One card trains the whole model | You have one card, or want the other one free |
| **Two copies** | `two_copies` | Each card holds the whole model and trains its share of every step | The model fits each card on its own and you want speed |
| **Split model** | `split` | The model's layers are divided over both cards | The model does not fit one card, such as Qwen3-14B int8 at 16,384 tokens |
| **Train + helper** | `train_helper` | One card trains, the other answers probes and scores pairs | You want [evaluation](#evaluating-a-run) without pausing the training |

**Two copies needs at least two samples a step**, because whole samples go to a card. For samples of 16,384 tokens, set
**Tokens per step** to 2 x or 4 x that; the Train page warns when it is too low.

<details>
<summary>The other fields of the GPUs card</summary>

- **Primary** and **Second** card pickers, each showing the card's free memory.
- **Balance** (**auto** or **even**, Two copies only).
- **Split plan** (advanced manual layer ranges, Split only).

In the YAML config this is the `gpus` section: `gpus: {mode, devices, balance, split_plan}`, where `devices` are the
card numbers as `nvidia-smi` shows them and the first entry is the primary card.

</details>

<details>
<summary>How Two copies and Split model work</summary>

- **Two copies** puts a full copy of the model on each card and trains each card's share of every step's samples. With
  **auto** balance, the trainer measures each card's tokens per second and gives the faster card more samples. The LoRA
  gradients from both cards are added and one optimizer step is made, so the result is the same training as on one
  card, only faster. Use it when the model fits each card on its own.
- **Split model** divides one model's layers across both cards; the primary card also holds the embedding, the head and
  the loss. It fits a model about twice the size, but it is not faster because the cards take turns. Use it when the
  model does not fit one card, such as Qwen3-14B int8 at 16,384 tokens.

</details>

<details>
<summary>Tokens per step in Two copies</summary>

Whole samples go to a card, so a step needs at least two samples, and an even number
balances best. The RE sessions exported from RulZ LLM Suite at 16,384 tokens are about one sample per 16,384 tokens, so
the default `16,384` tokens per step leaves the second card idle; the Train page warns and suggests 2 x or 4 x the max
tokens. Raising tokens per step changes the training (bigger, fewer steps), so it applies to a new run and a resume
refuses a change.

</details>

<details>
<summary>Fit planner, Monitor, resume and the first steps</summary>

**Fit planner, Monitor and resume:** the Fit planner answers per card for the chosen mode (including Split's layer
ranges and a suggested mode), and **Check fit on the GPU** measures each card. The **Monitor** shows a table with one
row per card (role, layers, tokens per second, the last step's tokens and samples, step time, wait, memory against the
limit and kept layers) and a balance line. A **resume** may switch modes (One card, Two copies or Split) on the same
run; memory is measured again then.

**First steps of a run:** a card may run alone (the other waits) the first time it meets a new kind of sample length
while GPU kernels compile; this stops after a few steps. Models with linear-attention layers (Qwen3.5/3.6 hybrid) do
this on every new length in Two copies, so their first epoch is slower.

</details>

<details>
<summary>Measured runs</summary>

These were measured before version 0.9.6, which needs less memory.

- **Rented Linux box, 2 x RTX 5060 Ti 16 GB:** on Qwen3-8B int8 with RE sessions at 16k, Two copies gave the same losses
  as one card (held-out 1.4149 to 1.0832 vs 1.0831 after 20 steps) and ran 1.93x as fast when both cards worked (about
  990 instead of 515 tokens per second).

  Qwen3-14B int8 at 16k did not fit one card; in Split it trained at about 320 tokens per second (layers 0-16 on the
  first card, 17-39 on the second; about 13.8 and 12.7 GiB reserved), and its GGUF adapter passed the logits check.
- **Windows PC, RTX 5060 Ti + RTX 4060 Ti:** Qwen3-8B trained at about 375 tokens per second on one card; in Two copies
  with about five samples a step (81,920 tokens) it ran at about 620-650 tokens per second (about 1.7x), with the
  balancer measuring 376 vs 339 tokens per second and giving the 5060 Ti 53% of the tokens.

  Qwen3-14B in Split trained at about 228 tokens per second with either card as the primary. On Windows the same card
  trained about 27% slower than on the Linux rental (measured; cause not pinned down yet).
- **Small numeric differences:** the two cards do not compute exactly alike. The same sample's loss differed by about
  1% between an RTX 5060 Ti and an RTX 4060 Ti, and by about 0.5% between Windows and Linux on the same card model.
  That is rounding in the int8 kernels, not an error; runs on two cards stay within that range of one-card runs.

</details>

## Evaluating a run

A falling held-out loss says the model is learning the data, not that its answers are better. There are three ways to look
at the answers:

| Way | What you get |
| --- | --- |
| **Probes** | Your own prompts, answered at every checkpoint, to read or to vote on |
| **Preference accuracy** | How often the model finds the better of two answers more likely |
| **Task scores** | Practice tasks in RulZ LLM Suite, solved with and without your adapter |

None of them changes training: the data order, the random numbers and the optimizer are the same with or without them,
and a resume may change the evaluation settings.

**The Evaluation card on the Train page** sets what is measured.

<details>
<summary>The fields of the Evaluation card</summary>

- **Probes file** (optional): a JSONL file with `{id, prompt}` or `{id, messages}` per line, plus an optional
  `max_new_tokens` and, for Reverse Engineering sessions, `tools`. **Write probes here** saves a few prompts you type
  into a probes file for you.
- **Probe every (checkpoints):** answer the probes at every Nth checkpoint (default 1).
- **Max answer tokens:** the default answer length, 1 to 8192 (default 256); a probe may set its own. A probe whose
  prompt plus answer would not fit **Longest sample** is skipped and says why.
- **Preference pairs files** (optional) and **Preference pairs every (steps)**: 0 measures preference accuracy at
  the held-out loss steps.

In the YAML config this is the `eval` section: `eval: {probes, probe_every, max_new_tokens, pairs, pairs_every}`.

</details>

**Probes.** The base model answers each probe first (saved as step 0), then the LoRA of every checkpoint that is due.
Probes are answered when a checkpoint is saved, so **Save every (steps)** sets how often you get answers.

<details>
<summary>How probes are answered</summary>

- **The same answer every time:** each probe is answered with greedy decoding (always the most likely token), so a probe
  gives the same answer twice and never touches the training's random numbers.
- **The base model** answers with the LoRA switched off; no second model is loaded.
- **The answers** are in `<run>/probes/step-N.jsonl`: the text, the number of tokens, the time, and why it ended (the model
  stopped, it hit the length limit, it was skipped, or the card ran out of memory).
- **The prompts:** `probes/prompts.jsonl` keeps a copy, so the answers can be read later without the probes file.

</details>

**Preference accuracy.** Give it `pairs.jsonl` files from the Writing export of RulZ LLM Suite. You get the share of pairs
where the chosen answer is more likely than the rejected one. Pairs the run trained on are left out.

<details>
<summary>How pairs are scored</summary>

A row of `pairs.jsonl` is `{prompt, chosen, rejected, meta}`. For each pair the trainer adds up how likely the model finds
the chosen answer and the rejected one given the prompt, and counts the pair as right when the chosen answer is more
likely.

- **What you get:** the share of right pairs, the mean margin, and the same two numbers per token, so a long answer is not
  punished for being long.
- **When:** the base model is scored first (step 0) and then every `pairs_every` steps.
- **Which pairs:** a pair is only scored when the run did not train on its request. The trainer looks the request up in
  the run's own train and held-out split, leaves out requests the run trained on, and scores the held-out ones.
- **Pairs from somewhere else:** a request that is not in the run's data at all is scored and counted as evaluation only.
- **Refused:** pairs that are too long or that the chat template cannot render are refused and counted.
- **Where:** the numbers are in `<run>/preference/step-N.json`.

</details>

**Train + helper** needs two cards. The Primary card trains while the Second card answers the probes and scores the pairs of
each new checkpoint. The run never waits for it. In the other GPU modes the run pauses for the probes and pairs.

<details>
<summary>How the helper works</summary>

Pick **Train + helper** in the GPUs card. The helper is a separate process that loads the same base.

- **Checkpoints:** it copies a checkpoint's LoRA into its own memory before it uses it, so pruning old checkpoints cannot
  pull it out from under the helper. When it falls behind it skips to the newest checkpoint and notes which it skipped.
- **Pairs** are scored at checkpoints only in this mode (**Preference pairs every** is ignored).
- **If it crashes,** the run keeps going and says so.
- **When the run ends,** the helper gets a limited time to finish the checkpoint it is on. It also ends if the trainer's
  process disappears, so it never keeps the second card.

The other GPU modes run the probes and pairs on the training card between steps. The Monitor shows how long the run paused.

</details>

**The Monitor** shows an Evaluation card once there is something to show: a preference accuracy chart (the base model
as a dashed line), which checkpoints have probe answers, the helper's state, any skipped checkpoints, and how long the
run paused for evaluation.

**The Compare page** (in the top bar) has three tabs:

- **Probe answers** shows two checkpoints (or the base and a checkpoint) side by side for each probe. With **Blind mode**
  on, the sides are shuffled and hidden until you vote, then it tells you which was which.
- **Task scores** runs the base model on a set of practice tasks, then the base model plus your adapter on the same set,
  and shows both scoreboards side by side.
- **Runs** lays 2 to 5 runs side by side: their held-out loss in one chart, their best and last loss, and only the
  settings that differ. A loss can only be compared on the same held-out samples, so a run that held out others is left
  off the chart, with the reason.

<details>
<summary>Blind votes</summary>

The sides are shuffled for each probe. **Vote again** shows the probe once more in a new order, and **Undo last vote**
removes your last vote. Votes are kept in `<run>/votes.json` and tallied per pair of checkpoints; the latest vote for each
probe counts.

</details>

**Before you start Task scores:**

- RulZ LLM Suite 0.49.0 or newer must be open, with its [API server](LLM-Suite-Local-API-Server) on and a Reverse Engineering practice kit folder set.
- The GGUF adapter must be in the models folder RulZ LLM Suite reads (**Copy GGUF to folder** on the Export page), and
  the base model must be one of its models on this PC.
- Only one batch run can go on in RulZ LLM Suite at a time.
- Both runs use the context length from the model's load settings in RulZ LLM Suite. A practice task takes many tool
  rounds, so give the model more context if it fits your cards.

Below the scoreboards the page says **how much the result means**: a verdict (better, worse or too close to tell), and a
warning when the set holds tasks the run was trained on, because solving those again proves little.

<details>
<summary>How the verdict is made</summary>

The page looks up which tasks the run was trained on and groups the tasks into "Trained on", "Held out" and "Never in the
data". The verdict comes from an exact paired test over the tasks that were never in the data, or over all tasks when
there are none or it cannot tell. It needs p below 0.05, which takes at least 6 tasks that came out differently. A set of
only trained tasks says little about new ones: create a new set with another seed.

</details>

**Several adapters at once:** **Add another** compares up to 6 variants, each an adapter at a strength, with one run of the
base model: two checkpoints of a run, for example, or one adapter at strength 0.5 and 1. The page shows one table with
every variant beside the base.

<details>
<summary>The verdict with several adapters</summary>

The more variants you compare, the more likely one looks better by luck, so the bar for a verdict gets stricter: p below
0.05 divided by the number of variants, which takes 7 or 8 tasks that differ, not 6. A variant that fails is noted and
the next one goes on. **Stop** ends the whole comparison and keeps what is finished.

</details>

<details>
<summary>What you choose, and how tries count</summary>

You pick the base model, the exported GGUF adapter, a task set (or create a new one with tasks per family and a seed), the
tries per task and the minutes per task. The scoreboards show tasks solved out of tasks scored, the rate and a rate per
task family.

- **Context:** a try that fills the context ends as **Cut off** or without an answer. In a test, an 8B model with a
  16,384-token context ran out on an easy task after about 15 rounds.
- **Failed tries:** a try whose reply was cut off at the token limit (status `cutoff` in RulZ LLM Suite) counts as a failed
  try in both runs, like a wrong answer or a run out of time. Errors and stopped tries do not count and make the runs not
  comparable.
- **Comparable runs:** the two runs share one set, context length, tool-round limit and options. When they differ, or a
  run did not finish, the page shows the two apart with the reason. When they are comparable it also lists
  each try side by side: solved by both, by neither, only with the adapter or only without it.
- **Stop** lets the tries under way finish, then ends the run. A run that is stopped part-way cannot be continued from
  the trainer; start the comparison again on the same set.
- **The adapter** is never given to the base run, and RulZ LLM Suite never saves it in the model's settings.
- **The result** is written to `<run>/taskscores/<id>.json` after every poll, so you can follow it.
- **Small samples:** three tasks per family and two tries are a small sample, so the verdict is often "too close to tell".

</details>

<details>
<summary>Task scores on the command line</summary>

```bat
venv\Scripts\python -m rulzllm.taskscores <run folder> --model Qwen3-8B --adapter my-run-step75-lora-f32 --attempts 2
```

| Flag | Meaning |
| --- | --- |
| `--model M` | The base model: a RulZ LLM Suite model id, file name or part of it |
| `--adapter A` | The adapter's name in RulZ LLM Suite (the file name without `.gguf`), or the path of the GGUF file. Give it up to 6 times to compare several with one base run |
| `--set-id ID` | Score on this task set; without it, or with `--new-set`, a new set is generated |
| `--per-family N`, `--seed N` | For a new set: tasks per family (default 3) and its seed (default random) |
| `--attempts N` | Tries per task (default 2; also `--tries`) |
| `--minutes-per-task M` | A task still running after this long is stopped (default 30; also `--minutes`) |
| `--max-tasks N` | At most this many tasks per try, spread over the families (default all) |
| `--scale S` | The adapter's strength (default 1.0): once for all adapters, or once per `--adapter` |
| `--out FILE` | The comparison file (default `<run>/taskscores/<id>.json`) |
| `--no-verdict` | Leave out the check of the trained tasks and the verdict at the end |
| `--url`, `--api-key` | Where RulZ LLM Suite listens (default: read from its settings, else `http://127.0.0.1:1234`) |
| `--poll S` | Seconds between two looks at the run (default 5) |
| `--timeout S` | Seconds each run may take (default: its tasks' time limits plus 15 minutes) |

| `rulzllm.taskscores` exit code | Meaning |
| --- | --- |
| 0 | Done |
| 1 | Another error, or a wrong option |
| 2 | RulZ LLM Suite is not running |
| 3 | It does not know the model, the adapter or the set |
| 4 | Another run is going on in RulZ LLM Suite |
| 5 | A run did not finish (with several adapters: at least one of them) |

</details>

**Sample length speed.** `python -m rulzllm.bench_lengths config.yaml` measures how fast one card trains at different sample
lengths. It loads the model, so it needs a free card.

<details>
<summary>What it measures</summary>

It is a measurement, not a feature. It times a forward and backward pass on one card at sample lengths of 512, 1,024,
2,048, 4,096, 8,192 and 16,384 tokens (`--lengths` changes them; `--steps` timed passes after `--warmup` warm-up
passes), fits the times to see how much of a pass is fixed cost and how much grows with length, and reports tokens per
second and peak memory for each length.

With `--data` it also builds your data and estimates what packing short samples into full rows would save, and says
whether that is worth it. `--out` writes the JSON, `--device cuda:1` picks the card.

</details>

<details>
<summary>Measured: what a real run changed</summary>

On a rented 2 x RTX 5060 Ti box, a Qwen3-8B int8 LoRA trained in Two copies on agent sessions exported from RulZ LLM
Suite (190 steps of 32,768 tokens, about 1,000 tokens per second) took the held-out loss from 1.37 to 0.83. Its probe
answers changed from thinking until the 256-token limit (steps 0 and 20) to a short thought followed by a tool call
(from step 40).

One pass over a 16,384-token sample took 32 seconds on one card, and packing would have saved nothing on that data,
because nearly every session fills the row.

</details>

## Outputs

A run lives in a folder named after it in the output folder (set in **Settings**).

| File | What it holds |
| --- | --- |
| `config.yaml` | The settings the run started with |
| `start/` | For a run that continues from an earlier one: the LoRA it started with, and what the earlier runs trained |
| `data_rows.json` | Which rows the run trained and which it held out, by ids and hashes. No text |
| `status.json`, `train.log`, `console.log` | What the Monitor reads, the trainer's log and the process's own output |
| `checkpoints/step-N/` | The raw LoRA factors, the optimizer and schedule state, the random states and the position in the data: enough to resume exactly |
| `export/` | The trainer's own export: `peft/` (a PEFT adapter folder), `<name>-stepN-lora-f32.gguf` (a GGUF adapter) and the logits check results |
| `exports/step-N-<time>/` | The same, for each export you start on the Export page and for the best checkpoint. Each export gets a new folder, so nothing is overwritten |
| `pins.json` | The checkpoints you pinned |
| `data_cache/` | The built dataset, so a resume does not read the files again. A copy is kept [for other runs](#prepared-data) too |
| `probes/` | `step-N.jsonl` with the answers to the probes (`step-0.jsonl` is the base model) and `prompts.jsonl`, a copy of what each probe asked |
| `preference/` | `step-N.json` with the preference accuracy and the numbers for each pair |
| `helper.json`, `helper.log` | The evaluation helper's state and log (Train + helper only) |
| `votes.json` | Your blind votes from the Compare page |
| `taskscores/<id>.json` | One Task scores comparison, written while it runs |

**Only the newest 3 checkpoints are kept, plus the best and the pinned ones**; others are deleted while the run goes on.
Raise **Checkpoints kept** on the Train page (under **More**; `train.keep_checkpoints`) before you start if you want to
compare or export early ones. See [Keeping the right checkpoint](#keeping-the-right-checkpoint).

`logits_check.json` holds the latest result in its folder. `logits_check-stepN.json` keeps the result of each step.

**Resume** refuses a run whose data, model or relevant settings changed since the checkpoint, so it can never continue
silently on different tokens. You may switch the GPU mode or the cards (One card, Two copies, Split); memory is measured
again then.

<details>
<summary>Resuming a run on a Hugging Face model</summary>

A run on a Hugging Face model records the commit it trained on and resumes on that commit even after the repo moves on. A
resume is refused only when **Revision (optional)** names another commit, or the recorded commit can no longer be found
or downloaded. Use **Revision (optional)** to start a new run on a set branch, tag or commit.

</details>

**The logits check** compares llama.cpp with the trained model on a few prompts, to prove that the conversion to GGUF kept
the adapter's behaviour. It needs **about 5 GB of free RAM for an 8B model** and refuses to start without it; more free RAM
makes it faster. The switch on the Train and Export pages turns it off.

<details>
<summary>What the logits check does and does not prove</summary>

It compares llama.cpp (the base GGUF plus your GGUF adapter) with the trained model (the base plus the PEFT adapter, in
full precision on the CPU). It passes when the gap with the adapter is at most twice the gap llama.cpp has on the base
alone, and the adapter's own effect is far above that noise.

It does not prove that the adapter makes the model better at your task: the held-out loss falling is a sign of learning
the data, not of better answers, so try the adapter on real tasks.

It reads the base from disk one layer at a time. Most MoE models still load whole in full precision (4 GB per billion
parameters, plus a quarter).

</details>

<details>
<summary>The base GGUF cache (about 16 GB for an 8B model)</summary>

The check converts the base model to GGUF once and keeps it in a cache, about 16 GB for an 8B model. On Windows it is in
`%LOCALAPPDATA%\RulZ LLM Trainer\gguf-base`, on Linux in `~/.cache/RulZ LLM Trainer/gguf-base`. Set the environment variable
`RULZ_LLM_TRAINER_CACHE` to another folder to move it.

The cache keeps the 2 most recently used base models and deletes older ones, but never one used in the last 6 hours. The
Export page shows its size and has a **Clear GGUF cache** button (off while an export or a training run is going).

</details>

### Prepared data

Reading and tokenizing your data can take minutes. The result is kept in one folder, so after a data check, a fit check
or a run, the next fit check or run on the same data with the same model and data settings does not do that work again.
Only **Check data** always reads the files, because it also notes details of every row. On Windows the folder is
`%LOCALAPPDATA%\RulZ LLM Trainer\prepared-data`, on Linux `~/.cache/RulZ LLM Trainer/prepared-data`. Set the environment
variable `RULZ_LLM_TRAINER_CACHE` to another folder to move it.

It holds the text of your data as tokens and stays small by itself: at most 8 datasets and 2 GB (a larger dataset is not
kept there), and a dataset that was not used for 14 days is deleted the next time data is prepared. Deleting a run or your
data files does not delete it. You can delete the folder at any time; the data is then prepared again when it is needed.

A file of conversations of 8 MB or more is prepared by up to 6 processes at once, as far as the PC has the cores and the
free RAM (1 GB for each).

## Settings

The **Settings** page holds:

- **Look:** dark or light.
- **Output folder:** where run folders go. Empty means an `output` folder in the app's folder.
- **Keep the PC awake while a job runs:** on by default, Windows only, for jobs started after you save. The screen may
  still turn off.
- **llama.cpp folder:** used for the GGUF adapter. Empty means the `llama.cpp` folder the installer made, then RulZ LLM
  Suite's engine folder. **Check this folder** shows what was found
  (the converter scripts `convert_lora_to_gguf.py` and `convert_hf_to_gguf.py`, and `llama-perplexity`).
- **Models folder:** where **Copy GGUF to folder** starts. Empty means RulZ LLM Suite's own models folder.
- **This server:** the host and port, for reading only. See [Start, stop and the port](#start-stop-and-the-port).

<details>
<summary>Environment variables</summary>

| Variable | What it does |
| --- | --- |
| `RULZ_LLM_TRAINER_CACHE` | The folder for the base GGUF cache (in `gguf-base` inside it) and the [prepared data](#prepared-data) (in `prepared-data`). Set it to move both to another drive |
| `RULZ_LLAMA_PERPLEXITY` | The full path of the `llama-perplexity` program for the logits check |
| `RULZLLM_ALLOWED_HOSTS` | Extra host names the WebUI answers to while it listens on this PC only, separated by commas (for a reverse proxy or a hosts-file name). `*` turns the check off |
| `RULZLLM_EVAL_BATCH_PAIRS` | `0` scores the two answers of a preference pair one at a time |
| `RULZLLM_KEEP_AWAKE` | `0` lets Windows go to sleep while a job runs |
| `RULZ_BACKGROUND` | `1` starts the WebUI without opening a browser tab |

</details>

## Limits

- **Up to two cards.** More than two is not supported yet. `memory.vram_limit_gb` caps each card.
- **Split model limits:** Split does not combine with block swap yet (planned with 24-32B models), and refuses models
  with KV-shared layers (Gemma 4 E2B/E4B are small enough for Two copies or one card).
- **Train + helper** needs two cards. In the other GPU modes, probes and preference pairs run on the training card
  between steps, and the run waits for them.
- **Not run on a real card yet:** block swap. Train + helper and preference accuracy have been run in tests on the CPU
  only; probes, the GGUF export and Task scores have been run for real.
- Gemma 4, Granite 4.1 and Qwen3.6 are tested on tiny models only.
- **Still planned:** MoE models, DPO and full fine-tuning (later milestones).
- **Already quantized models** (FP8, GPTQ, AWQ and so on) cannot be the base.
- **rsLoRA** is folded into the weights when you export, so the PEFT and GGUF adapters are plain LoRA with the same
  behaviour. **DoRA and LoKr** are not offered, because llama.cpp cannot load them as GGUF adapters.

## Command line

Every page runs one of these, in the app's folder with its `venv`. A config is the YAML the Train page writes into the
run folder; `configs\qwen3-8b-re-example.yaml` is a commented example.

```bat
venv\Scripts\python -m rulzllm.train config.yaml
venv\Scripts\python -m rulzllm.train config.yaml --check
venv\Scripts\python -m rulzllm.train config.yaml --fit-check --out fit.json
venv\Scripts\python -m rulzllm.train config.yaml --resume
venv\Scripts\python -m rulzllm.prepare config.yaml --out report.json
rem The same, and also save every sample as text for the Data page
venv\Scripts\python -m rulzllm.prepare config.yaml --inspect data_inspection
venv\Scripts\python -m rulzllm.fitplan config.yaml
venv\Scripts\python -m rulzllm.export <run folder> --step 75 --gguf --check --out <folder>
venv\Scripts\python -m rulzllm.taskscores <run folder> --model <base model> --adapter <adapter>
venv\Scripts\python -m rulzllm.bench_lengths config.yaml --data --out bench.json
```

| Command | What it does |
| --- | --- |
| `train` | Trains |
| `train --check` | Checks the config and the data, loads no weights |
| `train --fit-check` | Runs one real step on the longest sample, trains and saves nothing |
| `train --resume` | Continues from the newest checkpoint |
| `prepare` | Writes the data report (what **Check data** shows) |
| `fitplan` | Estimates the memory, with no weights and no GPU |
| `export` | Writes the PEFT folder and the GGUF adapter |
| `taskscores` | Runs [Task scores](#evaluating-a-run) in RulZ LLM Suite |
| `bench_lengths` | Measures the speed by sample length |

On Linux, use `venv/bin/python` in place of `venv\Scripts\python`.

<details>
<summary>Export options and exit codes</summary>

Without `--out`, `rulzllm.export` writes a new `<run folder>/exports/step-N-<time>` folder, like the Export page, and
never touches the adapter the trainer wrote to `<run folder>/export`.

- `--step N` picks the checkpoint (default: the newest).
- `--gguf` writes the GGUF adapter without the check; `--check` runs the logits check too. With neither, the run's config
  decides.
- `--peft-dir FOLDER` exports a PEFT folder you already have instead of a checkpoint.

| `rulzllm.export` exit code | Meaning |
| --- | --- |
| 0 | Done (and the logits check passed, if it ran) |
| 1 | The export failed |
| 2 | The files were written but the logits check failed (also a wrong option) |

</details>

<details>
<summary>Run folder, card, stopping a run and the data cache</summary>

- `--job-dir` puts the run folder somewhere other than the config's `output_dir`.
- `--device cuda:1` picks a card in one-card mode. For two cards, set `gpus` in the YAML.
- To stop a run from outside the WebUI, create an empty file named `STOP` in the run folder. The trainer finishes the
  step, saves, exports and ends.
- The built dataset is cached in the run folder (`data_cache\`), so a resume starts without reading and tokenizing the
  files again, which takes minutes for a large export. A copy for other runs on the same data is kept in one folder: see
  [Prepared data](#prepared-data).

</details>

## Recent versions

- **0.15.8:** On the Monitor page the held-out loss no longer wraps: its step is on a line of its own. The empty band above
  **Progress** is gone. The Data page says "Longer than the longest sample allowed" where it said "Longer than max_tokens".
- **0.15.7:** Leaving **Settings** with unsaved changes by the browser's Back button, a reload or closing the tab now asks
  first. Before, only the links in the app asked.
- **0.15.6:** **Fixes from an audit of the screens.** **Settings** asks before you leave with changes you have not saved,
  and removing a run from the queue asks first. Error messages use the names you see on screen instead of configuration
  keys. The keyboard focus stays put after moving, removing, undoing and stopping, and dialogs and fields have names for
  screen readers. Hints and hover colours are easier to read, a long status line stays on the page and a chart label is no
  longer cut off.
- **0.15.5:** **Speed fixes from an audit.** Your data is prepared once: after a data check, a fit check or a run, the
  next fit check or run on the same data and settings takes the [prepared data](LLM-Trainer#prepared-data) from one
  shared folder. Loading 6.4 million tokens takes 1.6 s instead of 10.3 s of processor time.

  A file of conversations of 8 MB or more is prepared by several processes at once: a 20 MB file took 13.5 s instead of
  29 s with longer sessions split into parts, and about 6 s instead of 9 s with the default. Data of runs you already
  have is prepared once more after the update.

  The results of **Task scores** are redrawn only where something changed. (Times measured on a Linux server's processor
  with 4 cores.)

<details>
<summary>Versions 0.9.5 to 0.15.4</summary>

- **0.15.4:** Speed fixes from an audit. **Check data** answers a second or more sooner, ordinary chats of a few turns are
  prepared about a quarter faster, and the app starts a little faster. Data that was prepared before is prepared once more.
- **0.15.3:** Fixes from an audit of the screens. When **Continue from this run** is off, the page says why. Buttons, tick
  boxes and switches show when they have the keyboard, green and red messages are readable, icon buttons have names, and
  Enter saves a preset.
- **0.15.2:** Fixes from an audit. Long agent sessions are prepared faster and with about half the memory. On Windows, a virus
  scanner that still reads a new file no longer costs you the finished GGUF or the prepared model: the app waits for it, and
  keeps the older one if the new one can't be put in place.
- **0.15.1:** The app starts faster on Windows: its tray icon no longer waits about 2.5 seconds before starting the server.
- **0.15.0:** **Continue from an earlier run.**
  - **Continue from this run** on the Monitor page starts a new run with an earlier run's LoRA instead of the base model, for
    example when you have a newer export.
  - It trains all rows in your files, or **Only new rows**. Rows the earlier run held out stay held out, so the held-out loss
    stays honest.
  - The earlier run is not changed, and can be deleted once the new one has started.
- **0.14.0:** **See and leave out repeated rows, and an honest split for chat exports.**
  - **Check data** shows which rows are exact copies of another one, for example after joining an old and a new export.
    **Leave out exact copies** trains only the first of them. It is off by default.
  - **Keep chats together** puts all rows of a chat on one side of the held-out split. It is off by default.
  - Each run writes `data_rows.json`, which says which rows it trained and which it held out. It has no text in it.
- **0.13.0:** **Train long sessions in parts, and queue runs.**
  - **Split into parts**, a new choice for sessions over the limit, also trains the turns that a cut leaves out. It is off
    by default, and an epoch takes longer with it.
  - **Add to queue** keeps runs and starts them one after another when the cards are free. The Monitor page shows the
    queue. It stays paused after a restart until you press **Continue**.
  - The first resume of an older run reads its data files once more. The result is the same.
- **0.12.0:** **See what training sees, and compare runs.**
  - **Check data** opens every sample with the trained text marked, and lists the rows that were refused or cut.
  - **Runs**, a new tab on the Compare page, shows the held-out loss of up to 5 runs in one chart and the settings that
    differ between them.
  - Task IDs are found anywhere in a file, not only in its first 50 rows. This applies to new runs; old runs keep their
    data as it was.
  - The first resume of an older run reads its data files once more. The result is the same.
- **0.11.0:** **Keep the right checkpoint.**
  - **Keep the best checkpoint** (on for new runs) keeps the one with the lowest held-out loss, and **Pin** keeps any
    checkpoint you choose. The Monitor and Export pages mark both.
  - **Stop early after** ends a run once the held-out loss stops improving (off by default).
  - **Also export the best checkpoint** exports it beside the last one (off by default).
  - **Task scores** compares up to 6 adapters or strengths with one base run, with a stricter bar for the verdict.
  - Old runs resume as before and keep deleting checkpoints as they did.
- **0.10.0:** **Use settings again, and Task scores that say how much they mean.**
  - **Use these settings** on every run in the Monitor starts a new run from an earlier run's settings, and says what
    could not come along.
  - **Presets** on the Train page, and a **Reset to defaults** button. The Data and Train pages keep what you filled in
    after the app restarts.
  - **Task scores** shows which tasks the run was trained on, held out or never saw, and gives a verdict (better, worse or
    too close to tell) from a paired test. Comparisons you made earlier get it too.
  - **The PC stays awake during a job** on Windows. There is a switch for it in Settings.
  - **Epochs** can be 0 when **Maximum steps** is set.
  - Old runs resume as before: tests now check that against a run made by 0.9.6.
- **0.9.8:** **The logits check needs far less RAM, with the same numbers.** It reads the base from disk one layer at a time
  and no longer holds all of it in full precision, and llama.cpp no longer makes its own copy of the model in RAM: an 8B
  model now needs about 5 GB of free RAM, not 40. Most MoE models still load whole, as before.
- **0.9.7:** **Fixes from a stability audit.** Mistakes and damaged files are caught early, with a message that helps.
  - **Refused now:** a base that is already quantized (FP8, GPTQ, AWQ), config numbers that are not finite or not whole
    where they must be, and rows with an empty or non-text answer. An older run whose data had such rows may not resume.
  - **Install:** needs Python 3.12 or newer, repairs a `venv` without pip and keeps a working llama.cpp when an update
    fails. `run_webui.bat` refuses a port that is not a number.
- **0.9.6:** **Less GPU memory and less RAM, with the same results.** The old and the new version trained bit for bit the
  same weights in PyTorch's deterministic mode (Qwen3-8B with int8, 4bit and bf16 bases, and Two copies on two cards).
  - **GPU memory in a training step:** on an RTX 5060 Ti 16 GB with Qwen3-8B at 16,384 tokens the peak went from 12.6 to
    11.4 GiB with int8 and from 11.1 to 9.3 GiB with 4bit (2 kept layers), at the same speed. 32,768 tokens with int8 now
    fit under the default 14.8 GiB limit (13.3 GiB); before, that ran out of memory. **Auto** for the layers that keep
    activations uses the room that frees up.
  - **After training:** a run with probes or preference pairs now frees the model before the export, as other runs do.
  - **RAM for the data:** the prepared samples take about a third of the RAM (465 MiB before, 165 MiB now for 10 million
    tokens). Reading them from the data cache takes about a second longer for that amount. The data cache of an older
    run is built once more after the update; a resume still continues exactly.
  - **Reading JSONL:** a file is read line by line, no longer whole (a 185 MiB file took up to 1.4 GiB extra).
  - **Two GPUs:** with **Block swap**, two copies share one set of the swapped weights in RAM (3.6 GiB instead of 7.2 with 20 layers), and the helper of
    **Train + helper** no longer keeps its own copy of the data. The Fit planner's RAM figure follows.
- **0.9.5:** **Faster training when your samples are shorter than the token limit.** **Auto** for the layers that keep
  activations now measures at your longest training sample, not at the limit, so more layers fit.
  - **Speed:** on an RTX 5060 Ti 16 GB with Qwen3-8B int8 and a 16,384 limit, training ran 2 % faster with samples up to
    6,000 tokens and 4 % faster with samples up to 3,000. Samples close to the limit train as fast as before.
  - **Start-up:** measuring took 15 to 38 seconds longer in these tests, so a run of a few minutes gains nothing.
  - **Large LoRA ranks:** more GPU memory is kept free for the LoRA's own training state.

</details>

<details>
<summary>Older versions (0.9.4 and before)</summary>

- **0.9.4:** **Faster data checks, loading and Monitor.** The results are the same; only the time changes.
  - **Data:** building the data from long tool sessions is about 10 times faster (16 test sessions: 20 s before, 1.9 s
    now), also with **middle** for long sessions. The data cache of an older run is built once more after the update;
    a resume still continues exactly.
  - **Check data** starts about 2 seconds sooner.
  - **Loading:** the checksums of a prepared base's files are checked several files at a time, and preparing a base for
    the first time takes about half the time for int8 and a third for 4 bit.
  - **WebUI:** with dozens of runs in the output folder, Monitor, Compare and Export open several times faster, and the
    list of earlier runs no longer rebuilds itself every 5 seconds.
  - **Evaluation and export:** the logits check starts about 7 seconds sooner, preference pairs are prepared about 5
    times faster, and the base model's own answers (step 0) skip the unused LoRA math.
- **0.9.3:** **Quit really ends everything.** Quit in the tray icon menu now also ends a program that the app started
  while it was shutting down. Before, such a program could stay running after the app was gone.
- **0.9.2:** Fixes from an audit of the whole app.
  - **Data:** plain chats, Alpaca and ShareGPT rows and preference pairs work with Gemma 4 and Qwen3.6 (every row was
    refused before), and Gemma 4 tool sessions train every turn. Messages given as a list of text parts are read (Qwen3
    trained them as empty); rows with pictures or sound are refused. Repeated rows are never both trained and held out.
    One broken row no longer ends the run.
  - **Runs:** a damaged newest checkpoint is moved aside (`checkpoints/damaged-step-N`) and the resume uses the one
    before it. A checkpoint folder another program keeps open is waited for and never thrown away. A second trainer in
    the same run folder is refused, and the Monitor shows a run started from the command line as running.
  - **Prepared base:** `model.prepared_dir` never replaces a folder that holds other files. A full disk no longer ends
    the run, and probe answers stop at the end of the turn in every run.
  - **Two cards:** in Two copies a card that was slow for a moment gets samples again. The Fit planner says why a split
    plan is refused, and suggests one card when that fits.
  - **Export and Task scores:** the newest adapter is chosen first, an old logits check is not shown for a new adapter,
    an old adapter of the same name is not scored by mistake, and Stop works during the last try of the base run.
  - **Resuming older runs:** a run is refused when these fixes change its data: repeated rows that were on both sides,
    text parts, a `developer` message, same-named text files that share their beginning, mixed row formats in one
    `chat` file, and Gemma 4 or Qwen3.6 data with turns that were left out. Start a new run for those.
- **0.9.1:** **Starts behind a proxy again.** On a PC with an HTTP proxy set, the tray icon asked the proxy about this
  PC, took a free port for a taken one and did not start the app. It now asks this PC directly. A program on the port
  that is not a web server no longer stops the tray icon with an error.
- **0.9.0:** Testing without interrupting you: when a coding agent such as Claude starts the app to test it, it sets
  `RULZ_BACKGROUND=1`, and the app then opens no browser tab by itself. Started the usual way, nothing changes.
- **0.8.1:** **Stop and Quit always close the tray icon.** If the icon's right-click menu was open while the app was stopping, the app ended but its tray icon stayed, the launcher kept saying it was still running, and every later Stop was ignored. The tray now closes its menu and then itself.
- **0.8.0:** The launcher (1.43.0 or newer) tells you when a training run ends: a Windows notification and a line in its list.
  Runs you stopped are not reported, and the WebUI has to stay open until the run ends. See [Job notifications](Settings-and-Launcher-Updates#job-notifications).
- **0.7.0:** **Stop** in the launcher (1.39.0 or newer) asks the tray icon to quit, so it asks you first while a job is
  running.
- **0.6.0:** **Quit stops the app properly.** Tray **Quit** now asks the app to shut down on its own first and waits for it (up to 10 seconds) before it falls back to ending it by force, so the app can close its connections and clean up. Then it ends anything the app started that is still running.
- **0.5.0:** **Tray icon instead of a console window.** The app now runs with an icon in the system tray (notification area) instead of a console window on the taskbar. Right-click the icon for **Open in browser**, **Open log** and **Quit**; Quit asks first while a job is running (it ends that job), then stops the app and everything it started.

  Starting it a second time opens the browser instead of a second copy. Output goes to a log file in the app's `logs` folder. The launcher's **Show console window** switch (or `--console`) brings the console back. An install made before this version keeps the console until its next update.
- **0.4.0 (2026-12-13): Force stop and a tidy GGUF cache.** Force stop for a fit check or an export, with a confirm. The
  logits check's base GGUF cache keeps the 2 most recently used models, and the Export page shows its size with a Clear
  button.

  A command-line export without `--out` gets its own folder instead of replacing the trainer's adapter. Long
  conversations cut to their middle now train with Gemma-style templates that need strict user/assistant turns (those
  samples were dropped before). Preference evals score both answers of a pair together (faster; off for dynamic/LongRoPE
  models; `RULZLLM_EVAL_BATCH_PAIRS=0` turns it off), and the Monitor checks a job another WebUI started about 50 times
  faster on Windows.
- **0.3.1 (2026-12-13): fixes and speed-ups.** Stop pressed while a run is still starting now stops it (before, the run
  could delete the STOP file and keep going). Task scores survive a brief LLM Suite hiccup: status polls retry up to 5
  times instead of ending the run, and progress saves retry when Windows locks the file.

  Saving settings keeps changes made on other pages; a damaged settings or votes file is moved aside instead of crashing
  the page. Clearer messages for data files that are not UTF-8, and more robust format detection.

  Faster: repeat GGUF exports skip re-hashing the base model (about 19 s down to under 0.1 s on an 8B model), the Task
  scores page refreshes in about 5 ms, and the WebUI finds the GPU without loading torch when nvidia-smi answers.
- **0.3.0 (2026-12-07): evaluating a run.** Probe prompts answered at every checkpoint, preference accuracy on pairs the
  run did not train on, the Train + helper GPU mode (the second card evaluates while the first trains), an Evaluation
  card on the Monitor, and a Compare page with blind A/B votes and Task scores (the base model and the base plus your
  adapter on the same practice tasks in RulZ LLM Suite 0.49.0 or newer). Also `rulzllm.bench_lengths`, a speed
  measurement by sample length.
- **0.2.1 (2026-12-07): tests only.** Nothing changes in the app. The tests that compare a tiled MLP with the plain
  model now compare in float64, so they give the same result on every CPU. In fp32 the result depended on the CPU
  of the machine running them, and one test failed on some build machines and passed on others.
- **0.2.0 (2026-12-05): two cards.** Two GPUs in one PC on Windows or Linux, including mismatched cards: Two copies
  with automatic token balancing for speed, and Split model for larger models such as Qwen3-14B int8 at 16k. Adds a
  per-card Fit planner and fit check, a per-card Monitor table with balance line, resume across GPU modes, and Linux
  `install.sh` building `llama-perplexity` for the GGUF logits check.
- **0.1.0 (2026-12-03): first release.**
  - The WebUI with five pages (Data, Train, Monitor, Export, Settings); LoRA on one 16 GB card for Qwen3, Gemma 4,
    Granite 4.1 and Qwen3.6 with an int8, 4 bit or bf16 base; RE, chat, writing and text data with a data check; the Fit
    planner (estimate and a real check on the GPU); held-out loss, checkpoints, exact resume and Stop; PEFT and GGUF
    export with the logits check against llama.cpp; a dataset cache; `model.revision` pin; the launcher entry.
  - Qwen3-8B is tested on real weights on a rented Linux card; Windows GPU training is not verified.

</details>
