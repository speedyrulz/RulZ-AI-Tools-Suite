# RulZ LLM Trainer

A LoRA trainer for local language models, with a WebUI. It is a sister app of RulZ AI Trainer and RulZ Music Trainer and
installs and runs on its own.

It trains LoRA adapters on one or two 16 GB NVIDIA cards (on Windows or Linux, including mismatched cards), and
it is built for long agent sessions: you give it the Reverse Engineering export of RulZ LLM Suite (or chats, writing or
plain text), pick a base model, and it trains at up to 16,384 tokens a sample with a base held in int8, 4 bit or bf16.
It measures a held-out loss while it trains, saves checkpoints you can resume from exactly, and exports a PEFT folder
and a GGUF adapter that RulZ LLM Suite and llama.cpp load. A Fit planner tells you before you start whether a setting
fits your card or cards. It also evaluates a run: fixed probe prompts answered at every checkpoint, preference accuracy
on pairs the run did not train on, blind A/B votes, and Task scores in RulZ LLM Suite (see
[Evaluating a run](#evaluating-a-run)).

The app has six pages: **Data**, **Train**, **Monitor**, **Compare**, **Export** and **Settings**. The WebUI opens at
`http://localhost:7890`. Pictures of every page are on the app's catalog page in the launcher.

## Install

Install it from the RulZ AI Tools Suite launcher, or by hand:

- **Windows:** double-click `install.bat`. It creates `venv\`, installs CUDA PyTorch (pass an index URL as the first
  argument to choose one), the requirements and the Liger kernels, and fetches llama.cpp's GGUF converter into
  `llama.cpp\` with git. A CUDA build of PyTorch 2.14 or newer that is already in `venv\` is kept. Then double-click
  `run_webui.bat` (optional first argument: port).
- **Linux:** `./install.sh`, then `./run_webui.sh`. When `git`, `cmake` and a C++ compiler are present, `install.sh`
  also builds llama.cpp's `llama-perplexity` (needed by the GGUF logits check); without them it says so and GGUF export
  still works. On Windows, RulZ LLM Suite's llama.cpp engine folder already includes `llama-perplexity`.

You need Python 3.12 and an NVIDIA GPU. Setup downloads about 4 GB. Git is optional: without it the GGUF export looks for
a llama.cpp folder you name in **Settings**, or the one RulZ LLM Suite already has. Base models come from Hugging Face
the first time a run needs them (Qwen3-8B is about 16 GB), or from a folder on your disk.

The WebUI runs with an icon in the system tray (notification area) and no console window. Right-click the icon for **Open in browser**, **Open log** and **Quit**. **Quit** asks first while a job is running, because it ends that job. The log is `logs\webui.log`. To run the WebUI in a console window as before, turn on **Show console window** on its page in the launcher or start it with `run_webui.bat --console`.

## A first LoRA

1. **Data:** choose the model (a Hugging Face repo id such as `Qwen/Qwen3-8B`, or a folder) and the files or folders to
   train on, then press **Check data**. It reads the files with the model's tokenizer only (no weights, no GPU) and shows
   how many rows it read, refused, kept, cut and dropped, how the split into train and held-out went, how many assistant
   turns will be trained, and a histogram of the sample lengths against your token limit.
2. **Train:** check the settings, press **Estimate fit** for an instant estimate and **Check fit on the GPU** for the real
   number (it loads the model and runs one step on the longest sample; nothing is saved), then press **Start training**.
3. **Monitor:** follow the loss, the held-out loss, the speed and the memory. **Stop** finishes the step, saves a
   checkpoint, exports and ends; **Resume** continues a stopped, failed or interrupted run from its newest checkpoint.
4. **Export:** pick a checkpoint and press **Export** for a PEFT folder and a GGUF adapter. **Copy GGUF to folder** puts
   the adapter where RulZ LLM Suite loads models from.

Training writes its own export at the end of a run, so step 4 is only needed to export another checkpoint. If a run was
copied from another PC, the Monitor lists its checkpoints with a note ("not on this PC") for the ones whose folders are
missing, and the Export page says they cannot be exported.

**Looking into the data.** Below the result of **Check data** you can open every sample as training sees it, with the
trained text marked. Filter by file, train or held out, cut or whole, or a task ID, and see which rows were refused or
cut and why. For sessions exported from RulZ LLM Suite it also counts the trained turns that answered a tool result
LLM Suite shortened later: the model learns to answer there from text it can no longer see. The newest check's samples
are kept in the app's `data_inspection` folder on your PC, as plain readable data.

**Keeping the right checkpoint.** A run keeps its newest checkpoints (**Checkpoints kept**, 3 by default) and deletes older
ones. These stay as well:

- **Keep the best checkpoint** (Train page, on for new runs) keeps the one with the lowest held-out loss. When a new
  best is measured between two saves, it is saved there and then. That needs disk space for one more checkpoint.
- **Pin** on the Monitor and Export pages: a pinned checkpoint is never deleted by the run. When the list of pins cannot
  be read, the run deletes nothing.

**Stop early after** (Train page, off by default; 4 is a good start) ends the run when that many held-out measurements in
a row bring no improvement. The learning rate follows the planned steps either way, so the steps before that are the same
with and without it. To go on after all, run the trainer's `--resume` on a config with it raised or off.
**Also export the best checkpoint** writes a second export into `exports/` when the best checkpoint is not the last one.
The held-out loss needs held-out samples; without them these three do nothing, and Check data and the log say so.

**Queue runs.** **Add to queue** on the Train page keeps a run with its settings and starts it by itself once nothing else
uses the cards: no training, fit check, export or Task scores, and enough free memory, so it also waits for a model loaded
in another program. The **Run queue** card on the Monitor page shows what is waiting and why. There you can change the
order, remove runs, pause the queue or press **Start anyway** when only the free memory is in the way.
- After a restart of the app the queue is paused until you press **Continue**. It also pauses after a run that vanished
  without a message, after three failed runs in a row, and when you stop a run and choose to pause.
- A run is held back when its data files changed or are gone, or when its name was taken in the meantime. The card says so
  and offers a way on. The runs behind it go on.
- The app must be running. While the queue is active, the PC is kept awake for a run that is about to start, and **Quit**
  asks first when runs are waiting. Only new runs can be queued, not resumes.

**Using settings again.** **Use these settings** on a run in the Monitor's list fills the Data and Train pages with
that run's settings under a new run name; the Train page then lists what could not come along (a data file that is
gone, for example). **Presets** on the Train page keep the model, longest sample, LoRA, training, memory, export and
GPU settings under a name; they never change the data sources or the held-out settings. What you filled in on both
pages is still there after the app restarts, and **Reset to defaults** clears it.

The trainer, the fit check, the export and Task scores ask Windows not to go to sleep while they run. The screen may still
turn off, and closing a laptop lid or choosing Sleep still sleeps. Turn it off with **Keep the PC awake while a job
runs** in **Settings**, or on the command line with `RULZLLM_KEEP_AWAKE=0`.

## What it trains on

Each source is one file or folder, with a kind. **auto** reads the first rows and decides.

| Kind | What it is |
| --- | --- |
| `re` | The Reverse Engineering export of RulZ LLM Suite (`train.jsonl`): long agent sessions with tools. A task is held out whole, so no task is split between train and held out. |
| `chat` | Chats: OpenAI `messages` rows (with optional `tools`), ShareGPT `conversations` rows and Alpaca `instruction` rows. A `.json` file holding one array of rows works too. |
| `writing` | The Writing export of RulZ LLM Suite. Its `pairs.jsonl` is counted but not trained yet (DPO is planned). |
| `text` | Plain `.txt` and `.md` files, or a folder of them, cut into windows with an overlap. Every token is trained. |

For chats and sessions only the assistant's turns are trained (reasoning, tool calls, answers and the end token). A turn
that the model's chat template renders differently once later turns follow cannot be trained from the whole session, so
it is left untrained and counted as **Not prefix-stable** on the Data page. A row whose tool-call arguments are not a JSON
object is refused with that reason. A session longer than **Longest sample** is cut at the last assistant turn that fits
(the default), split into parts, dropped, or has middle turns dropped, which loses context.

**Task IDs.** With the format on **Auto**, a new run searches each whole file for task IDs, so an RE export merged behind
other chats keeps its tasks together when samples are held out. Runs made before 0.12.0 looked at the first 50 rows
only and go on doing so when you resume them. In a config of your own, set `data.detect: all`.

**Training a long session in parts.** With **Longer sessions** set to **Split into parts** (Data page), the turns after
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

The frozen base can be held as **int8** (the default; prepared once on the CPU and cached), **4 bit** (the smallest) or
**bf16**. The LoRA factors and the optimizer stay in fp32 whichever you pick.

## Memory

The aim is 16,384 tokens a sample on a 16 GB card for an 8B model. Measured on a rented RTX 5060 Ti with 16 GB:
Qwen3-8B with an int8 base and a rank 16 LoRA on every decoder layer, trained at 16,384 tokens, peaked at 12.6 GiB
allocated under a limit of 14.8 GiB, at about 540 tokens a second.

- **Memory limit (GiB)** on the Train page (default 14.8, `memory.vram_limit_gb` in YAML) caps what the training
  process may take on each card. The Monitor shows memory as numbers against that limit.
- The MLP is cut into tiles, the checkpointed layer inputs wait in RAM (**Activation offload**), and the frozen weights
  of some layers can wait there too (**Block swap**).
- **Layers that keep activations** is measured before step 1 (**Auto**), at the length of your longest training sample.
  If a step still runs out of memory, the trainer
  keeps one layer fewer and repeats the step; at zero it stops and says what to change.

The **Fit planner** estimates the peak per card for each base format and the chosen GPU mode from the model's
configuration alone (no weights, no GPU), shows Split's layer ranges and suggests a mode and setting that fit; **Check
fit on the GPU** then measures each card.

## Two GPUs

It uses one or two NVIDIA cards in the same PC, on Windows or Linux; the two cards do not need to be the same
model. On the Train page, the **GPUs** card sets Mode (**One card**, **Two copies**, **Split model**, or **Train +
helper**, described under [Evaluating a run](#evaluating-a-run)), primary and
second card pickers showing free memory, **Balance** (**auto** or **even**, Two copies only) and an advanced manual
split plan (Split only). In YAML this is `gpus: {mode, devices, balance, split_plan}`, where `devices` are the card
numbers as `nvidia-smi` shows them and the first entry is the primary card.

- **Two copies** puts a full copy of the model on each card and trains each card's share of every step's samples. With
  **auto** balance, the trainer measures each card's tokens per second and gives the faster card more samples. The LoRA
  gradients from both cards are added and one optimizer step is made, so it is the same training as on one card, only
  faster. Use it when the model fits each card on its own.
- **Split model** divides one model's layers across both cards (the primary also holds the embedding, the head and the
  loss). It fits a model about twice the size, but it is not faster because the cards take turns. Use it when the model
  does not fit one card, such as Qwen3-14B int8 at 16,384 tokens.

**Tokens per step in Two copies:** whole samples go to a card, so a step needs at least two samples, and an even number
balances best. RE sessions exported from RulZ LLM Suite at 16,384 tokens are about one sample per 16,384 tokens, so the
default 16,384 tokens per step leaves the second card idle; the Train page warns and suggests 2 x or 4 x the max
tokens. Raising tokens per step changes the training (bigger, fewer steps), so it applies to a new run and a resume
refuses a change.

**Fit planner, Monitor and resume:** the Fit planner answers per card for the chosen mode (showing Split's layer ranges
and suggesting a mode), and **Check fit on the GPU** measures each card. The **Monitor** shows a table with one row per
card (role, layers, tokens per second, the last step's tokens and samples, step time, wait, memory against the limit
and kept layers) and a balance line. A **resume** may switch modes (One card, Two copies or Split) on the same run;
memory is measured again then.

**First steps of a run:** a card may run alone (the other waits) the first time it meets a new kind of sample length
while GPU kernels compile; this stops after a few steps. Models with linear-attention layers (Qwen3.5/3.6 hybrid) do
this on every new length in Two copies, so their first epoch is slower.

**Measured runs:**

- **Rented Linux box, 2 x RTX 5060 Ti 16 GB:** on Qwen3-8B int8 with RE sessions exported from RulZ LLM Suite at 16k,
  Two copies gave the same losses as one card (held-out 1.4149 to 1.0832 vs 1.0831 after 20 steps) and ran 1.93x as
  fast when both cards worked (about 990 instead of 515 tokens per second). Qwen3-14B int8 at 16k did not fit one card;
  in Split it trained at about 320 tokens per second (layers 0-16 on the first card, 17-39 on the second; about 13.8
  and 12.7 GiB reserved), and its GGUF adapter passed the logits check.
- **Windows PC, RTX 5060 Ti + RTX 4060 Ti:** Qwen3-8B trained at about 375 tokens per second on one card; in Two copies
  with about five samples a step (81,920 tokens) it ran at about 620-650 tokens per second (about 1.7x), with the
  balancer measuring 376 vs 339 tokens per second and giving the 5060 Ti 53% of the tokens. Qwen3-14B in Split trained
  at about 228 tokens per second with either card as the primary. On Windows the same card trained about 27% slower
  than on the Linux rental (measured; cause not pinned down yet).
- **Small numeric differences:** the two cards do not compute exactly alike. The same sample's loss differed by about
  1% between an RTX 5060 Ti and an RTX 4060 Ti, and by about 0.5% between Windows and Linux on the same card model.
  That is rounding in the int8 kernels, not an error; runs on two cards stay within that range of one-card runs.

## Evaluating a run

A falling held-out loss says the model is learning the data, not that its answers are better. The app has ways to
look at the answers. None of them changes training: the data order, the random numbers and the optimizer are the same
with or without them, and a resume may change the evaluation settings.

**The Evaluation card on the Train page** sets what is measured (the `eval` section in YAML:
`eval: {probes, probe_every, max_new_tokens, pairs, pairs_every}`):

- **Probes file** (optional): a JSONL file with `{id, prompt}` or `{id, messages}` per line, plus an optional
  `max_new_tokens` and, for Reverse Engineering sessions, `tools`. **Write probes here** saves a few prompts you type
  into a probes file for you.
- **Probe every (checkpoints):** answer the probes at every Nth checkpoint (default 1).
- **Max answer tokens:** the default answer length, 1 to 8192 (default 256). A probe whose prompt plus answer would not
  fit **Longest sample** is skipped and says why.
- **Preference pairs files** (optional) and **Preference pairs every (steps)**. 0 measures preference accuracy at the
  held-out loss steps.

**Probes.** Each probe is answered with greedy decoding (always the most likely token), so a probe gives the same
answer twice and never touches the training's random numbers. The base model answers first (the LoRA switched off),
saved as step 0, then the LoRA of every checkpoint that is due. Probes are answered when a checkpoint is saved, so
**Save every (steps)** sets how often you get answers.

**Preference accuracy.** Give it `pairs.jsonl` files from the Writing export of RulZ LLM Suite. For each pair the
trainer adds up how likely the model finds the chosen answer and the rejected one, and counts the pair as right when the
chosen answer is more likely. You get the share of right pairs and the mean margin, and both per token, so a long answer
is not punished for being long. A pair is only scored when the run did not train on its request.

**Train + helper.** In the **GPUs** card, **Train + helper** trains on the primary card and uses the second card as a
helper: a separate process loads the same base and answers the probes and scores the pairs of each new checkpoint while
training goes on. The run never waits for it; when the helper falls behind it skips to the newest checkpoint and notes
which it skipped, and if it crashes the run keeps going and says so. It needs two cards. In the other GPU modes the
probes and pairs run on the training card between steps and the run pauses for them (the Monitor shows the time).

**The Monitor** shows an Evaluation card once there is something to show: a preference accuracy chart (the base model
as a dashed line), which checkpoints have probe answers, the helper's state, and how long the run paused for evaluation.

**The Compare page** has three tabs:

- **Probe answers** shows two checkpoints (or the base and a checkpoint) side by side for each probe. A **blind A/B**
  vote shuffles the sides for each probe and hides them until you vote, then tells you which was which. Votes are
  tallied per pair of checkpoints.
- **Task scores** scores an exported adapter on Reverse Engineering practice tasks in RulZ LLM Suite. It runs the base
  model on a task set, then the base model plus your adapter on the same set, and shows both scoreboards side by side
  (tasks solved out of tasks scored, the rate, and a rate per task family) with every try paired: solved by both, by
  neither, by the adapter only or by the base only.

**Runs** (the third tab on the Compare page) lays 2 to 5 runs side by side: their held-out loss in one chart, their best and last loss,
and only the settings that differ. A loss can only be compared on the same held-out samples, so a run that held out
others is left off the chart, with the reason.

**Before a Task scores run:**

- RulZ LLM Suite 0.49.0 or newer must be open, with its [API server](LLM-Suite-Local-API-Server) on and a Reverse
  Engineering practice kit folder set.
- The GGUF adapter must be in the models folder RulZ LLM Suite reads (**Copy GGUF to folder** on the Export page), and
  the base model must be one of its models on this PC.
- Only one batch run can go on in RulZ LLM Suite at a time. The adapter is given to the second run only, and RulZ LLM
  Suite never saves it in the model's settings.
- Both runs use the context length from the model's load settings in RulZ LLM Suite. A practice task takes many tool
  rounds, and a try that fills the context ends as **Cut off** or without an answer: in a test, an 8B model with a
  16,384-token context ran out on an easy task after about 15 rounds. Give the model more context if it fits your cards.

**How tries count.** A wrong answer, no answer, a try that ran out of tool rounds or time, and a try whose reply was
cut off at the token limit all count as failed tries. Errors and stopped tries do not count, and they make the two runs
not comparable: the page then shows the two runs apart with the reason, as it does when the runs differ in set, context
length, tool-round limit or options. Three tasks per family and two tries are a small sample, so the
verdict is often "too close to tell". A run that is stopped part-way cannot be continued from the trainer; start the
comparison again on the same set.

Below the scoreboards the page says **how much the result means**. It looks up which tasks the run was trained on, groups
the tasks into "Trained on", "Held out" and "Never in the data", and warns when trained tasks are in the set: solving
those again proves little. The verdict (better, worse or too close to tell) comes from an exact paired test over the
tasks that were never in the data, or over all tasks when there are none or it cannot tell. It needs p below 0.05, which
takes at least 6 tasks that came out differently. A set of only trained tasks says little about new ones: create a new
set with another seed.

**Several adapters at once.** **Add another** compares up to 6 variants, each an adapter at a strength, with one run of the
base model: two checkpoints of a run, for example, or one adapter at strength 0.5 and 1. The page shows one table with
every variant beside the base. The more variants you compare, the more likely one looks better by luck, so the bar for a
verdict gets stricter: p below 0.05 divided by the number of variants, which takes 7 or 8 tasks that differ, not 6. A
variant that fails is noted and the next one goes on; **Stop** ends the whole comparison and keeps what is finished.

**Sample length speed.** `python -m rulzllm.bench_lengths config.yaml` is a measurement, not a feature: it times a
forward and backward pass at sample lengths from 512 to 16,384 tokens, and with `--data` estimates what packing short
samples into full rows would save. It loads the model, so it needs a free card.

**Measured:** on a rented 2 x RTX 5060 Ti box, a Qwen3-8B int8 LoRA trained in Two copies on agent sessions exported
from RulZ LLM Suite (190 steps of 32,768 tokens, about 1,000 tokens per second) took the held-out loss from 1.37 to
0.83. Its probe answers changed from thinking until the 256-token limit (steps 0 and 20) to a short thought followed by
a tool call (from step 40). One pass over a 16,384-token sample took 32 seconds on one card, and packing would have
saved nothing on that data, because nearly every session fills the row.

## Outputs

A run lives in a folder named after it in the output folder (set in **Settings**): `config.yaml`, `status.json`,
`train.log`, `console.log`, `checkpoints/step-N/` (enough to resume exactly), `export/` (`peft/`, a GGUF adapter and
`logits_check.json`) and `exports/step-N-<time>/` for each export started on the Export page and for the
best checkpoint; nothing is overwritten. `pins.json` lists the checkpoints you pinned.
Evaluation adds `probes/` (`step-N.jsonl` with the answers, `step-0.jsonl` for the base model, and `prompts.jsonl`, a
copy of what each probe asked), `preference/step-N.json`, `helper.json` and `helper.log` (Train + helper only),
`votes.json` (your blind votes) and `taskscores/<id>.json` (one Task scores comparison, written while it runs).

A **resume** refuses a run whose data, model or relevant settings changed since the checkpoint, so it can never continue
silently on different tokens. Switching GPU mode or cards (One card, Two copies, Split) is allowed on resume; memory is
measured again then. A run on a Hugging Face model records the commit it trained on and resumes on that commit even
after the repo moves on; a resume is refused only when **Revision (optional)** (Train page) names another commit, or the
recorded commit can no longer be found or downloaded. Use **Revision (optional)** to start a new run on a set branch,
tag or commit.

**The logits check** compares llama.cpp (the base GGUF plus your GGUF adapter) with the trained model (the base plus the
PEFT adapter, in full precision on the CPU) on a few prompts. It passes when the gap with the adapter is at most twice
the gap llama.cpp has on the base alone, and the adapter's own effect is far above that noise. A switch on the Train
and Export pages turns it off. It proves that the conversion to GGUF kept the adapter's behaviour. It does
not prove that the adapter makes the model better at your task; the held-out loss falling is a sign of learning the data,
not of better answers. It needs a lot of RAM (about 32 GB for an 8B model) and refuses to start without it.

The check converts the base model to GGUF once and keeps it in a cache (about 16 GB for an 8B model). The cache keeps
the 2 most recently used base models and deletes older ones, but never one used in the last 6 hours. The Export page
shows its size and has a **Clear GGUF cache** button (off while an export or a training run is going). A fit check or an
export that takes too long can be ended with **Force stop**; nothing it had not finished is kept.

## Limits

- **Up to two cards** (more than two is not supported yet). `memory.vram_limit_gb` caps
  each card.
- **Evaluation:** Train + helper needs two cards. Train + helper and preference accuracy have been run in tests on the
  CPU only, not on a real card yet; probes, the GGUF export and Task scores have been run for real.
- **Split model limits:** Split does not combine with block swap yet (planned with 24-32B models), and refuses models
  with KV-shared layers (Gemma 4 E2B/E4B are small enough for Two copies or one card).
- **Still planned:** MoE models, DPO and full fine-tuning (later milestones).
- Gemma 4, Granite 4.1 and Qwen3.6 are tested on tiny models only. Block swap, 4 bit and bf16 bases have not been run
  on a real card.
- **rsLoRA** is folded into the weights when you export. **DoRA and LoKr** are not offered, because llama.cpp cannot load
  them as GGUF adapters.

## Command line

Every page runs one of these, in the app's folder with its `venv`:

```bat
venv\Scripts\python -m rulzllm.train config.yaml
venv\Scripts\python -m rulzllm.train config.yaml --check
venv\Scripts\python -m rulzllm.train config.yaml --fit-check --out fit.json
venv\Scripts\python -m rulzllm.train config.yaml --resume
venv\Scripts\python -m rulzllm.prepare config.yaml --out report.json
venv\Scripts\python -m rulzllm.fitplan config.yaml
venv\Scripts\python -m rulzllm.export <run folder> --step 75 --gguf --check --out <folder>
venv\Scripts\python -m rulzllm.taskscores <run folder> --model <base model> --adapter <adapter>
venv\Scripts\python -m rulzllm.bench_lengths config.yaml --data --out bench.json
```

Without `--out`, `rulzllm.export` writes a new `<run folder>/exports/step-N-<time>` folder, like the Export page, and
never touches the adapter the trainer wrote to `<run folder>/export`.

`rulzllm.taskscores` takes `--set-id ID` (score on this task set; without it a new set is generated with
`--per-family N`, default 3, and `--seed N`), `--attempts N` (tries per task, default 2), `--minutes-per-task M`
(default 30), `--max-tasks N`, `--scale S` (the adapter's strength; once for all adapters or once per
`--adapter`, which can be given up to 6 times), `--out FILE`, `--no-verdict` (leave out the check
of the trained tasks and the verdict at the end), and `--url` / `--api-key` for where
RulZ LLM Suite listens. Exit codes: 0 done, 1 another error, 2 RulZ LLM Suite is not running, 3 it does not know the
model, the adapter or the set, 4 another run is going on there, 5 a run did not finish.

A config is the YAML the Train page writes into the run folder; `configs\qwen3-8b-re-example.yaml` is a commented
example. `--job-dir` puts the run folder somewhere other than the config's `output_dir`, and `--device cuda:1` picks a
card in one-card mode (for two cards, set `gpus` in the YAML).

To stop a run from outside the WebUI, create an empty file named `STOP` in the run folder. The built dataset is cached in
the run folder (`data_cache\`), so a resume starts without reading and tokenizing the files again.

## Settings

The **Settings** page holds:

- **Look:** dark or light.
- **Output folder:** where run folders go. Empty means an `output` folder in the app's folder.
- **Keep the PC awake while a job runs:** on by default, Windows only, for jobs started after you save. The screen may
  still turn off.
- **llama.cpp folder:** used for the GGUF adapter. Empty means the `llama.cpp` folder the installer made, then RulZ LLM
  Suite's engine folder. **Check this folder** shows what was found (the converter scripts `convert_lora_to_gguf.py` and `convert_hf_to_gguf.py`, and `llama-perplexity`).
- **Models folder:** where **Copy GGUF to folder** starts. Empty means RulZ LLM Suite's own models folder.
- **This server:** the host and port, shown for reading only. Set them with `--host` and `--port` when starting the
  WebUI (the default port is 7890).

## Recent versions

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
- **0.6.0:** **Quit stops the app properly.** Tray **Quit** now asks the app to shut down on its own first and waits for it (up to 10 seconds) before it falls back to ending it by force, so the app can close its connections and clean up. Then it ends anything the app started that is still running.
- **0.5.0:** **Tray icon instead of a console window.** The app now runs with an icon in the system tray (notification area) instead of a console window on the taskbar. Right-click the icon for **Open in browser**, **Open log** and **Quit**; Quit asks first while a job is running (it ends that job), then stops the app and everything it started. Starting it a second time opens the browser instead of a second copy. Output goes to a log file in the app's `logs` folder. The launcher's **Show console window** switch (or `--console`) brings the console back. An install made before this version keeps the console until its next update.
- **0.4.0 (2026-12-13): Force stop and a tidy GGUF cache.** Force stop for a fit check or an export, with a confirm.
  The logits check's base GGUF cache keeps the 2 most recently used models, and the Export page shows its size with a
  Clear button. A command-line export without `--out` gets its own folder instead of replacing the trainer's adapter.
  Long conversations cut to their middle now train with Gemma-style templates that need strict user/assistant turns
  (those samples were dropped before). Preference evals score both answers of a pair together (faster; off for
  dynamic/LongRoPE models; `RULZLLM_EVAL_BATCH_PAIRS=0` turns it off), and the Monitor checks a job another WebUI started
  about 50 times faster on Windows.
- **0.3.1 (2026-12-13): fixes and speed-ups.** Stop pressed while a run is still starting now stops it (before, the
  run could delete the STOP file and keep going). Task scores survive a brief LLM Suite hiccup: status polls retry up
  to 5 times instead of ending the run, and progress saves retry when Windows locks the file. Saving settings keeps
  changes made on other pages; a damaged settings or votes file is moved aside instead of crashing the page. Clearer
  messages for data files that are not UTF-8, and more robust format detection. Faster: repeat GGUF exports skip
  re-hashing the base model (about 19 s down to under 0.1 s on an 8B model), the Task scores page refreshes in about
  5 ms, and the WebUI finds the GPU without loading torch when nvidia-smi answers.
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
- **0.1.0 (2026-12-03): first release.** The WebUI with five pages (Data, Train, Monitor, Export, Settings); LoRA on one
  16 GB card for Qwen3, Gemma 4, Granite 4.1 and Qwen3.6 with an int8, 4 bit or bf16 base; RE, chat, writing and text
  data with a data check; the Fit planner (estimate and a real check on the GPU); held-out loss, checkpoints, exact
  resume and Stop; PEFT and GGUF export with the logits check against llama.cpp; a dataset cache; `model.revision` pin;
  the launcher entry. Qwen3-8B is tested on real weights on a rented Linux card; Windows GPU training is not verified.
