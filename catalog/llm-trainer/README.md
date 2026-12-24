# RulZ LLM Trainer

A LoRA trainer for local language models, with a WebUI. It is a sister app of RulZ AI Trainer and RulZ Music Trainer
and installs and runs on its own.

It trains LoRA adapters on one or two 16 GB NVIDIA cards (on Windows or Linux, including mismatched cards),
and it is built for long agent sessions: you give it the Reverse Engineering export of RulZ LLM Suite (or chats,
writing or plain text), pick a base model, and it trains at up to 16,384 tokens a sample with a base held in int8,
4 bit or bf16. It measures a held-out loss while it trains, saves checkpoints you can resume from exactly, and exports
a PEFT folder and a GGUF adapter that RulZ LLM Suite and llama.cpp load. A Fit planner tells you before you start
whether a setting fits your card or cards.

It also evaluates a run: fixed probe prompts answered at every checkpoint, preference accuracy on pairs the run
did not train on, a Compare page for blind A/B votes, and Task scores, which run the base model and the base plus your
adapter on the same practice tasks in RulZ LLM Suite. See [Evaluating a run](#evaluating-a-run).

| Monitor | Data |
| --- | --- |
| ![The Monitor: progress, memory against the limit, training and held-out loss](docs/screenshots/01-monitor.png) | ![The Data page: what the trainer made of the files, with the length histogram](docs/screenshots/02-data.png) |

| Train | Export | Light look |
| --- | --- | --- |
| ![The Train page: the fit estimate and the fit measured on the GPU](docs/screenshots/03-train.png) | ![The Export page: PEFT folder, GGUF adapter and the logits check](docs/screenshots/04-export.png) | ![The Monitor in the light look](docs/screenshots/05-monitor-light.png) |

The pictures show demo content made for them: an invented run, invented numbers and invented data.

## Install

Install it from the RulZ AI Tools Suite launcher, or by hand:

- **Windows:** double-click `install.bat`. It creates `venv\`, installs CUDA PyTorch (pass an index URL as the first
  argument to choose one, for example `install.bat https://download.pytorch.org/whl/cu130`), the requirements and the
  Liger kernels, and fetches llama.cpp's GGUF converter into `llama.cpp\` with git. A CUDA build of PyTorch 2.14 or
  newer that is already in `venv\` is kept, so an update or a repair does not download it again. Then double-click
  `run_webui.bat` (optional first argument: port).
- **Linux:** `./install.sh`, then `./run_webui.sh`. When `git`, `cmake` and a C++ compiler are present, `install.sh`
  also builds llama.cpp's `llama-perplexity` (needed by the GGUF logits check); without them it says so and GGUF export
  still works. On Windows, RulZ LLM Suite's llama.cpp engine folder already includes `llama-perplexity`.

You need Python 3.12 and an NVIDIA GPU. Setup downloads about 4 GB. Git is optional: without it the GGUF export looks
for a llama.cpp folder you name in **Settings**, or the one RulZ LLM Suite already has. Base models come from Hugging
Face the first time a run needs them (Qwen3-8B is about 16 GB), or from a folder on your disk.

The WebUI opens at `http://localhost:7890`. It runs with a system tray icon and no console window: right-click the icon for Open in browser, Open log and Quit. Quit asks first while a job is running, because it ends that job. To run it in a console window as before, start it with `run_webui.bat --console` or turn on **Show console window** for it in the launcher. The log is in `logs\webui.log`.

## A first LoRA

1. **Data:** choose the model (a Hugging Face repo id such as `Qwen/Qwen3-8B`, or a folder) and the files or folders to
   train on, then press **Check data**. It reads the files with the model's tokenizer only (no weights, no GPU) and
   shows how many rows it read, refused, kept, cut and dropped, how the split into train and held-out went, how many
   assistant turns will be trained, and a histogram of the sample lengths against your token limit.
2. **Train:** check the settings, press **Estimate fit** for an instant estimate and **Check fit on the GPU** for the
   real number (it loads the model and runs one step on the longest sample; nothing is saved), then press **Start
   training**.
3. **Monitor:** follow the loss, the held-out loss, the speed and the memory. **Stop** finishes the step, saves a
   checkpoint, exports and ends; **Resume** continues a stopped, failed or interrupted run from its newest checkpoint.
4. **Export:** pick a checkpoint and press **Export** for a PEFT folder and a GGUF adapter. **Copy GGUF to folder**
   puts the adapter where RulZ LLM Suite loads models from.

Training writes its own export at the end of a run, so step 4 is only needed to export another checkpoint.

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

When a training run that this WebUI is watching ends (done or failed; not a stopped one, not one under a minute), the app
leaves a small job note, with no error text and no path, that the RulZ AI Tools Suite launcher shows as a Windows
notification and in its news list. A run that ends after the WebUI was restarted leaves none.

## What it trains on

Each source is one file or folder, with a kind. **auto** reads the first rows and decides.

| Kind | What it is |
| --- | --- |
| `re` | The Reverse Engineering export of RulZ LLM Suite (`train.jsonl`): long agent sessions with tools. A task is held out whole, so no task is split between train and held out. |
| `chat` | Chats: OpenAI `messages` rows (with optional `tools`), ShareGPT `conversations` rows and Alpaca `instruction` rows. A `.json` file holding one array of rows works too. |
| `writing` | The Writing export of RulZ LLM Suite. Its `pairs.jsonl` is counted but not trained yet (DPO is planned). |
| `text` | Plain `.txt` and `.md` files, or a folder of them, cut into windows with an overlap. Every token is trained. |

For chats and sessions only the assistant's turns are trained (reasoning, tool calls, answers and the end token). The
trainer renders each turn with the model's own chat template. A turn the template renders differently once later turns
follow (Qwen3 drops the reasoning of earlier turns, for one) cannot be trained from the whole session without
teaching the model something the template never shows it, so it is left untrained and counted as **Not prefix-stable**
on the Data page. A row whose tool-call arguments are not a JSON object is refused with that reason.

A session longer than **Longest sample** is cut at the last assistant turn that fits (the default), split into
parts, dropped, or has middle turns dropped, which loses context.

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

MoE models, DPO and full fine-tuning are planned, not available yet.

The frozen base can be held as:

- **int8** (the default): 8 bits a weight, about half of bf16. It is prepared once on the CPU (about a minute for an 8B
  model) and cached next to the model as a prepared base with a manifest of checksums, so a later run loads it
  directly.
- **4 bit:** the smallest, prepared once the same way.
- **bf16:** full precision, two bytes a weight.

The LoRA factors and the optimizer stay in fp32 whichever base you pick.

## Memory

The aim is 16,384 tokens a sample on a 16 GB card for an 8B model. Measured on a rented RTX 5060 Ti with 16 GB:
Qwen3-8B with an int8 base and a rank 16 LoRA on every decoder layer, trained at 16,384 tokens, peaked at 12.6 GiB
allocated under a limit of 14.8 GiB, at about 540 tokens a second (27 to 28 seconds a step of 16,384 tokens).

What keeps it there:

- **Memory limit (GiB)** on the Train page (default 14.8, `memory.vram_limit_gb` in YAML) caps what the training
  process may take on each card, so the display and other programs keep their share. The Monitor shows memory as
  numbers against that limit.
- The MLP is cut into **tiles** of tokens, the checkpointed layer inputs wait in RAM (**Activation offload**), and the
  frozen weights of some layers can wait there too (**Block swap**).
- **Layers that keep activations** is measured before step 1 (**Auto**): as many layers as the memory limit allows keep
  their activations instead of recomputing them, which is faster. If a step still runs out of memory, the trainer
  keeps one layer fewer and repeats the step; at zero it stops and says what to change.
- The loss is computed in a fused kernel (Liger) that never builds the full logits; a chunked fallback exists.

The **Fit planner** on the Train page estimates the peak per card for each base format and the chosen GPU mode from the
model's configuration alone (no weights, no GPU), shows Split's layer ranges and suggests a mode and setting that fit.
**Check fit on the GPU** then measures each card. Treat the estimate as an estimate: it has been compared with Qwen3-8B
and Qwen3-14B.

## Two GPUs

It uses one or two NVIDIA cards in the same PC, on Windows or Linux; the two cards do not need to be the same
model. On the Train page, the **GPUs** card sets:

- **Mode:** **One card**, **Two copies**, **Split model** or **Train + helper** (see
  [Evaluating a run](#evaluating-a-run)).
- **Primary** and **Second** card pickers, each showing the card's free memory.
- **Balance** (**auto** or **even**, Two copies only).
- **Split plan** (advanced manual layer ranges, Split only).

In the YAML config this is the `gpus` section: `gpus: {mode, devices, balance, split_plan}`, where `devices` are the
card numbers as `nvidia-smi` shows them and the first entry is the primary card.

- **Two copies** puts a full copy of the model on each card and trains each card's share of every step's samples. With
  **auto** balance, the trainer measures each card's tokens per second and gives the faster card more samples. The LoRA
  gradients from both cards are added and one optimizer step is made, so the result is the same training as on one
  card, only faster. Use it when the model fits each card on its own.
- **Split model** divides one model's layers across both cards; the primary card also holds the embedding, the head and
  the loss. It fits a model about twice the size, but it is not faster because the cards take turns. Use it when the
  model does not fit one card, such as Qwen3-14B int8 at 16,384 tokens.

**Tokens per step in Two copies:** whole samples go to a card, so a step needs at least two samples, and an even number
balances best. The RE sessions exported from RulZ LLM Suite at 16,384 tokens are about one sample per 16,384 tokens, so
the default `16,384` tokens per step leaves the second card idle; the Train page warns and suggests 2 x or 4 x the max
tokens. Raising tokens per step changes the training (bigger, fewer steps), so it applies to a new run and a resume
refuses a change.

**Fit planner, Monitor and resume:** the Fit planner answers per card for the chosen mode (including Split's layer
ranges and a suggested mode), and **Check fit on the GPU** measures each card. The **Monitor** shows a table with one
row per card (role, layers, tokens per second, the last step's tokens and samples, step time, wait, memory against the
limit and kept layers) and a balance line. A **resume** may switch modes (One card, Two copies or Split) on the same
run; memory is measured again then.

**First steps of a run:** a card may run alone (the other waits) the first time it meets a new kind of sample length
while GPU kernels compile; this stops after a few steps. Models with linear-attention layers (Qwen3.5/3.6 hybrid) do
this on every new length in Two copies, so their first epoch is slower.

**Measured runs:**

- **Rented Linux box, 2 x RTX 5060 Ti 16 GB:** on Qwen3-8B int8 with RE sessions at 16k, Two copies gave the same
  losses as one card (held-out 1.4149 to 1.0832 vs 1.0831 after 20 steps) and ran 1.93x as fast when both cards worked
  (about 990 instead of 515 tokens per second). Qwen3-14B int8 at 16k did not fit one card; in Split it trained at
  about 320 tokens per second (layers 0-16 on the first card, 17-39 on the second; about 13.8 and 12.7 GiB reserved),
  and its GGUF adapter passed the logits check.
- **Windows PC, RTX 5060 Ti + RTX 4060 Ti:** Qwen3-8B trained at about 375 tokens per second on one card; in Two copies
  with about five samples a step (81,920 tokens) it ran at about 620-650 tokens per second (about 1.7x), with the
  balancer measuring 376 vs 339 tokens per second and giving the 5060 Ti 53% of the tokens. Qwen3-14B in Split trained
  at about 228 tokens per second with either card as the primary. On Windows the same card trained about 27% slower
  than on the Linux rental (measured; cause not pinned down yet).
- **Small numeric differences:** the two cards do not compute exactly alike. The same sample's loss differed by about
  1% between an RTX 5060 Ti and an RTX 4060 Ti, and by about 0.5% between Windows and Linux on the same card model.
  That is rounding in the int8 kernels, not an error; runs on two cards stay within that range of one-card runs.

## Evaluating a run

A falling held-out loss says the model is learning the data, not that its answers are better. The app has three
ways to look at the answers. None of them changes training: the data order, the random numbers and the optimizer are
the same with or without them, and a resume may change the evaluation settings.

**The Evaluation card on the Train page** sets what is measured:

- **Probes file** (optional): a JSONL file with `{id, prompt}` or `{id, messages}` per line, plus an optional
  `max_new_tokens` and, for Reverse Engineering sessions, `tools`. **Write probes here** saves a few prompts you type
  into a probes file for you.
- **Probe every (checkpoints):** answer the probes at every Nth checkpoint (default 1).
- **Max answer tokens:** the default answer length, 1 to 8192 (default 256); a probe may set its own. A probe whose
  prompt plus answer would not fit **Longest sample** is skipped and says why.
- **Preference pairs files** (optional) and **Preference pairs every (steps)**: see below. 0 measures preference
  accuracy at the held-out loss steps.

In the YAML config this is the `eval` section: `eval: {probes, probe_every, max_new_tokens, pairs, pairs_every}`.

**Probes.** Each probe is answered with greedy decoding (always the most likely token), so a probe gives the same
answer twice and never touches the training's random numbers. The base model answers first (the LoRA switched off, no
second model loaded), saved as step 0, then the LoRA of every checkpoint that is due. The answers are in
`<run>/probes/step-N.jsonl` (the text, the number of tokens, the time, and why it ended: the model stopped, it hit the
length limit, it was skipped, or the card ran out of memory). `probes/prompts.jsonl` keeps a copy of the prompts, so the
answers can be read later without the probes file.

**Preference accuracy.** Give it `pairs.jsonl` files from the Writing export of RulZ LLM Suite (`{prompt, chosen,
rejected, meta}`). For each pair the trainer adds up how likely the model finds the chosen answer and the rejected one
given the prompt, and counts a pair as right when the chosen answer is more likely. You get the share of right pairs,
the mean margin, and the same two numbers per token, so a long answer is not punished for being long. The base model is
scored first (step 0) and then every `pairs_every` steps. A pair is only scored when the run did not train on its
request: the trainer looks the request up in the run's own train and held-out split, leaves out requests the run
trained on, and scores the held-out ones. A request that is not in the run's data at all (a pairs file from somewhere
else) is scored and counted as evaluation only. Pairs that are too long or that the chat template cannot render are
refused and counted. The numbers are in `<run>/preference/step-N.json`.

**Train + helper.** In the GPUs card, **Train + helper** trains on the Primary card and uses the Second card as a
helper: a separate process loads the same base and answers the probes and scores the pairs of each new checkpoint while
training goes on. The run never waits for it. The helper copies a checkpoint's LoRA into its own memory before it uses
it, so pruning old checkpoints cannot pull it out from under the helper, and when it falls behind it skips to the newest
checkpoint and notes which it skipped. In this mode pairs are scored at checkpoints only (**Preference pairs every** is
ignored). If the helper crashes, the run keeps going and says so; when the run ends, the helper gets a limited time to
finish the checkpoint it is on. It also ends if the trainer's process disappears, so it never keeps the second card.
The other GPU modes run the probes and pairs on the training card between steps and the run pauses for them (the time
is shown on the Monitor). Train + helper needs two cards.

**The Monitor** shows an Evaluation card once there is something to show: a preference accuracy chart (the base model
as a dashed line), which checkpoints have probe answers, the helper's state, any skipped checkpoints, and how long the
run paused for evaluation.

**The Compare page** (in the top bar) has three tabs. **Probe answers** shows two checkpoints (or the base and a
checkpoint) side by side for each probe. Start a **blind A/B** vote: the sides are shuffled for each probe and hidden
until you vote, then it tells you which was which. Votes are kept in `<run>/votes.json` and tallied per pair of
checkpoints.

**Runs** (the third tab on the Compare page) lays 2 to 5 runs side by side: their held-out loss in one chart, their best and last loss,
and only the settings that differ. A loss can only be compared on the same held-out samples, so a run that held out
others is left off the chart, with the reason.

**Task scores** (the second tab on the Compare page) scores an exported adapter on practice tasks in RulZ LLM Suite. It
runs the base model on a task set, then the base model plus your adapter on the same set, one after the other, and shows
both scoreboards side by side: tasks solved out of tasks scored, the rate and a rate per task family. You pick the base
model, the exported GGUF adapter, a task set (or create a new one with tasks per family and a seed), the tries per task
and the minutes per task. Before you start:

- RulZ LLM Suite 0.49.0 or newer must be open, with its API server on and a Reverse Engineering practice kit folder set.
- The GGUF adapter must be in the models folder RulZ LLM Suite reads (**Copy GGUF to folder** on the Export page), and
  the base model must be one of its models on this PC.
- Only one batch run can go on in RulZ LLM Suite at a time. **Stop** ends the run under way.
- Both runs use the context length from the model's load settings in RulZ LLM Suite. A practice task takes many tool
  rounds, and a try that fills the context ends as **Cut off** or without an answer: in a test, an 8B model with a
  16,384-token context ran out on an easy task after about 15 rounds. Give the model more context if it fits your cards.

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

A try whose reply was cut off at the token limit (status `cutoff` in RulZ LLM Suite) counts as a failed try in both
runs, like a wrong answer or a run out of time; errors and stopped tries do not count and make the runs not comparable.
The two runs share one set, context length, tool-round limit and options. When they differ, or a run did not finish,
the page does not call them comparable: it shows the two apart with the reason. When they are comparable it also lists
each try side by side: solved by both, by neither, by the adapter only, or by the base only. The adapter is given to the
second run only, and RulZ LLM Suite never saves it in the model's settings. A comparison is written to
`<run>/taskscores/<id>.json` after every poll, so you can follow it. Three tasks per family and two tries are a small
sample: read the gap between the two scoreboards with that in mind.

On the command line:

```bat
venv\Scripts\python -m rulzllm.taskscores <run folder> --model Qwen3-8B --adapter my-run-step75-lora-f32 --attempts 2
```

| Flag | Meaning |
| --- | --- |
| `--model M` | The base model: a RulZ LLM Suite model id, file name or part of it |
| `--adapter A` | The adapter's name in RulZ LLM Suite (the file name without `.gguf`), or the path of the GGUF file. Give it up to 6 times to compare several with one base run |
| `--set-id ID` | Score on this task set; without it a new set is generated |
| `--per-family N`, `--seed N` | For a new set: tasks per family (default 3) and its seed (default random) |
| `--attempts N` | Tries per task (default 2; also `--tries`) |
| `--minutes-per-task M` | A task still running after this long is stopped (default 30; also `--minutes`) |
| `--max-tasks N` | At most this many tasks per try, spread over the families (default all) |
| `--scale S` | The adapter's strength (default 1.0): once for all adapters, or once per `--adapter` |
| `--out FILE` | The comparison file (default `<run>/taskscores/<id>.json`) |
| `--url`, `--api-key` | Where RulZ LLM Suite listens (default: read from its settings, else `http://127.0.0.1:1234`) |

Exit codes: 0 done, 1 another error, 2 RulZ LLM Suite is not running, 3 it does not know the model, the adapter or the
set, 4 another run is going on in RulZ LLM Suite, 5 a run did not finish (with several adapters: at least
one of them).

**Sample length speed.** `python -m rulzllm.bench_lengths config.yaml` is a measurement, not a feature. It times a
forward and backward pass on one card at sample lengths of 512, 1,024, 2,048, 4,096, 8,192 and 16,384 tokens
(`--lengths` changes them; `--steps` timed passes after `--warmup` warm-up passes), fits the times to see how much of a
pass is fixed cost and how much grows with length, and reports tokens per second and peak memory for each length.
With `--data` it also builds your data and estimates what packing short samples into full rows would save, and says
whether that is worth it. `--out` writes the JSON, `--device cuda:1` picks the card. It loads the model, so it needs a
free card.

## Outputs

A run lives in a folder named after it in the output folder (set in **Settings**):

| File | What it holds |
| --- | --- |
| `config.yaml` | The settings the run started with |
| `status.json`, `train.log`, `console.log` | What the Monitor reads, the trainer's log and the process's own output |
| `checkpoints/step-N/` | The raw LoRA factors, the optimizer and schedule state, the random states and the position in the data: enough to resume exactly |
| `export/` | `peft/` (a PEFT adapter folder), `<name>-stepN-lora-f32.gguf` (a GGUF adapter) and `logits_check.json` |
| `pins.json` | The checkpoints you pinned |
| `exports/step-N-<time>/` | The same, for each export you start on the Export page and for the best checkpoint; nothing is overwritten |
| `probes/` | `step-N.jsonl` with the answers to the probes (`step-0.jsonl` is the base model) and `prompts.jsonl`, a copy of what each probe asked |
| `preference/` | `step-N.json` with the preference accuracy and the numbers for each pair |
| `helper.json`, `helper.log` | The evaluation helper's state and log (Train + helper only) |
| `votes.json` | Your blind votes from the Compare page |
| `taskscores/<id>.json` | One Task scores comparison |

A **resume** refuses a run whose data, model or relevant settings changed since the checkpoint, so it can never continue
silently on different tokens. Switching GPU mode or cards (One card, Two copies, Split) is allowed on resume; memory is
measured again then. Pin **Revision** to a Hugging Face commit if you want to resume after the repo gets a new one.

**The logits check** compares llama.cpp (the base GGUF plus your GGUF adapter) with the trained model (the base plus the
PEFT adapter, in full precision on the CPU) on a few prompts. It passes when the gap with the adapter is at most twice
the gap llama.cpp has on the base alone, and the adapter's own effect is far above that noise. It proves that the
conversion to GGUF kept the adapter's behaviour. It does not prove that the adapter makes the model better at your task:
the held-out loss falling is a sign of learning the data, not of better answers, so try the adapter on real tasks. It
needs a lot of RAM (about 32 GB for an 8B model) and refuses to start without it; the switch on the Train and Export
pages turns it off.

## Limits

- **Up to two cards** (more than two is not supported yet). `memory.vram_limit_gb` caps
  each card.
- **Split model limits:** Split does not combine with block swap yet (planned with 24-32B models), and refuses models
  with KV-shared layers (Gemma 4 E2B/E4B are small enough for Two copies or one card).
- **Train + helper** needs two cards. In the other GPU modes, probes and preference pairs run on the training card
  between steps, and the run waits for them.
- **Still planned:** MoE models, DPO and full fine-tuning (later milestones).
- Gemma 4, Granite 4.1 and Qwen3.6 are tested on tiny models only.
- **rsLoRA** is folded into the weights when you export, so the PEFT and GGUF adapters are plain LoRA with the same
  behaviour. **DoRA and LoKr** are not offered, because llama.cpp cannot load them as GGUF adapters.
- Block swap, 4 bit and bf16 bases have not been run on a real card.

## Command line

Every page runs one of these, in the app's folder with its `venv`. A config is the YAML the Train page writes into the
run folder; `configs\qwen3-8b-re-example.yaml` is a commented example.

```bat
venv\Scripts\python -m rulzllm.train config.yaml                      & rem train
venv\Scripts\python -m rulzllm.train config.yaml --check              & rem check the config and the data, no weights
venv\Scripts\python -m rulzllm.train config.yaml --fit-check --out fit.json   & rem one real step, nothing saved
venv\Scripts\python -m rulzllm.train config.yaml --resume             & rem continue from the newest checkpoint
venv\Scripts\python -m rulzllm.prepare config.yaml --out report.json  & rem the data report (what Check data shows); --inspect <folder> also saves the samples
venv\Scripts\python -m rulzllm.fitplan config.yaml                    & rem the memory estimate, no weights, no GPU
venv\Scripts\python -m rulzllm.export <run folder> --step 75 --gguf --check --out <folder>
venv\Scripts\python -m rulzllm.taskscores <run folder> --model <base model> --adapter <adapter>   & rem task scores in LLM Suite
venv\Scripts\python -m rulzllm.bench_lengths config.yaml --data --out bench.json   & rem speed by sample length
```

`--job-dir` puts the run folder somewhere other than the config's `output_dir`, and `--device cuda:1` picks a card in
one-card mode (for two cards, set `gpus` in the YAML). To stop a run from outside the WebUI, create an empty file named
`STOP` in the run folder: the trainer finishes the step, saves, exports and ends. The built dataset is cached in the
run folder (`data_cache\`), so a resume starts without reading and tokenizing the files again, which takes minutes for
a large export.

## License

MIT, see `LICENSE`. The logo is covered by `LOGO-NOTICE.md`.
