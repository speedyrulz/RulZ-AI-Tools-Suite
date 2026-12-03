# RulZ LLM Trainer

A LoRA trainer for local language models, with a WebUI. It is a sister app of RulZ AI Trainer and RulZ Music Trainer
and installs and runs on its own.

Version 0.1 trains LoRA adapters on one 16 GB NVIDIA card, and it is built for long agent sessions: you give it the
Reverse Engineering export of RulZ LLM Suite (or chats, writing or plain text), pick a base model, and it trains at up
to 16,384 tokens a sample with a base held in int8, 4 bit or bf16. It measures a held-out loss while it trains, saves
checkpoints you can resume from exactly, and exports a PEFT folder and a GGUF adapter that RulZ LLM Suite and
llama.cpp load. A Fit planner tells you before you start whether a setting fits the card.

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
- **Linux:** `./install.sh`, then `./run_webui.sh`.

You need Python 3.12 and an NVIDIA GPU. Setup downloads about 4 GB. Git is optional: without it the GGUF export looks
for a llama.cpp folder you name in **Settings**, or the one RulZ LLM Suite already has. Base models come from Hugging
Face the first time a run needs them (Qwen3-8B is about 16 GB), or from a folder on your disk.

The WebUI opens at `http://localhost:7890`. Closing its console window stops the WebUI; a training run keeps going in
its own process, and the WebUI picks it up again when you start it.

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

A session longer than **Longest sample** is cut at the last assistant turn that fits (the default), dropped, or has
middle turns dropped, which loses context.

## Models and base weights

| Model | State |
| --- | --- |
| Qwen3 (dense) | Tested on real weights: Qwen3-8B |
| Gemma 4 (dense), Granite 4.1, Qwen3.6 (dense, hybrid) | Load and are tested on tiny test models only; not run on real weights yet |

MoE models, two cards, DPO and full fine-tuning are planned, not in 0.1.0.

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

- **Memory limit (GiB)** on the Train page (default 14.8) caps what the training process may take, so the card's display
  and other programs keep their share. The Monitor shows memory as numbers against that limit.
- The MLP is cut into **tiles** of tokens, the checkpointed layer inputs wait in RAM (**Activation offload**), and the
  frozen weights of some layers can wait there too (**Block swap**).
- **Layers that keep activations** is measured before step 1 (**Auto**): as many layers as the memory limit allows keep
  their activations instead of recomputing them, which is faster. If a step still runs out of memory, the trainer
  keeps one layer fewer and repeats the step; at zero it stops and says what to change.
- The loss is computed in a fused kernel (Liger) that never builds the full logits; a chunked fallback exists.

The **Fit planner** on the Train page estimates the peak for each base format from the model's configuration alone
(no weights, no GPU) and suggests a setting that fits. **Check fit on the GPU** then measures it on this card. Treat the
estimate as an estimate: it has been compared with one real model.

## Outputs

A run lives in a folder named after it in the output folder (set in **Settings**):

| File | What it holds |
| --- | --- |
| `config.yaml` | The settings the run started with |
| `status.json`, `train.log`, `console.log` | What the Monitor reads, the trainer's log and the process's own output |
| `checkpoints/step-N/` | The raw LoRA factors, the optimizer and schedule state, the random states and the position in the data: enough to resume exactly |
| `export/` | `peft/` (a PEFT adapter folder), `<name>-stepN-lora-f32.gguf` (a GGUF adapter) and `logits_check.json` |
| `exports/step-N-<time>/` | The same, for each export you start on the Export page; nothing is overwritten |

A **resume** refuses a run whose data, model or relevant settings changed since the checkpoint, so it can never continue
silently on different tokens. Pin **Revision** to a Hugging Face commit if you want to resume after the repo gets a new
one.

**The logits check** compares llama.cpp (the base GGUF plus your GGUF adapter) with the trained model (the base plus the
PEFT adapter, in full precision on the CPU) on a few prompts. It passes when the gap with the adapter is at most twice
the gap llama.cpp has on the base alone, and the adapter's own effect is far above that noise. It proves that the
conversion to GGUF kept the adapter's behaviour. It does not prove that the adapter makes the model better at your task:
the held-out loss falling is a sign of learning the data, not of better answers, so try the adapter on real tasks. It
needs a lot of RAM (about 32 GB for an 8B model) and refuses to start without it; the switch on the Train and Export
pages turns it off.

## Limits

- **One card only** in 0.1.0. Two cards, DPO, full fine-tuning and MoE models are planned.
- **Windows GPU training is not verified on a real card yet.** The trainer was run end to end (training, stop, resume,
  export and the logits check) on a rented Linux card; on Windows the tests run on the CPU, and the WebUI has been used
  with scripted runs. Expect to find things on a first Windows run, and tell us.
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
venv\Scripts\python -m rulzllm.prepare config.yaml --out report.json  & rem the data report (what Check data shows)
venv\Scripts\python -m rulzllm.fitplan config.yaml                    & rem the memory estimate, no weights, no GPU
venv\Scripts\python -m rulzllm.export <run folder> --step 75 --gguf --check --out <folder>
```

`--job-dir` puts the run folder somewhere other than the config's `output_dir`, and `--device cuda:1` picks a card. To
stop a run from outside the WebUI, create an empty file named `STOP` in the run folder: the trainer finishes the step,
saves, exports and ends. The built dataset is cached in the run folder (`data_cache\`), so a resume starts without
reading and tokenizing the files again, which takes minutes for a large export.

## License

MIT, see `LICENSE`. The logo is covered by `LOGO-NOTICE.md`.
