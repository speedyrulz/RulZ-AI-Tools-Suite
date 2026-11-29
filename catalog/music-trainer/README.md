# RulZ Music Trainer

A LoRA trainer for local music models, with a guided WebUI. It is a sister app of RulZ AI Trainer and installs and
runs on its own.

Version 0.1 trains **ACE-Step 1.5** (2B, MIT weights): you give it a folder of songs with captions and lyrics, it
renders sample songs while it trains, with a player for each, and it exports a LoRA that loads in ComfyUI. More models
(Stable Audio 3, MiniMax-Music3, HeartMuLa, YuE2) are planned.

| Monitor | Dataset |
| --- | --- |
| ![The Monitor: progress, loss chart and a player for every sample](docs/screenshots/01-monitor.png) | ![The Dataset page: a song opened with its waveform player, caption and lyrics](docs/screenshots/02-dataset.png) |

| Wizard | Train | Light look |
| --- | --- | --- |
| ![The wizard: dataset, GPU, model and goal](docs/screenshots/03-wizard.png) | ![The Train page filled in by the wizard](docs/screenshots/04-train.png) | ![The Monitor in the light look](docs/screenshots/05-monitor-light.png) |

## Install

Install it from the RulZ AI Tools Suite launcher, or by hand:

- **Windows:** double-click `install.bat`. It creates `venv\`, installs CUDA PyTorch for your NVIDIA driver (pass an
  index URL as the first argument to choose one, e.g. `install.bat https://download.pytorch.org/whl/cu128`) and the
  requirements. A CUDA build of PyTorch 2.9 or newer that is already in `venv\` is kept, so updates and repairs do
  not download it again. Then double-click `run_webui.bat` (optional first argument: port).
- **Linux:** `./install.sh`, then `./run_webui.sh`.

You need Python 3.10 to 3.12 and an NVIDIA GPU. Setup downloads about 4 GB. The first training run downloads
ACE-Step 1.5 (about 11 GB) into the Hugging Face cache (Settings can point it at another folder).

The WebUI opens at `http://localhost:7880` (RulZ AI Trainer uses 7870, so both can run at once). Closing the console
window stops the WebUI; a training run keeps going in its own process, and the WebUI picks it up again when you
start it.

## A first LoRA

1. **Wizard:** choose your song folder. It counts the songs and their lyrics and captions, reads your GPU, and fills
   in the Train page with starting settings for a style LoRA.
2. **Dataset:** open a song to hear it, read and correct its caption and lyrics (**Save** writes them next to the
   song; nothing changes until you press it), and say where the music comes from under **Rights**.
3. **Train:** check the settings and press **Start training**.
4. **Monitor:** follow the loss, listen to the samples as they come in, and press **Stop** to end early (it saves a
   checkpoint and exports the LoRA first).

The LoRA is written to the run folder as `<name>.safetensors` (for ComfyUI's LoRA loader) and `<name>_peft/` (a PEFT
adapter folder for ACE-Step's own tools).

## The song folder

One audio file per song (`.wav`, `.flac`, `.mp3`, `.ogg`, `.m4a`, `.aac`, `.opus`), in any sub-folders, with
ACE-Step's sidecar files next to it:

| File | What it holds |
| --- | --- |
| `song.caption.txt` | A description of the sound: genre, instruments, mood, tempo |
| `song.lyrics.txt` | The lyrics, with section tags such as `[Verse]` and `[Chorus]`; `[Instrumental]` or an empty file for none |
| `song.json` | Optional: `caption`, `bpm`, `keyscale`, `timesignature`, `language`, `custom_tag` (a caption or lyrics file wins over the same field here) |

Files and folders whose names start with a dot are skipped. The trainer keeps its encoded copy of the songs in
`.rulz_cache` inside the folder, and encodes a song again when the song or its sidecars change.

## Settings worth knowing

- **Crop length:** each training step uses up to this many seconds of a song. 30 s is about twice as fast per step
  as whole songs (240 s). On an RTX 5090, training on whole songs of 3 to 4 minutes took about 5 GB of GPU memory and
  30 s crops about 6.5 GB including encoding, so both fit a 16 GB card; the wizard picks 30 s below 24 GB.
- **Rank 8, alpha 16, learning rate 1e-4:** ACE-Step's own starting values.
- **Batch size is always 1.** ACE-Step's model does not mask padding, so songs of different lengths cannot share a
  batch; **Gradient accumulation** gives the effect of a larger batch.
- **Timesteps** follow the model's own training distribution, not the 8-step table of the turbo model.
- **Samples:** a set of renders at the start (the model before training), every N steps and at the end. With no
  prompts of your own, it renders the first song's caption and lyrics, and the same caption as an instrumental.
- **Variant:** train on **base** (recommended) or **sft**. The turbo model is for fast generation, not for training.

## Rights

Train only on music you have the rights to use: your own work, music licensed to you for this, or public-domain
recordings. What you enter under **Rights** on the Dataset page is written into every LoRA trained on that folder.

## Command line

The WebUI starts the same trainer you can run yourself:

```
python -m rulzmusic.train configs/acestep15-example.yaml
python -m rulzmusic.train my-run.yaml --encode-only
```

`configs/acestep15-example.yaml` lists the settings.

## Status of version 0.1

- One model, ACE-Step 1.5 (2B), base and sft; LoRA only.
- Measured on a rented RTX 5090: the training step matches ACE-Step's own training code, a LoRA changes what the
  model generates, and the exported file loads in ComfyUI with every key matched. Training on a 16 GB card has not
  been measured yet.
- Dataset preparation (lyrics transcription, captions, stems), sample scores and a checkpoint comparison page come in
  later versions.

## Run the tests

From this folder: `python -m pytest tests -q`. The tests run on the CPU.

## Licence

MIT (see `LICENSE`). The ACE-Step 1.5 weights are MIT; the ACE-Step model code in
`rulzmusic/families/acestep15/vendor/` is Apache-2.0 (see `NOTICE.md` there). The RulZ name and logo are not under
the MIT licence (see `LOGO-NOTICE.md`).
