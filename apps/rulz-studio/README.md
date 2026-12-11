# RulZ Studio

Render pictures with your own models and LoRAs on your own ComfyUI servers, without building workflows. Pick a
recipe, write a prompt, stack LoRAs, choose how many pictures and on which card, and Studio queues the work over your
servers, shows live previews and files every result in a gallery that remembers exactly how it was made.

Version **0.3.0** (milestone M3: image edits). Windows, Electron. Not in the launcher yet: install it from the
GitHub release (`RulZ-Studio-Setup-<version>.exe`).

## What it needs

- One or more running ComfyUI servers, version 0.48.0 or newer. Studio never starts, stops or restarts them.
- The models each recipe uses, in the server's model folders (Studio checks before it sends anything and says which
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

Each recipe names default model files; the **Model** picker on the Create page lists the other files the server has.

Edit recipes (used by the Edit page):

| Edit | Krea 2 Turbo | Qwen-Image 2.1 and Turbo | MiniMax H3 Image | Model only |
| --- | --- | --- | --- | --- |
| Image to image | Yes | Yes | Untested | |
| Inpaint | Yes | Yes | Untested | |
| Upscale | Yes | Yes | Untested | 4x-UltraSharpV2, no model pass |
| Edit with a prompt | | Yes (Turbo tested, base untested) | | |

**Edit with a prompt** is Qwen-Image 2.1 only: Krea 2 ignores the reference picture. The MiniMax H3 Image edits and
the base (non-Turbo) Qwen edit have never been run.

## Pages

- **Create:** recipe, models, prompt (and negative where the recipe has one), size, seed, steps and sampler, the LoRA
  stack, batch size (1 to 64), seed mode (random, fixed or counting up) and which card: one server or **Both**. The
  LoRA list shows only LoRAs that fit the recipe's model family. Each LoRA's trigger words come from Studio's own
  list, RulZ Model Library or the LoRA's training notes; switch single words off, or edit the list. Trigger words go
  in front of the prompt, once each.
- **Edit:** change a picture from the gallery (**Edit** in the detail view) or from a file (**Open a picture...**).
  Four tabs:
  - **Image to image:** redraw the whole picture from a prompt. **Denoise** sets how much changes (low keeps more).
  - **Inpaint:** paint a mask with the brush (eraser, brush size, Undo, Invert, Clear) and only the painted part is
    redrawn. Studio crops around the mask, renders the crop, and pastes it back with a soft edge. **Grow the mask**
    (8 px) and **Soft edge** (32 px) set how far the change reaches; every pixel further out stays exactly as it was.
  - **Upscale:** 4x-UltraSharpV2 scaled to 2x, then a short model pass (about 0.3 denoise) to add detail. Switch the
    pass off for the model upscale alone. Output is capped at about 4.2 megapixels.
  - **Edit with a prompt:** describe the change ("make the t-shirt bright red") and Qwen-Image 2.1 edits the picture.

  Results go to the gallery tagged `edit` and `edit: <kind>`, linked to the picture they came from. The Edit page has its own LoRA stack,
  seed, picture count and card choice; it starts on the card that made the picture.
- **Test:** try a LoRA in a grid. Four kinds:
  - **Strength sweep:** one LoRA at several strengths (0, 0.25, 0.5, 0.75, 1.0, 1.25 by default), same seeds.
  - **Checkpoint compare:** the files a training run saved (grouped by the step number at the end of the name), or
    files you pick, as columns.
  - **X/Y grid:** columns and optional rows over LoRA file, LoRA strength, recipe variant, steps, guidance, sampler,
    seed, or prompt find-and-replace.
  - **Prompt set:** a saved list of prompts adds rows (each prompt with each seed). Save, edit and reuse sets.

  The Test page shows the picture count first, asks above 64 and refuses above 400. A test runs on one card (the RTX
  50 card by default). When it ends, Studio draws one labelled grid picture (columns, rows, test name, recipe, LoRAs
  and seeds) and files it in the gallery; every cell picture is filed too, tagged with the test. If a picture cannot
  be loaded, the grid is not saved and the test shows **Draw grid again**. Trash a grid to get a new one.
- **Queue:** every job with its server, state, live preview and why it is waiting. Cancel one job, one batch or
  everything.
- **Gallery:** filter by prompt text, recipe, model family, model file, LoRA, tag, rating and date. The detail view
  shows every setting. **Use these settings** puts them back on the Create page; **New seed** does the same with a
  new seed. Rate (stars), tag, move to the Recycle Bin, send pictures to RulZ Image Tournament or RulZ Image Grid,
  or **Open in ComfyUI** (opens the server's page and shows the file, which carries its workflow, in Explorer).
  Grids have a badge and their own filter (**Grids only**); **Show pictures** lists a test's cells, and **Test these
  settings** opens a picture's settings on the Test page.
- **Settings:** servers, library folder, RAM safety margin, default card, theme.

## Servers

Studio reads the servers set up in RulZ ComfyUI Launcher, and you can add others by address. Servers inside WSL
(and on this PC) are treated as sharing one pool of RAM.

## How jobs are shared out

- **One job at a time per server.** Studio keeps at most one of its jobs waiting in each server's queue, so it can
  still choose the best server for the next one, and your own ComfyUI jobs are never pushed back by a long list.
- **RAM rule.** All WSL servers share the WSL VM's memory, and two servers loading big models at once can crash
  WSL. Before a job that makes a server load models, Studio checks that free WSL RAM covers what the recipe needs
  plus the safety margin (12 GiB by default), counting what other loads Studio just started still need. If not, the
  job waits, and the Queue page says why.
- **Models already loaded.** A server that just finished a Studio job with the same models gets the next one first,
  but only when the server shows it ran nothing else in between.
- **Free VRAM is not a rule.** ComfyUI keeps the last models on the card and frees them only when the next job asks,
  so free VRAM is shown on the Queue page but never makes a job wait.
- **nvfp4 recipes** (Krea 2 Turbo, MiniMax H3 Image) prefer an RTX 50 card; after that, the server measured faster
  for that recipe, then the one with fewer jobs.

## Where things are kept

- Settings, the job list, tests (`tests.json`), prompt sets (`prompt-sets.json`) and Studio's trigger-word list:
  `%APPDATA%\RulZ Studio\`. A damaged entry in the test or prompt-set file is kept in a `.bad` file next to it.
- Pictures: the library folder (default: `RulZ Studio` in your Pictures folder), in `Library\<date>\`, each with a
  `.json` file holding every setting needed to make it again. The gallery's index can be rebuilt from those files
  (Settings, **Rebuild index**).
- ComfyUI also keeps its own copy of each picture in its output folder, under `RulZ Studio\`.
- Pictures and masks an edit reads: the library folder's `Inputs\` folder, one PNG (named by its content hash) plus a
  `.json` file each. Before an edit runs, Studio uploads them into each server's ComfyUI **input** folder, under
  `rulz-studio\`. Studio never removes them from there: clear that folder yourself when it gets big.
- When you change the library folder, Studio **copies** (never moves) the `Inputs\` folder to the new one in the
  background. The copy resumes after a restart, and quitting waits up to 5 seconds for it. If the old folder is gone
  or unreadable (an unplugged drive), its inputs are not copied, and a job that needs one fails with "The picture to
  edit is gone from Studio's input folder": open the picture on the Edit page again.

## Restarts

Jobs are saved before and after each one is sent. After a restart, or if Studio was closed mid-batch, it finds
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

`STUDIO_NO_SERVERS=1` starts the app without contacting any server.
