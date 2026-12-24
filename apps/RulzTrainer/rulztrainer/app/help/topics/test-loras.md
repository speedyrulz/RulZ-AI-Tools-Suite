---
id: test-loras
title: Test LoRAs
group: Compare
families:
- all
settings: []
replaces: []
dropped: []
summary: Render your LoRAs at several strengths on the same prompts, see which looks most like your subject, and which one the test suggests.
---
Test LoRAs answers "which of my LoRAs is best, and at what strength?". It renders each file on the same prompts and seeds at every strength you list, and scores every picture as the training probes are scored. Open it from Compare.

## What you choose

- The LoRA files: final, best and step saves of your runs. All of them must come from the same base model.
- Prompts, seeds and strengths.
- **Also render without the LoRA** (ticked for a new test): one more column with the base model alone, to compare against.
- **Also load** (optional): up to four other LoRAs at fixed strengths, on in every picture of the test.

## Also load

Use it to test your LoRA beside a detail or style LoRA you will use with it. Each file keeps the strength you give it (0 to 2) in every picture. The column without the LoRA has these files too, so it shows what your LoRA adds to them. The scores include their effect, so they do not compare with the scores of your training run.

The results say how many layers of each file matched the model. A partial match warns. A file that matches nothing stops the test. OFT, DoRA, combined and GLoRA files cannot be added.

It works on this PC with one GPU, not yet on a vast.ai instance or two GPUs. The extra files need more memory on the graphics card.

## What you get

A grid of pictures, a score table, the best strength of each LoRA and the winner. The winner is the highest likeness score.

The score does not see everything, so each column also shows:

- **Framing:** how many pictures kept the framing their prompt asks for (headshot, waist-up or full body). Prompts that name no framing are not counted.
- **Soft:** the pictures are much less crisp than in the other columns.
- **Copy:** a picture is very close to one of your training photos.

A measure that could not run says why. The copy check downloads about 99 MB the first time.

## Test by itself when a run ends

**Test the LoRAs when a run ends** (off by default; **Settings** > **This PC**, or the classic Queue section) tests every run that finishes on this PC, before the next queued run starts. It takes the best, final and 2 newest saves at strengths 0.8, 1.0 and 1.2, and once without a LoRA. That is up to 52 pictures, roughly 17 to 52 minutes. Sleep or shutdown waits for it.

- The message names the winner, or says that no save beat the base model. It also says when nothing passed the other checks, for example because a picture copies a training photo. On a channel you already had, tick the two automatic test events under **Notifications**.
- Not tested: runs you stopped, failed runs, video, races, fine-tunes, LoRA Isolation and per-person runs, Wan 2.2 A14B, and runs with block swap but no **Sampling model** (the test loads the whole model). The line under the switch gives the reason for the last run. Where the settings decide it, the summary before a start says so too.
- A run, a LoRA test or a scoring you started by hand goes first. If an intruder reduction run keeps the GPU for 60 minutes, the test is dropped with a message and the queue goes on.
- It never records a **Pick** for you.
- It works for runs on this PC, not yet on a vast.ai instance. A run that ends while the WebUI is closed is not tested.

It has not been tried on a real GPU yet.

## Pick

**Pick** on a column gives you that file. When you download it or copy it to ComfyUI, the column's strength is remembered for the file's [info card](topic:using-in-comfyui). This works only for the file the test used.

## Suggested

Under the winner, **Suggested** names the file and strength the test would take: the highest likeness among those that kept the framing, are not soft and copy nothing. When two are within 2 points it takes the lower strength. It says what it counted and what it did not check.

It is advice only. Its limits are not yet checked against many real tests, so look at the pictures before you decide. When no save looks more like your subject than the model without a LoRA, it says so.

Tests made by an older version open as before, without these measures.

See [Blind compare and your votes](topic:blind-compare) to judge two columns yourself.
