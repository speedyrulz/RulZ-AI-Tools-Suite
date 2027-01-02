# vast.ai

Run a model on a GPU you rent from [vast.ai](https://vast.ai) and control everything from the app (0.29.0+). Open the page with **Ctrl+9**.

Only the model server runs on the rental (`llama-server`, or NInfer for [NInfer models](#ninfer-models-0910)). Chats, the REA tools, the programs you take apart, recordings, grading and the scoreboard stay on this PC.

The connection is an ssh tunnel that reconnects by itself; the server on the rental is not reachable from the internet.

> **Not yet tried on a real rental.** The page has been tested with simulated vast.ai answers and with the instance scripts in a local shell only. The exception is [NInfer](#ninfer-models-0910): its install, load and quality check scripts have also run on a rented RTX 5090.
>
> Keep the vast.ai website open the first time, check there that a stopped instance is stopped, and [open an issue](https://github.com/speedyrulz/RulZ-AI-Tools-Suite/issues) if something goes wrong.

## What you need

- A **vast.ai account** with credit, and an **API key**. Type it under **Account**, or let the app use `VAST_API_KEY` or the key of the `vastai` command-line tool. A key typed in the app is stored encrypted for your Windows account. While that saved key cannot be read, the app says so and uses no other key in its place: paste it again, or press **Forget saved** (0.115.0).
- An **ssh key** in `.ssh` in your user folder that is on your vast.ai account. The Account card shows whether it is, and can add it. Windows' OpenSSH Client must be installed (Settings → System → Optional features).
- A **Hugging Face token**, only for gated or private repositories. It is used on this PC only: the instance gets a short-lived download address instead of the token. If Hugging Face gives none, download the file to this PC and add it from here.

## Rent, start, stop, destroy

Search vast.ai's offers, rent one, and start, stop or destroy it from the app. Only clicks in the app's window spend money, and nothing is rented before you confirm the price.

- **Stopping** keeps the disk, which vast.ai **still bills**.
- **Destroying** deletes the instance **and its files**, and asks first.

<details>
<summary>More details</summary>

1. **Rent an instance** searches on-demand offers. Fill in the fields below, then press **Search offers**.
2. Press **Choose** on an offer. The confirmation (**Rent this instance?**) shows the price per hour, the disk and traffic costs and your balance. There you can set the [auto-stop](#auto-stop) limits (**Stop when idle**, **Idle minutes**, **Hard cap, hours after it starts**) and pick a model to **Set up a model once it runs**.
3. The instance appears as a card with its state, cost so far, GPUs, connection and the models on it.

**Search fields**

| Field | Good to know |
| --- | --- |
| **For model** | Raises the minimum video memory to what that model needs. |
| **Min video memory, GB**, **GPU name**, **Most GPUs** | An empty GPU name means any. |
| **Max price, $/hour** | Empty means no limit. |
| **Disk, GB** | The size of the disk you rent; it is part of the price. |
| **Min reliability, %**, **Min download, Mbps** | Lower them when no offer matches. |

- Click a column heading to sort by it; **DLPerf/$/hr** (0.30.0+) is vast.ai's speed score per dollar and hour.
- vast.ai returns at most 64 offers, a different selection each time, so a new sort column searches again.
- The window keeps the last used settings (0.30.0+); auto-stop itself is on again for every new rental.

**What the app does and does not do by itself**

- Loading a model, a batch run, an API request and a phone never rent or start anything; the model picker sends you to this page instead.
- If the price rose between the search and your confirmation, the app refuses instead of paying more.
- If vast.ai's answer to a rent request is lost, the request is not repeated: the app looks for the instance by its label first.

**An instance rented elsewhere.** **Attach an instance** uses it: the app never destroys it, and leaves it alone while something else uses its GPU. The exception is an instance from a rent request of the app that got no clear answer: attaching it makes it the app's own rental, with the limits you chose when renting (0.115.0). The same goes for one missing after the [list of rentals was damaged](#if-something-goes-wrong).

Several instances can run at once.

</details>

## Favorite and ignored machines (0.46.0)

Mark a vast.ai machine as a favorite or ignore it. The lists are shared with every RulZ app that rents on vast.ai.

- **Favorite:** the star on an offer lists that machine first. **Ignore** hides it from every later search. Both take an optional note.
- **Show hidden machines:** "N ignored · Show" brings the hidden ones back, with **Un-ignore** on each. A machine you ignored after searching is refused when you rent.
- **Machines you already rent:** a rental's card has **Favorite** and **Ignore this machine**. They only change the list; the rental keeps running.
- **What is marked:** the machine (vast.ai's machine id), not the single offer. A machine is on one list only.
- **See and edit the lists:** Settings, **vast.ai machines**, lists both.
- **Shared file:** the lists live in `%APPDATA%\RulZ AI Tools Suite\vast-machines.json`. If the file cannot be read, nothing is hidden or listed first, and the app says so.

## Auto-stop

| Limit | Default for instances rented here |
| --- | --- |
| **Stop when idle** | 30 minutes without use. Requests from the API server and phones do not count as use unless you switch on **API and phone requests count as use** (**Auto-stop** on the card) |
| **Hard cap** | 12 hours after it started, used or not. **Extend cap** adds hours |

Before either stop, a 60-second countdown with **Keep running** appears. The top bar shows what the rentals cost per hour and the next countdown.

- An **attached** instance has no limits unless you switch them on.
- The hard cap also stops a rental made in the app that never gets past starting (0.115.0). The idle limit counts only once it runs.
- One that starts again outside the app, or that vast.ai does not list for a while, is given up to 20 minutes to come up before an old hard cap stops it (0.115.0).
- A rental that has been starting for 30 minutes says so on its card (0.115.0).
- The app does not stop an idle instance while a GPU on it is busy with something else.
- Quitting the app asks what to do with running instances. Since 0.95.11 it also warns when a rent request got no clear answer, or when vast.ai does not say whether a rental is running. The app can't stop those itself: **check vast.ai**, because they may cost money.

A small **watchdog** on the instance enforces the same limits when the app is closed or the PC is off; the card says whether it is armed. **If it is not armed, the instance cannot stop itself when the app is closed**: stop it from the app or the website when you are done.

<details>
<summary>How the watchdog and the time limit work after a restart</summary>

- On a rental made in the app the watchdog starts again by itself at every start, also one from vast.ai's website, and the time limit then counts from that start.
- A rental made with a version before 0.67.4 keeps its old start program. After starting it on the website, open the app once: it checks the watchdog and replaces it with the new one.
- The app itself also counts the limit from the last start (0.68.1+), even when it was closed at that moment; hours added with **Extend cap** are kept.
- It asks the rental when it started, so a limit that is already due waits up to five minutes until the rental can be reached.

</details>

## Models on an instance

Send a model to the rental from this PC or Hugging Face; **Set up** installs llama.cpp and the model there, and it then loads like a local one.

<details>
<summary>More details</summary>

Under **Remote models**, press **Add a model** and choose where the files come from:

- **A model in my library** — its files are uploaded from this PC over ssh, with resume and checksums, including its vision projector and draft model.
- **Hugging Face** — the file is downloaded on the instance.
  - Give the repository, revision and file name; split files are found from any part. A bucket works too.
  - From 0.31.0 files of 64 MB and more use 16 connections, with the speed shown while it runs.
  - A download that was cut off goes on where it stopped, and its checksum is checked.
- **A NInfer model** — see [NInfer models](#ninfer-models-0910).

**Set up** on the instance's card installs two things:

1. The llama.cpp Linux CUDA build with the same build number as the one on this PC, checked against the checksums GitHub publishes.
2. The model's files.

If a file on this PC changes later, the app asks for Set up again; only what changed is sent.

A model that is set up appears in the [model picker](LLM-Suite-Loading-Models) with a vast.ai badge and loads like any other. It then works in [Chat](LLM-Suite-Chat), [Reverse Engineering](LLM-Suite-Reverse-Engineering), [Writing](LLM-Suite-Writing-Mode), [Adventure](LLM-Suite-Adventure-Mode) and the [API server](LLM-Suite-Local-API-Server).

- The API server and phones use it only while it is already loaded.
- The writing benchmark and the load-settings benchmark use models on this PC only.

</details>

### LoRA adapters on a rental

A model on a rental can be loaded with LoRA adapters, just like one on this PC.

<details>
<summary>More details</summary>

Since **0.40.0**, a remote model's **Load settings** have the same **Adapters** section as a model on this PC (see [LoRA adapters](LLM-Suite-Loading-Models#lora-adapters)):

1. Open the remote model's **Load settings**, tick the adapters, set their strengths and **Save**. Settings per mode can have their own adapters.
2. Run **Set up** for the model on the instance. The adapter files are uploaded from this PC's models folder, even for a model that comes from Hugging Face.
3. **Load** the model. Its adapters are passed to `llama-server` on the instance, and each chat can change their strengths as usual.

After changing the adapters, run **Set up** again: a load whose adapter is not on the instance stops and says so. The instance card does not show that an adapter is missing.

**Which adapters are offered** depends on the model's architecture.

- A model from this PC uses the architecture of its file.
- For a model from Hugging Face, the app reads only the first part of the file from Hugging Face (usually 1 MB, at most 32 MB) when you save it, using your Hugging Face token for gated repositories.
- Models saved before 0.40.0 are read once when the app starts.
- If the read fails, for example while offline, the section says the architecture is not known yet; saving the model again tries once more.

</details>

### NInfer models (0.91.0)

Qwen4-35B-A3B can run on a rented RTX 5090 with [NInfer](https://github.com/Neroued/ninfer), a faster engine than llama.cpp for this model. It needs **one RTX 5090** and a **CUDA 13.1 driver or newer**.

<details>
<summary>More details</summary>

Under **Remote models**, press **Add a model**, choose **A NInfer model** and pick the model. Only the models the app knows are offered, for now **Qwen4-35B-A3B (NInfer)** (34 GB, a single `.ninfer` file from Hugging Face).

On one RTX 5090 it read prompts 5 to 14 times faster than llama.cpp with a Q4_K_XL GGUF and wrote about twice as fast; its weights are slightly less exact (perplexity 2 to 4% higher). The numbers are in the [plan](https://github.com/speedyrulz/RulZ-AI-Tools-Suite/blob/main/apps/rulz-llm-suite/docs/ninfer-rental-plan.md).

**Rent and set up**

- **Rent**: with a NInfer model chosen, the offer search is set to one RTX 5090, a CUDA 13.1 driver or newer, 30 GB of GPU memory and 28 GB of RAM. Those fields are shown as set.
- **Set up** installs the NInfer build this app version uses (published with the app's releases, checked with its sha256) and downloads the model.
- The image needs glibc 2.38 or newer; the default vast.ai image has it. If it does not, Set up says so.

**Load settings**

| Setting | With NInfer |
| --- | --- |
| Context length | Empty = 131,072 |
| KV cache | f16 or q8_0 for both K and V; others are refused |
| Draft | On or off; the model's own draft length is used |
| Vision, parallel requests, thinking, thinking budget, seed | Used |
| Extra arguments | Passed to `ninfer-serve` |
| llama.cpp's GPU settings (layers, split, CPU MoE, batch sizes, flash attention, mmap) | Do not apply and are ignored |
| LoRA adapters, a chat template file, tensor placement rules | Refused with a message |

**Loading**

- **Before it starts**, the app checks that the first GPU has room for the weights NInfer puts there (20.2 GiB for Qwen4, plus 512 MiB): on an instance the app did not rent it refuses, otherwise it warns.
- A load takes about half a minute once the files are on the instance.
- The app shows NInfer's own stages (0.95.0): loading the weights (about 6 s for Qwen4), preparing the GPU (about 20 s with no other output), starting the runtime, reserving host memory and calibrating the draft.
- During the quiet stretches (the weights, the GPU setup, reserving host memory) the bar keeps moving slowly, so a load that is still working does not look stuck.
- NInfer takes nearly all of the card's memory for its context cache; that is expected.

**While loaded (0.93.0)**

- The model's row on the rental card shows the share of drafted tokens NInfer accepted and of prompt tokens it reused from its cache, since the model loaded.
- A low draft share means the draft costs more than it saves for that kind of text; turn the draft off in the load settings to compare. NInfer already shortens its draft when little of it is accepted.

**Room for context (0.95.0)**

- NInfer plans its context memory (GPU and system RAM) when it starts. The rental card shows how many tokens it has room for, for all conversations and its prompt cache together (about 508,000 for Qwen4 with the fp8 cache on an RTX 5090).
- The app keeps that number per GPU and per memory setting (KV cache, vision, draft, parallel requests).
- The load settings then show it under **Context length**, and warn when the context times the parallel requests needs more.

**Check quality (0.95.0)**

- **Check quality** is on the rental card, with the model set up and nothing loaded on that instance. It takes about a minute on an RTX 5090, and the model cannot be loaded on that instance while it runs.
- It runs NInfer's perplexity test (`ninfer-perplexity`, fp8 cache, 4,096-token windows) on 500 KB of public-domain books from NInfer's own test set, downloaded once from GitHub and checked against its checksum.
- The card shows the score next to what was measured for the same file (9.123 for Qwen4; 8.784 for the Q4_K_XL GGUF on llama.cpp; lower is better).
- A score more than 2% higher says the file or the NInfer build is not the one measured.

**Tokens and other programs (0.92.0)**

- After a load the app reads the context size and whether vision is on from NInfer, and Chat counts tokens with NInfer's own counter.
- Programs that use the [API server](LLM-Suite-Local-API-Server) get the context size (`/props`) and token counts (`/tokenize`) from the app, as NInfer has no such endpoints (0.95.11; they answered 404 before). The other llama.cpp-only endpoints (`/slots`, `/apply-template`, `/completion`, `/embeddings` and the like) answer 404 and say why.

**Room for the answer**

- The API server's [Room for the answer](LLM-Suite-Local-API-Server#fixes-to-requests-0860) fix works in Anthropic requests (`/v1/messages`, what Claude Code sends) when it leaves at least 1,024 tokens to think, the least NInfer takes; with a smaller limit the request goes as it was sent.
- NInfer reads no thinking budget from Chat Completions or Responses requests, so none is added there.
- Every effort level is accepted.

**Sampling (0.92.0)**

| Value | What NInfer takes |
| --- | --- |
| top_k | 0 to 20 (the default of 40 is sent as 20) |
| temperature | 0 to 2 (0 to 1 in Anthropic requests) |
| top_p, min_p | 0 to 1 |
| presence and frequency penalties | -2 to 2 |

The app moves a value outside to the nearest one it takes. Avoided words, token probabilities and stop strings past the fourth are left out, as NInfer has no such samplers. The API server's request log says what was changed.

</details>

## Tool calls of a remote model

Someone else's machine could tamper with the model's answers, so a remote model's tool calls ask first more often.

<details>
<summary>More details</summary>

The machine belongs to someone else, who could read what is sent to the model and make it answer anything, tool calls included. So with a remote model:

- **Always allow** and "don't ask" cover only static analysis and opening a program, and only for the files of that Reverse Engineering session (the target, a practice task's folder, a clone's output folder).
- Every other tool call asks first, **Allow this tool in this chat** lasts until the app closes, and a batch run refuses such calls.
- In a chat, the model must have opened the program itself first, and reading REA's stored evidence always asks.
- A practice run on an instance needs REA to be a local program in `mcp.json`, not an HTTP server.
- A link that is already inside the analysed folder is followed.

Models on this PC are not affected.

</details>

## Practice tasks in parallel

[Batch runs](LLM-Suite-Reverse-Engineering#batch-runs) can use one or more rentals and several tasks at once on each. Every task needs its own REA process on this PC, about 1.3 GB of RAM each, so this PC's memory is usually the limit.

## If something goes wrong

Fixes for the common problems, such as a model that the rental's llama.cpp build is too old for.

<details>
<summary>More details</summary>

- **"The llama.cpp build on … does not support the model type"** (before 0.31.1: *unknown model architecture* in the log) — the model is newer than the build on the rental, which is by default the same build as this PC's `llama-server`.
  1. Open **Advanced** on the vast.ai page, set **llama.cpp build for instances** to a newer tag from the [llama.cpp releases](https://github.com/ggml-org/llama.cpp/releases) and save.
  2. Within about a minute **Install the engine** appears on the rental's card; press it, then load again. The model files stay.

  This does not change the build on this PC: a copy of the model in your own library still needs [llama.cpp on this PC updated](LLM-Suite-Building-the-Engine).
- **"That offer is not available any more" for nearly every offer** — a bug in 0.29.0. Update to 0.30.0.
- **The card says the watchdog is not armed** — the instance cannot stop itself when the app is closed. Stop it from the app or the website when you are done.
- **A rent is shown as being checked** — vast.ai did not answer. The app keeps looking for the instance for about ten minutes. Check the website before renting again.
- **The connection is lost** — loaded models reconnect by themselves. If that fails for two minutes the model is unloaded; load it again, and a server that kept running is used again.
- **The host key of the instance has changed** — the connection is refused because the instance answers with another key than before. If you expected that (vast.ai rebuilt the instance, for example), press **Forget host key** on the card (0.95.2); the app then connects and remembers the new key. Otherwise destroy the instance.
- **An instance still shows after Destroy** — it stays in the list until vast.ai no longer reports it. Check the website if it does not go away.
- **"It is still starting although a stop was sent"** (or *still running*) — vast.ai did not carry out the stop within two minutes. Press **Stop** or **Destroy** again, and check the website: it may still cost money (0.115.0).
- **The list of rentals was damaged** — the app keeps the old file and names the rentals on your account that are missing from the list. Attach them here, or destroy them on vast.ai. An attached one is the app's own rental again, with the usual limits counted from then: 12 hours, and 30 minutes idle (0.115.0). Leave an instance alone that another PC with the app uses: it would get these limits too.
- **"vast.ai does not list this instance on the account of the key in use"** — it was probably destroyed. If it belongs to another vast.ai account, **it may still run and cost money**: check that account on the website. Remove it from the list once you are sure. Attached again later, it is the app's own rental with the usual limits.

</details>
