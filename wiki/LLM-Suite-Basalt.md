# Basalt

[Basalt](https://github.com/jesdga95/basalt) is a second engine for models on your own PC, next to llama.cpp. It is an open source program (MIT) by another developer, made for one job: running a fixed list of models as fast as possible on RTX 50-series cards. Since 0.109.0 LLM Suite can install it, find and download its models, and use them like any other model.

Both engines work side by side. A `.gguf` file runs on llama.cpp, a `.basalt` file (a *pack*) runs on Basalt. You choose the engine by choosing the file; there is no switch.

## What you need

- **An NVIDIA RTX 50-series card.** The released Basalt runs on no other card. A second, older card in the same PC does not get in the way, but the release does not use it.
- **NVIDIA driver 580 or newer.**
- **About 1 GB of disk space** for Basalt itself, and enough RAM for the part of a model that does not fit on the card. Packs are large: 34 GB for the smallest Qwen4-35B-A3B from Basalt's author.

## Install it

1. Open **Settings** and go to **Basalt**, below **Engine**.
2. Press **Install**. About 0.6 GB is downloaded: Basalt, a Python of its own with its packages, and NVIDIA's cuBLAS library (about 400 MB, skipped when your PC already has one).
3. When the card says it is ready, it names the version and the graphics card Basalt will use.

Everything goes into the `basalt` folder of the app's data. Nothing is installed for the whole PC, and **Remove** deletes it again; your `.basalt` models stay.

You can stop an install at any time. A Basalt that was already there keeps working when an update fails or is stopped, and models that are running keep running during one.

**Check for updates** asks GitHub, only when you press it. **Update to X** then installs the new release and removes the old one once no Basalt model is loaded. A release that was built again under the same number is offered too.

What a stopped or failed first install has already downloaded is kept for the next try. **Remove**, next to **Install**, deletes it.

<details>
<summary>How the download is checked</summary>

- Releases of `jesdga95/basalt` are signed. The app has the public key built in and refuses a release whose signature is wrong.
- Every downloaded file is compared with its sha256 checksum. The versions of uv (which sets up Python) and cuBLAS are fixed in the app.
- The app then runs Basalt's own check (`basalt doctor`), and only uses the new version when that finds nothing wrong with the installation.

</details>

### Your own build or fork

- **Basalt folder**: for a Basalt you built or unpacked yourself. Give the folder, its `bin` folder or `basalt.exe`. The app never updates or deletes it. **Set up** only adds the Python environment (`.venv`) there. Empty the field to go back to the Basalt the app installed.
- **Advanced, Releases from**: another GitHub repository (`owner/name`) to install releases from, such as a fork. Its releases are not checked against a signature, only against the checksums in their own release file.

## Get a model

In **Discover**, set the switch at the top from **GGUF** to **Basalt**. The list then holds the Hugging Face repositories tagged `basalt`. Open one, pick a pack and press **Download**.

- A pack holds the whole model with its drafter and image encoder, so there is no projector or draft file to choose.
- A pack split into `NAME-01.basalt`, `NAME-02.basalt` and so on is one entry, and all its files are downloaded together. Keep them in one folder and do not rename them: Basalt finds the later files by name.
- The app cannot say before the download whether a pack fits, because only Basalt can work that out from the file. It does say when a pack cannot run: no RTX 50-series card, too little disk space, or far too little memory.

Packs you already have can be put anywhere in your models folder. They appear in **My Models** with a **Basalt** badge.

## Load it

Open **Load a model** as usual. A Basalt model has its own, shorter list of settings:

| Setting | What it does |
| --- | --- |
| **Context length** | Empty means as long as fits, up to the model's own maximum. |
| **GPU** | Automatic takes the first card Basalt can run on, even if that is not GPU 0. |
| **KV cache** | How exactly the memory of the chat is kept. Automatic takes the 8-bit format Basalt recommends for the model. A smaller one takes less VRAM. |
| **Speculative decoding** | The drafter inside the pack, and how many tokens it drafts at most. Shown when the pack has one. |
| **Faster repeated text** | Basalt's prompt lookup: it copies longer passages that already appeared in the chat, where it expects more from that than from the drafter. On by default, as in Basalt. Every model has it except GLM, Mistral 5 Nano and Muse Glimmer 1.5. With speculative decoding off it does nothing. (0.110.0) |
| **Reading images** | Where the image encoder runs, or off. Shown when the pack has one. |
| **Parallel requests** | How many requests are answered at once. Each can use the whole context. |
| **Advanced** | VRAM and RAM to leave free, the most RAM for experts, RAM for earlier chats, the seed and extra Basalt arguments. |

Thinking, the thinking budget and the sampling defaults work as for other models.

**The memory estimate comes from Basalt.** The first one for a model can take a few seconds; until then it says **Working out the memory**. For a mixture-of-experts model (such as Qwen4-35B-A3B), Basalt keeps as many experts on the card as fit and the rest in RAM:

- **Fits in VRAM**: all experts are on the card and stay there with the whole context in use.
- **Partly in RAM**: some are in RAM, or move there as the chat grows, because the chat's memory takes their room. This is normal for these models and not a warning. A shorter context or a smaller KV format keeps more of them on the card.
- **Likely out of memory**: the line below names the longest context that starts, or Basalt's reason.

**While it loads** the model is listed with **Checking memory** first. Basalt is asked once more there, with the memory that is free now. A model that does not fit is taken off the list again, and the message gives the reason. You can stop a load at any point.

## What works, and what does not

Chat, tools, images, Writing, Adventure, Reverse Engineering, Datasets, judges, the [API server](LLM-Suite-Local-API-Server), the load-settings benchmark and unloading idle models work with both engines.

These are parts of llama.cpp and are not offered for a Basalt model:

- Quantizing and measuring quality. Working a refusal map out needs llama.cpp as well, but a map you already have works
  here; see [Decensor on a Basalt model](LLM-Suite-Loading-Models#on-a-basalt-model-01140).
- GPU layers, tensor rules, custom chat templates and pinning a llama.cpp build.
- [Fast resume](LLM-Suite-Loading-Models#fast-resume-0680): long chats with a Basalt model are not saved to disk.
- Embeddings, so document folders need a GGUF embedding model. It can be loaded next to the Basalt model.
- Rentals on vast.ai.
- LoRA adapters. Basalt 0.11.0 cannot load them, and the load settings say so. A newer version that can will be offered them for the models it supports.
- DRY. **XTC** works, but looks at the 64 likeliest tokens at most.

**Continue** goes on without thinking. A few models (Muse Glimmer, Inkling 2, Mistral 5) cannot continue a reply and write a new one instead.

## Other programs

Programs that use the app's API server need no changes. They can go on sending llama.cpp settings, and the app translates them for Basalt. What had to be left out or changed is listed with the request in the log on the Developer page. Pictures and files must be sent with the request itself: Basalt is started so that it opens no files or web addresses named in one. See [Local API Server](LLM-Suite-Local-API-Server#models-that-run-on-basalt).

## If something goes wrong

- **Settings, Basalt** says what is wrong and what to do: **Set up** fetches a missing part, **Check again** looks once more. Loading a model looks again too, so after a driver update or a change in your virus scanner you can simply load it once more.
- The model's log starts with the full command. Lines beginning with `[option skipped]` or `[option changed]` name settings this version of Basalt does not take, lines beginning with `[request]` what was changed or left out of the app's own requests.
- When Basalt's engine has crashed, the model may still be listed. The next request starts it again, and so does loading the model once more.
- When a load fails, the message is Basalt's own reason. *No VRAM is left for the expert cache*: use a shorter context or a smaller KV format, or close other programs that use the card.
