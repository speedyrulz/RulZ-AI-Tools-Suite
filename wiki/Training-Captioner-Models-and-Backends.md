# Models and Backends

The app talks to a vision-language model through an **OpenAI-compatible chat API**. It can either start **llama.cpp's `llama-server`** for you (*managed*) or use a server you already run (*external*). Pick one under **Settings ▸ Backend**.

A third way, since 1.8.0, is [Caption on vast.ai](Training-Captioner-vast.ai): the app rents a GPU, installs llama.cpp there and downloads one of its recommended models (or a custom Hugging Face model) for that one job. It does not use the backend settings below.

## Managed backend (llama.cpp)

This is the default and the only mode that can split a model across GPUs for you.

### What you need

1. **llama-server.exe**: see [Installation](Training-Captioner-Installation#4-get-llamacpp-for-the-built-in-managed-backend)
2. A **vision-capable GGUF model**
3. Its **mmproj** (vision projector) GGUF

Without the mmproj file a model cannot see images, even if it is a "VL" model. Download both files from the same model page and keep them in the same folder.

### Choosing a model

Families that llama.cpp supports for vision include **Qwen-VL**, **Gemma 3 / Gemma 4**, **MiniCPM-V**, **InternVL** and **Mistral Small** vision. Look for a repository that ships a file named something like `mmproj-*.gguf` next to the main model.

Rules of thumb:

| Choice | Guidance |
| --- | --- |
| **Size** | 7–12B models caption well and are fast. 25–30B models write more accurate and detailed captions but need two GPUs or a big card. |
| **Quantisation** | `Q8_0` is nearly lossless; `Q5_K_M` / `Q4_K_M` are much smaller with small quality loss. Smaller quants leave VRAM for context and parallel requests. |
| **Mixture-of-experts (MoE)** models such as "26B-A4B" | Only a fraction of the weights run per token, so they are fast for their size, but all the weights still have to fit in VRAM. |
| **Thinking models** | Keep **Disable thinking** on (see below) unless you specifically want reasoning. |
| **Content** | Use whichever models you like; the app does not filter. Choose a model whose own policy suits your dataset. |

### Settings to fill in

- **Model (.gguf)** and **Vision projector (mmproj)**
- **Context per request**: the default 4096 is enough for one image plus a caption on most models. An image takes several hundred to a few thousand tokens depending on the model and *Resize longest image side*. Raise it if the log says the prompt does not fit.
- **GPU layers (`-ngl`)**: 99 puts the whole model on the GPU(s). Lower it to keep some layers on the CPU if you run out of VRAM (much slower).
- **Extra llama-server args**: anything else, e.g. `--flash-attn on`. Passed straight through.
- **RAM**: since 2.8.3 llama-server's prompt cache is off. It kept a copy of every finished prompt in RAM, up to 8 GB per server, and no other image ever used it. Captions and speed stay the same. To turn it on again, add `--cache-ram 8192` to the extra args.

See [Settings Reference](Training-Captioner-Settings-Reference) for everything.

### What the app runs

For each server it launches something like:

```
llama-server.exe -m <model> --mmproj <mmproj> -ngl 99 -c <context x slots> -np <slots>
                 --host 127.0.0.1 --port <port> --reasoning off
```

With **Disable thinking** unticked, `--reasoning off` becomes `--reasoning-budget <Thinking limit>`. Servers only listen on `127.0.0.1` (your own machine). The command line for each server is printed at the top of **View ▸ Log** (API keys and tokens in the extra args show as `***`).

The servers start the first time you caption, then **stay loaded** so later batches start instantly. They are restarted automatically if you change any model, GPU or thinking setting, and stopped when you choose **Server ▸ Stop Servers** or close the app. **Server ▸ Start Servers** loads them in advance. While a job is running on them, *Start Servers* is unavailable and *Stop Servers* asks before stopping the job and the servers. They also close if the app crashes.

### Thinking models

Many recent models "think" before answering. For captioning that wastes time and, with a small token limit, can use the whole budget and return an empty caption.

- **Disable thinking** (Settings ▸ Generation, **on by default**) turns thinking off at the server and in each request.
- If you want thinking, untick it and set a **Thinking limit** (default 1024 tokens; `-1` = unlimited, which sends no token cap at all). The limit is added on top of *Max new tokens*. It is only enforced for the managed backend.

## Using an external server

Choose **External OpenAI-compatible server(s)** and fill in:

- **Endpoint URLs**: one base URL per line, e.g. `http://127.0.0.1:1234/v1`
  - `/v1` is added unless the address ends in a version of its own. Addresses such as `…/api/v3` or `…/v1beta/openai` are used as they are (since 2.8.4).
  - A full request URL ending in `/chat/completions` works too (since 1.5.0).
  - Without `http://` or `https://` in front, a hosted address gets https, so your API key and images are not sent unencrypted. An address on this PC or your network, or one with a port, gets http (since 2.8.4).
  - Servers on this computer (`127.0.0.1`, `localhost`) are reached directly even when Windows has a proxy set.
- **Model name**: required by LM Studio and Ollama (the name shown in that program)
- **API key**: only if the server asks for one

Works with LM Studio, Ollama (`http://127.0.0.1:11434/v1`), vLLM, a `llama-server` you started yourself, or any hosted OpenAI-compatible endpoint.

**Parallel captioning:** list several URLs and images are shared out between them. The **GPUs** tab's *Concurrent requests per server* is then the number of simultaneous requests per URL.

Limits of external mode:

- The app cannot start or stop the server, split it across GPUs, or enforce the thinking limit. Configure those in the other program.
- The model must accept images in `image_url` messages (a vision model with its projector loaded).

## Reference timings

Measured on an RTX 5060 Ti (16 GB) + RTX 4060 Ti (16 GB), 8 photos, *Natural language* prompt, thinking disabled:

| Mode | Model | Time per image |
| --- | --- | --- |
| Parallel (1 copy per GPU) | Qwen3.5-9B Q8_0 | about 2.8 s |
| Split (one model over both GPUs) | Gemma 4 26B-A4B Q5_K_M (17.8 GB) | about 2.4 s |

With thinking on (limit 256) the 9B model took about 6.1 s per image. Your numbers will vary with GPU, model, image size and caption length.
