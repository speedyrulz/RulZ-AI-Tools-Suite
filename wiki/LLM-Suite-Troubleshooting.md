# Troubleshooting

The problems people actually hit, by area: [Engine](#engine) · [Loading models](#loading-models) · [Chat](#chat) · [MCP](#mcp) · [Local API server](#local-api-server) · [Reverse Engineering](#reverse-engineering) · [Phone access](#phone-access) · [Installing](#installing)

## Engine

### llama-server failed to start

The engine card in **Settings → Engine**, or an error when loading a model, says `llama-server failed to start`, sometimes with the explanation *"A DLL that llama-server.exe needs could not be found (Windows error 0xC0000135)"*.

`llama-server.exe` links against DLLs such as the CUDA runtime and OpenSSL. They may work in your terminal but be missing from the smaller PATH an app started from Explorer gets.

1. RulZ already adds `%CUDA_PATH%\bin\x64`, `%CUDA_PATH%\bin` and the usual OpenSSL folders to the PATH it gives `llama-server`. Check that those folders exist on your machine.
2. Otherwise copy the missing DLLs next to `llama-server.exe`. For OpenSSL that is `libcrypto-3-x64.dll` and `libssl-3-x64.dll`.
3. Press **Test** in **Settings → Engine** to try again.

Other codes:

- `0xC000007B`: a DLL of the wrong architecture (32-bit versus 64-bit).
- `0xC0000139`: a DLL of the wrong version.
- `0xC0000005`: `llama-server.exe` itself crashed.

### The engine is "not available"

RulZ couldn't find `llama-server.exe`. Set the folder that contains it in **Settings → Engine** and press **Test**; the card lists every place it looked. See [Building the Engine](LLM-Suite-Building-the-Engine).

### No GPUs are listed

The card says *No GPU devices reported*. Your llama.cpp build was probably made without CUDA (a CPU-only build runs, slowly). Rebuild with `-DGGML_CUDA=ON` or use a CUDA release, and check that `llama-server.exe --list-devices` lists your cards.

### A model fails with "unknown model architecture"

Since **0.25.1** the error says it plainly: *"This llama.cpp build does not support the model type '…'"*. Every GGUF records a model type, and `llama-server` only loads the types it was built with.

1. Update and rebuild llama.cpp (see [Building the Engine](LLM-Suite-Building-the-Engine)), then press **Test**. New model types are added to llama.cpp all the time.
2. If the newest llama.cpp still doesn't list the type, the model was made for a llama.cpp fork or for support that hasn't been added yet. No rebuild helps then: use another model, or the fork the model's page names.
3. On a vast.ai rental the build is a setting, so nothing is rebuilt: see [vast.ai, If something goes wrong](LLM-Suite-vast-ai#if-something-goes-wrong).

### A Basalt model does not load

**Settings → Basalt** says what is missing and what to do. See [Basalt, If something goes wrong](LLM-Suite-Basalt#if-something-goes-wrong).

## Loading models

### Out of memory, or the load fails

- Look at the memory estimate in the load panel and the log (the file icon on the model's chip in the top bar).
- Lower the **context length**; the KV cache grows with it.
- Set the **K cache** and **V cache** to `Q8_0`.
- Turn off the **vision projector** if you don't need images.
- Use **Only GPU n** if you want the model to stay on one card, or let it split.
- Check `nvidia-smi` for other programs using VRAM. Another LLM app that is still running, a game or a browser can hold gigabytes.
- Try a smaller quantization of the model.
- Inkling models failing with "failed to allocate compute pp buffers": lower the **micro-batch** (the estimate suggests one). See [Inkling 2 loop models](LLM-Suite-Loading-Models#inkling-2-loop-models).

### It loads but generates slowly

The estimate probably said **Partly on CPU**. Layers that don't fit in VRAM run on the CPU, which is far slower. Reduce the context or cache size, or pick a smaller model or quantization. See also [speculative decoding](LLM-Suite-Loading-Models#speculative-decoding) for models that have a draft head.

### My model isn't in the list

- Check the folder in **Settings → Models**, and press **Rescan** on My Models.
- Hidden folders (names starting with a dot) and anything deeper than about eight folders are skipped.
- Only the **first** shard (`…-00001-of-0000N.gguf`) of a split model is listed.
- A file that can't be read shows as **Unreadable** with the reason in its details.

### A projector or draft head isn't picked up

Sidecar files must be in the **same folder** as the model, and their names must follow the usual pattern (`mmproj…`, `mtp-…`). In a folder with several models, put the model's name in the sidecar's name (for example `mmproj-Qwen3.5-9B-F16.gguf`) so it goes to the right one. See [Model Library](LLM-Suite-Model-Library#sidecar-files).

### "tensor 'per_layer_token_embd.weight' not found"

The model keeps its per-layer embedding table in a separate GGUF (often named `…-PLE-….gguf`), and the engine was not given that file. Since 0.90.0 the app passes it on its own when it is in the **same folder** as the model. In a folder with several models, put the model's name in the file name so it goes to the right one. See [Model Library](LLM-Suite-Model-Library#sidecar-files).

### "Conflicting thinking settings" or another template error about thinking

The model was loaded with a reasoning effort its chat template does not accept for the request.

1. Update to **0.57.0** or later. Before that, every Writing, Adventure and guided-story request failed this way on a model loaded with `--reasoning-effort` (Qwen4 with `xhigh`, for example), because those requests turn thinking off.
2. Check that the **Reasoning effort** in the model's [Thinking](LLM-Suite-Loading-Models#thinking) settings is a level the template takes (Qwen4: low, high or xhigh).
3. Remove any `--reasoning-effort` from **Extra llama-server arguments** that you now set in the Thinking group instead.

## Chat

### Images are ignored

A message says the model has no vision projector loaded. Use a model with a projector (`mmproj`) file in its folder and keep **Vision projector** switched on in the load panel, then reload the model.

### The model forgot the start of a long chat

The context window filled up and **Truncate middle** dropped older exchanges (your latest question and its tool calls always stay). Load the model with a larger context, use a [handoff](LLM-Suite-Chat#handoff-to-a-new-chat), or switch the behaviour to **Stop and show an error** in the chat settings.

### "The enabled MCP tools take about … tokens"

The tool descriptions alone use most of the model's context. On the MCP Tools page set **Tool loading** to **On demand** (or **Auto**), disable tools you don't need, or load the model with a larger context. See [MCP Tools](LLM-Suite-MCP-Tools#tool-loading-modes).

## MCP

### A server shows an error

Open the server card's **Log**. Common causes:

- `npx` or `uvx` isn't found: install Node.js or [uv](https://docs.astral.sh/uv/).
- A wrong path or missing environment variable in `mcp.json`; check `args` and `env`.
- The server needs a login or key it doesn't have.
- For remote servers, check the URL and the `headers`.

Fix it and press the reconnect button. A syntax error in `mcp.json` is reported when you press **Save & reconnect**.

### The model keeps calling tools

RulZ stops after 12 rounds of tool calls in one reply (80 in a Reverse Engineering session and 400 in a clone session; change those in the Reverse Engineering page's [Options](LLM-Suite-Reverse-Engineering#options)). Tighten your request, disable tools the model doesn't need, or deny the calls.

## Local API server

### Port 1234 is already in use

Another program, often LM Studio's server, is using it. Stop that program or change the **Port** on the Developer page and apply it.

### "System message must be at the beginning"

The model's chat template only allows a system message at the start, and the program sent one later. Claude Code does this. Update to **0.9.1** or later, which moves those messages into the system prompt for Anthropic-style (`/v1/messages`) requests.

### "Model … was not found"

The program asked for a model by a name that isn't in your library. Check that **Answer any model name** (on by default) is on under **Model loading** on the Developer page, and either load exactly one model or pick a **Default model**. See [A model you don't have](LLM-Suite-Local-API-Server#a-model-you-dont-have).

### A model I loaded disappeared

With **Settings → Models → Unload the previous model when loading another** on (the default), a request that makes the API server load a different model unloads the others first. Turn the setting off to keep several models loaded. Models the server loaded itself are also unloaded after the idle time; see [Local API Server](LLM-Suite-Local-API-Server#idle-unload).

### 401 Unauthorized

An API key is set. Send it as `Authorization: Bearer <key>` or `x-api-key: <key>`.

## Reverse Engineering

### "REA: not configured" or "calc: needs Python 3"

The chips on the [Reverse Engineering](LLM-Suite-Reverse-Engineering#before-you-start) page tell you what is missing.

- **REA: not configured**: `mcp.json` has no server named `rea`. Add one on the [MCP Tools](LLM-Suite-MCP-Tools) page (command `npx`, args `-y`, `rea-agents@<version>`, `mcp`). If the chip shows an error, open the server's **Log** there.
- **calc: needs Python 3**: Python 3.8 or later was not found on `PATH`. Sessions still run, but the model has to do arithmetic itself.

### Generating a practice task set fails

**Generate** in **New set…** needs Python 3.8 or later and the Visual Studio Build Tools (the C compiler) on this PC, because it compiles every task program. Without Python the app says *"Python 3.8 or newer was not found"*. See [Task sets](LLM-Suite-Reverse-Engineering#task-sets).

### "Practice task … cannot start: the kit's copy of its binary is missing"

The kit still lists the task, but its compiled program is gone from `bin/<task id>/` in the set's folder, usually because the kit folder was copied or moved without its `.exe` files.

Before 0.90.1 the app started the session anyway: the model found an empty folder and the attempt was graded **Failed**. Leave sessions from that time out of your scores and training data.

To get the programs back:

1. Update the RE training kit to the version of December 25, 2026 or later.
2. Open a terminal **in the kit folder**.
3. Run this with the folder of the set (the app's message has the full command since 0.107.1). For the Original set that is `build`, for a generated one `sets/<id>`:

```
python -m kit.generate --rebuild build
```

It compiles only the missing programs, from the set's own sources in `src/`, and checks each one. Task ids and answers stay the same, so your results still count. It needs the same [tools as making a set](LLM-Suite-Reverse-Engineering#task-sets).

**Don't generate the set again with its old seed.** The same seed gives other tasks since that kit version, so the programs would not match the answers. If `src/` is gone too, make a new set.

## Phone access

### The switch says Tailscale isn't connected

Under **Settings → Phone access**: *"Tailscale isn't connected on this computer."* Phone access listens only on this computer's Tailscale address, so start Tailscale and sign in; the app keeps checking. If it says that a port (with its number) *is already used by another program*, choose another port there. See [Writer for Android](Writer-Android-App#pair-with-the-computer).

### The phone is refused after wrong codes

After 10 wrong pairing codes from one address the computer stops listening to that address for 10 minutes. Wait that long, then type the code shown in **Settings → Phone access** (the eye button shows it).

## Installing

### Windows SmartScreen blocks the installer

The installer isn't code-signed. Choose **More info → Run anyway**.

### `npm run build:win` fails with "Cannot create symbolic link"

electron-builder unpacks signing tools that contain symlinks, which Windows only allows with **Developer Mode** on or an elevated terminal. Enable Developer Mode (Settings → System → For developers) and run the build again.

## Still stuck?

Press **F12** to open the developer tools and look at the Console, check the model's log from the top bar, and open an [issue](https://github.com/speedyrulz/RulZ-AI-Tools-Suite/issues) with the error text. Remove any API keys and tokens first.
