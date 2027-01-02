# RulZ LLM Suite

RulZ LLM Suite is a Windows desktop app for running large language models on your own computer. It keeps a library of your GGUF model files, loads them into **your own [llama.cpp](https://github.com/ggml-org/llama.cpp) build**, and adds a chat interface, MCP tool calling and a local OpenAI- and Anthropic-compatible API on top. On RTX 50-series cards it can also run models with a second engine, [Basalt](LLM-Suite-Basalt). It is modelled on LM Studio's feature set and open source under the MIT License.

| Dark (default) | Light |
| --- | --- |
| ![Chat in the dark theme](https://raw.githubusercontent.com/speedyrulz/RulZ-AI-Tools-Suite/main/apps/rulz-llm-suite/docs/screenshots/chat-dark.png) | ![Chat in the light theme](https://raw.githubusercontent.com/speedyrulz/RulZ-AI-Tools-Suite/main/apps/rulz-llm-suite/docs/screenshots/chat-light.png) |

<sub>Screenshots use demo content: made-up chats and header-only model files.</sub>

## What you can do

- **Manage models** — point the app at a folder; it finds every `.gguf`, reads its metadata, and pairs vision projectors and draft heads with the right model. You can give models labels and filter by column, and benchmark load settings to find the fastest for your hardware. → [Model Library](LLM-Suite-Model-Library)
- **Load models your way** — context length, GPU offload and split, flash attention, KV-cache quantization, speculative decoding, LoRA adapters and more, with a memory estimate before you load. → [Loading Models](LLM-Suite-Loading-Models)
- **Run models on Basalt** — a second engine for RTX 50-series cards, with its own model files; the app installs it and finds the models. → [Basalt](LLM-Suite-Basalt)
- **Chat** — streaming replies, reasoning blocks, Markdown and code, image and file attachments, editing and branching, presets, and a context meter. → [Chat](LLM-Suite-Chat)
- **Pick long chats up quickly** — with Fast resume, long chats are saved to disk when a model is unloaded and continue after the next load without being processed again. → [Loading Models](LLM-Suite-Loading-Models#fast-resume-0680)
- **Hand off long chats** — when a chat nears the context limit, the model writes a summary and a new chat carries on from it. → [Chat](LLM-Suite-Chat#handoff-to-a-new-chat)
- **Chat with your documents** — each message gets the most related parts of the folders of notes, PDFs or code you tick. → [Chat](LLM-Suite-Chat#document-folders-0800)
- **Talk and listen** — dictate with the microphone and have replies read aloud, on your PC. → [Chat](LLM-Suite-Chat#voice-0810)
- **Make training data** — a dataset generator writes, and you keep, reject or edit, outputs from your local models. → [Datasets](LLM-Suite-Datasets)
- **Use tools through MCP** — connect MCP servers, approve each call, and let the model load only the tools it needs from large servers. → [MCP Tools](LLM-Suite-MCP-Tools)
- **Write a novel** — an outline of chapters and scenes, a story bible pulled in by keyword, and a scene editor where the model drafts, continues and rewrites as changes you accept or reject. → [Writing Mode](LLM-Suite-Writing-Mode)
- **Play an adventure** — choose-your-own-adventure stories the model writes as you go: pick a choice or type what you do, go back and take other paths, with inventory and stats kept per passage. → [Adventure Mode](LLM-Suite-Adventure-Mode)
- **Reverse engineer programs** — a local model takes a program apart with the REA tools, and each session can be recorded and graded to build fine-tuning data. → [Reverse Engineering](LLM-Suite-Reverse-Engineering)
- **Serve a local API** — OpenAI- and Anthropic-compatible endpoints that load models on request and unload them when idle. → [Local API Server](LLM-Suite-Local-API-Server)
- **Run bigger models on a rented GPU** — rent a vast.ai instance, set a model up on it and use it like a local one, with auto-stop so it does not keep billing. → [vast.ai](LLM-Suite-vast-ai)
- **Use OpenRouter models** — chat, write and practise with models at OpenRouter, with a daily spending limit. → [OpenRouter](LLM-Suite-OpenRouter)

## Start here

1. [Getting Started](LLM-Suite-Getting-Started) — install the app and load your first model.
2. [Building the Engine](LLM-Suite-Building-the-Engine) — get a `llama-server.exe` build for your GPU.
3. [Troubleshooting](LLM-Suite-Troubleshooting) — the problems people actually hit, and their fixes.

All pages are listed in the sidebar. [Keyboard Shortcuts](LLM-Suite-Keyboard-Shortcuts) and [Settings and Data](LLM-Suite-Settings-and-Data) are reference pages; [Development](LLM-Suite-Development) is for people building from source.

## What's new

| Version | Highlights |
| --- | --- |
| **0.115.0** | **Fixes from an audit** (2027-01-02) in [rentals](LLM-Suite-vast-ai#auto-stop), [saving chats](LLM-Suite-Chat#chats), [memory estimates](LLM-Suite-Loading-Models#memory-estimate), [function triage](LLM-Suite-Reverse-Engineering#function-triage), long lists, start-up and the [API server](LLM-Suite-Local-API-Server#access-and-security). The list below the table says what changed. |
| **0.114.1** | A test now checks that the [decensor](LLM-Suite-Loading-Models#on-a-basalt-model-01140)'s control vector is passed for **every** model Basalt applies one to (Qwen4, Muse Glimmer 1.5, Mistral 5 Nano and DeepSeek 4.1) and not only for the first of them. The app itself is unchanged. |
| **0.114.0** | **Decensor for [Basalt](LLM-Suite-Basalt) models.** A refusal map is a control vector, and Basalt removes one's direction from the residual stream, so a map made earlier by llama.cpp for the same model now works on Qwen4, Muse Glimmer 1.5, Mistral 5 Nano and DeepSeek 4.1 packs. Basalt works no map out itself, so the **Use a map file** choice is the one it takes, and **Strength** is passed on as the control vector's scale. The API server accepts `decensor` and `decensorStrength` for those models too. |
| **0.113.0** | **Function triage** reads long string lists: with REA 7.2, the address lookup of 0.112.0 found nothing in programs with more than about 300 strings. It now reads the list page by page, and reads lists it saved empty again. In a trial, a licence check in a program with the C runtime linked in moved from 198th to 1st. |
| **0.112.0** | **Function triage** finds more: strings that Ghidra shows only as an address are looked up in REA's string list, Ghidra's own library matches, import stubs and `__` runtime names rank last, comments are no longer read as calls, and "read" in a goal no longer turns on the files rules. It now asks REA which program is open in a way that works with Ghidra, and says when REA is too old (6.8.0 or newer is needed). |
| **0.111.0** | **Function triage** in [Reverse Engineering](LLM-Suite-Reverse-Engineering#function-triage) sessions: the model can rank the program's functions for its goal before reading them. REA decompiles every function once; rules for licence checks, crypto constants, network, config and other topics, plus an optional embedding model, put the likely ones first and library code last. Batch runs have a switch to compare runs with and without it. |
| **0.110.0** | **Faster repeated text** for [Basalt](LLM-Suite-Basalt) models. Basalt already copied repeated passages from the chat by itself; the load settings now show the switch and can turn it off, the load-settings benchmark can compare it on and off, and the API server's `ngramSuffix` setting works for Basalt models too. |

<details>
<summary>Version 0.115.0 in full</summary>

- **[Rentals](LLM-Suite-vast-ai#auto-stop)**
  - The hard cap also stops a rental that is stuck in starting.
  - The app says when vast.ai ignored a stop, and when its list of rentals or the saved key cannot be read.
- **[Chats](LLM-Suite-Chat#chats)**
  - A reply is saved about every 2 seconds while it is written, so a crash no longer loses all of it.
  - Closing the app saves chats and the reply being written, and asks first when something could not be saved.
  - A reply written without your [document folders](LLM-Suite-Chat#document-folders-0800) says why they were not searched.
- **[Memory estimates](LLM-Suite-Loading-Models#memory-estimate)** count one window per parallel request for sliding-window models (such as Gemma 3). A projector or draft model set to the CPU counts as RAM.
- **[Function triage](LLM-Suite-Reverse-Engineering#function-triage)** keeps what is done when a call fails part way, and the next call goes on from there. Programs not ranked for 30 days are removed.
- **Speed**: the chat list, [My Models](LLM-Suite-Model-Library) and the sessions on the Reverse Engineering page build their rows as you scroll. The window opens a little sooner from the second start on.
- **[API server](LLM-Suite-Local-API-Server#access-and-security)**
  - Without an API key, other computers can no longer change the practice kit folder, practice tasks or reverse-engineering sessions.
  - A web page or another computer cannot make it open an address on your PC or local network.

</details>

<details>
<summary>Versions 0.104.0 to 0.109.4</summary>

| Version | Highlights |
| --- | --- |
| **0.109.4** | The memory meters in the top bar are easier to read: the text is larger and the unit is written once (*8.8 / 16 GB*). Headings and labels are in normal letters instead of capitals. |
| **0.109.3** | In a small window the model box in the top bar no longer slides under the vast.ai cost and OpenRouter labels, and **Eject** can be reached again in most cases. Long model names are cut short there; point at one to see the whole name. At the smallest width with OpenRouter connected, **Eject** still needs a sideways scroll. |
| **0.109.2** | Fixes from a second audit of the screens. A second turn in **Compare** no longer crashes the page. Editing an adventure passage asks before your changes are thrown away, and forgetting a saved key asks first. In a small window the rent offers, My Models and the vast.ai machine lists no longer squeeze columns or buttons out of sight. The keyboard focus stays put after the model picker, label editing and the Settings section buttons. Green words, small table text and coloured messages are easier to read, and screen readers hear names for the benchmark settings, sort buttons and grades. |
| **0.109.1** | **Stop using it** on your own vast.ai instance switches auto-stop off on that instance first, and tells you if it could not. |
| **0.109.0** | **[Basalt](LLM-Suite-Basalt)**, a second engine for models on RTX 50-series cards. Install it in **Settings → Basalt**, download its `.basalt` models in **Discover**, and use them in chats, Writing, the API server and benchmarks like any other model. llama.cpp models work as before. |
| **0.108.3** | Speed fixes from an audit, for [Writer for Android](Writer-Android-App) 0.24.3. After each save a phone gets only the new word counts: 0.3 KB instead of 61 KB in a story of 120 scenes and 100 story bible entries (measured on a Linux server). The phone's copies of scenes that did not change are not sent again. Finding which story bible entries a scene names is faster in a big story. Fixed: a change in a watched [document folder](LLM-Suite-Chat#document-folders-0800) could be missed when Windows held the index file for a moment. |
| **0.108.2** | Speed fixes from an audit. A dataset run with thousands of outputs and the Reverse Engineering page with hundreds of sessions open at once: their rows are drawn as you scroll to them. Opening a chat with hundreds of messages takes about a fifth less work, and with many saved chats the app is ready a moment sooner. |
| **0.108.1** | Speed fixes from an audit. The app opens without waiting for `nvidia-smi`. The [Python tool](LLM-Suite-MCP-Tools#python-0780) answers short code in under half a second from the second call on, instead of 3.6 to 5 s. A long adventure opens without freezing the window. The Developer page, quantizing and llama.cpp updates stay smooth when many lines arrive. Writing on the phone needs far less data while text streams in: 19 KB instead of 958 KB for a scene of 12,000 characters. A big [document folder](LLM-Suite-Chat#document-folders-0800) is written to disk less often. The log of a rented machine stays where you scrolled to. (Times measured on a Linux server's processor.) |
| **0.108.0** | **[DFlash2 draft heads](LLM-Suite-Loading-Models#speculative-decoding)** are recognised, and the draft length is automatic: 7 tokens for a DFlash head, 2 for the others. The [load-settings benchmark](LLM-Suite-Model-Library#benchmarking-load-settings) can vary the minimum draft confidence and time copied text. |
| **0.107.5** | Fixes from an audit of the screens. The tool approval question no longer has **Allow once** pre-selected, so a stray Enter or Space cannot allow a call. Chats in the list and files on a Discover page can be opened with the keyboard. Deleting a preset, a saved prompt or recorded reverse engineering data asks first, and recorded data goes to the Recycle Bin. Unsaved text in `mcp.json` and in the prompt library is no longer lost when you change pages or pick another prompt. |
| **0.107.3** | Fix: models load again with **Memory-map the model file** off or **Keep model in RAM** on when the llama.cpp build is a recent one. |
| **0.107.2** | Fixes from an audit: **Read aloud** can be heard again, long cloud replies in Russian, Greek or Arabic arrive whole, a half-written message stays when you change pages, and prices no longer turn into maths. |
| **0.107.1** | **[Reverse Engineering](LLM-Suite-Reverse-Engineering#recording-and-exporting-training-data)**: exports say which program each practice sample is from. |
| **0.107.0** | **[Reverse Engineering](LLM-Suite-Reverse-Engineering#what-counts-as-a-right-answer)**: practice answers in bold or quotes count, and the calculator can do more. |
| **0.106.0** | **[Page previews](LLM-Suite-Chat#page-previews)**: open HTML and SVG code blocks in a shut-in window. |
| **0.105.0** | **[Diagrams](LLM-Suite-Chat#diagrams)**: draw Mermaid code blocks in the chat. |
| **0.104.0** | **[Project folders](LLM-Suite-Chat#project-folders)**: a chat folder with its own instructions, preset, documents and model. |

</details>

<details>
<summary>Versions 0.90 to 0.109 in full</summary>

- **0.109.0** — **[Basalt](LLM-Suite-Basalt), a second engine.** Basalt is an open source engine by another developer that runs a
  fixed list of models from its own `.basalt` files on RTX 50-series cards.
  - **Settings → Basalt** installs it (about 0.6 GB), checks for updates and removes it. A build of your own can be used instead.
  - **Discover** has a switch between **GGUF** and **Basalt**. `.basalt` files in the models folder are listed in **My Models**.
  - Basalt models have their own load settings, and a memory estimate that comes from Basalt itself.
  - Chats, Writing, Reverse Engineering, judges and the [API server](LLM-Suite-Local-API-Server#models-that-run-on-basalt) work with both
    engines. Requests written for llama.cpp are translated, and the request log says what was left out.
  - The [load-settings benchmark](LLM-Suite-Model-Library#benchmarking-load-settings) can vary the KV format, the draft window and the
    context of a Basalt model, also in one queue with llama.cpp models.
  - Not available for Basalt models: embeddings, quantizing, refusal maps, Fast resume and rentals.
- **0.108.0** — **DFlash2 draft heads, and more to benchmark.**
  - Draft files with `DFlash2` in the name are recognised and run as DFlash. Before, such a file could be taken for a model,
    or be run as an MTP head. A file whose GGUF architecture is a draft head's own counts as one whatever its name.
  - **[Draft tokens per step](LLM-Suite-Loading-Models#draft-head-settings)** has an **Auto** setting, the new default: 7 for a
    DFlash head, 2 for the others. The 7 is how these heads are commonly run; it has not been measured with this app. Models
    and default load settings you saved before keep the number they were saved with until you press **Auto**.
  - The [load-settings benchmark](LLM-Suite-Model-Library#benchmarking-load-settings) can vary **Minimum draft confidence**, and has
    a fourth kind of text, **Copying**: the notes in the prompt again, word for word.
- **0.107.3** — **[Memory options and recent llama.cpp builds](LLM-Suite-Loading-Models).** llama.cpp b10876 dropped the two
  options behind **Memory-map the model file** and **Keep model in RAM**, so a model with either one changed did not load.
  The app now asks the build which form it takes, and older builds keep working. Rentals follow their llama.cpp release.
- **0.107.2** — **Fixes from an audit.** Chat: the installed app is allowed to play **Read aloud**, and says so when it
  can't. A half-written message and its files stay in the box when you change pages. Two prices or `$VARIABLES` in a
  paragraph are no longer drawn as maths.

  Long tables, and replies that loop on dots, no longer freeze the window. A message that waits more than 5 minutes for
  a busy model no longer fails. Cloud models: long replies in Russian, Greek, Arabic and similar are no longer cut off
  while still within the limit.

  Files: more Word files and older text files can be read, also in document folders, and the AI can read and extend
  Windows files such as `.reg`. Local server: web pages built with the official OpenAI or Anthropic package can use it.
  Writing: Chinese, Japanese and Korean names are found in the story bible, and **Stop** works while the model still
  loads. Tables you import keep every column. The phone gets big stories about 4 times smaller.
- **0.107.1** — **Practice exports name the program.** Training data from [Reverse Engineering](LLM-Suite-Reverse-Engineering#recording-and-exporting-training-data) has each practice task's set and fingerprint, so the training kit keeps sessions of the same program together.
  - The message about a missing practice program gives the kit's `--rebuild` command, which [builds it again](LLM-Suite-Troubleshooting#practice-task--cannot-start-the-kits-copy-of-its-binary-is-missing) from the set's own sources.
- **0.107.0** — **Fairer grading in [Reverse Engineering](LLM-Suite-Reverse-Engineering#what-counts-as-a-right-answer).** Right practice answers written in bold, or with quotes or backticks around each part, no longer fail. Tasks can also list other names for an algorithm.
  - The [calculator](LLM-Suite-MCP-Tools#calculator) has new functions: `sorted`, `pow`, `any`, `all` and sums over a generator.
  - Fixed: some calculations, such as `x **= 30000000`, could hang the calculator, and results wider than 64 bits showed only their last 16 hex digits.
- **0.106.0** — **Page previews in [Chat](LLM-Suite-Chat#page-previews).** An HTML or SVG code block has an **Open preview** button that opens the page in a window of its own.
  - The page runs in a separate process that can't reach the internet, your network, your files or the app.
- **0.105.0** — **Diagrams in [Chat](LLM-Suite-Chat#diagrams).** A finished Mermaid code block has a **Draw** button that shows the diagram in the chat, without internet.
- **0.104.0** — **Project folders in [Chat](LLM-Suite-Chat#project-folders).** A chat folder can have instructions, a preset, document folders and a preferred model. The **+** on the folder starts a chat with them.
  - Folders can also be renamed.
- **0.103.0** — **[Notifications](LLM-Suite-Settings-and-Data#notifications-for-long-jobs) when a long job ends** while you are in another app. A click opens the job.
- **0.102.0** — **A judge for [Datasets](LLM-Suite-Datasets#suggestions-from-a-judge-model).** A model reads the undecided outputs and suggests Keep or Reject with a reason.
  - You accept the suggestions one by one or all at once, with Undo.
- **0.101.0** — **Benchmark several models at once.** Tick up to eight models on the [benchmark](LLM-Suite-Model-Library#benchmarking-load-settings) page, press Start once and compare their speed and memory in one table.
- **0.100.0** — **Model rules for the [API server](LLM-Suite-Local-API-Server#model-rules).** Send the model names other programs ask for, such as `claude-haiku*`, to a local model you choose.
- **0.99.0** — **Search inside chats.** The search box in [Chat](LLM-Suite-Chat#search) also finds text in messages, thinking, tool results and attached files, and opens the chat at the match.
  - **Ctrl+F** searches the open chat.
- **0.98.0** — **Versions of a reply in [Chat](LLM-Suite-Chat#versions-of-a-reply).** A regenerated reply shows "2 of 3" with arrows to read the earlier versions, and **Use this reply** brings one back.
- **0.97.0** — **Cleaner training data from [Datasets](LLM-Suite-Datasets).** Outputs that repeat another, open like a refusal or were cut off are flagged, and refusals can be rejected together.
  - The export no longer uses cut-off outputs as the bad side of a pair.
  - The same text for one input is written only once.
- **0.96.0** — **Word, Excel and PowerPoint files in chats and document folders.** [Attach](LLM-Suite-Chat#attachments) a `.docx`, `.xlsx` or `.pptx` and the model gets its text, as with a PDF.
  - [Document folders](LLM-Suite-Chat#document-folders-0800) index these files too, and sources name the slide.
  - Before, some Word files were attached as unreadable data.
- **0.95.11** — **Fixes from an audit.** The main ones:
  - **Rentals**: the rental list survives a locked file at the start, new time limits are sent again until they reach the instance, and an ignored stop stays visible ([vast.ai](LLM-Suite-vast-ai)).
  - **Python tool**: code in the sandbox could open network connections. It can't any more ([Python](LLM-Suite-MCP-Tools#python-0780)).
  - **Web pages** you visit can't change load settings, unload models or read reverse-engineering data through the [API server](LLM-Suite-Local-API-Server).
  - **No more freezes or crashes** from a reply that repeats `>` thousands of times, a badly made web page, a damaged GGUF file, or a runaway calculation.
  - **Nothing lost to a locked file**: unsaved scene edits, saved keys, OpenRouter models, document folders, prompts, datasets and the download queue are kept when antivirus or a backup holds their file for a moment.
  - **NInfer models** tell other programs their context size and count tokens for them.
  - Electron and other packages were updated for security.
- **0.95.10** — **Less memory for small embedding models.** The server for [document folders](LLM-Suite-Chat) is sized for the chosen embedding model's own context instead of always for 8192 tokens, so a small model with GPU layers set reserves less VRAM. The search results stay the same, and folders are not indexed again.
- **0.95.9** — **Less memory in several places.** An export of recorded [reverse-engineering](LLM-Suite-Reverse-Engineering) sessions sorts them through a temporary file in the export folder instead of in memory (the folder needs room for it meanwhile).
  - Dictation takes less than half the memory when you press Stop.
  - Indexing large PDFs and saving the progress of a long [document folder](LLM-Suite-Chat) update no longer make an extra copy.
  - The [API server](LLM-Suite-Local-API-Server) frees a request's raw data while the model answers, and its parsed documents when it is stopped.
  - Changing the embedding model or the dictation settings while their server is just starting no longer leaves a second server running until the app closes.
  - Answers, exports and recordings stay the same.
- **0.95.8** — **Training exports no longer hang on long text without a break**, such as an image stored as text in a tool result. Removing the email addresses took minutes there and now takes a moment. The exported files stay the same.
- **0.95.7** — The setup no longer crashes now and then right after its start, before it installed anything. The app itself works as before.
- **0.95.6** — **Less memory for exports and long lists.**
  - An export of [chats](LLM-Suite-Chat) no longer keeps their photos in memory, and training exports from guided writing and from recorded [reverse-engineering](LLM-Suite-Reverse-Engineering) sessions need less memory, as do the lists of recorded sessions, comparisons and writing bench runs.
  - The token count of a chat with photos no longer copies the photos.
  - The exported files stay the same.
  - A damaged recording with a `null` line is listed and exported without that line, instead of missing from the list or stopping the export.
- **0.95.5** — **Quicker to start and to open.**
  - The app shows its window contents sooner after a start.
  - A long chat opens at once with its newest messages while the older ones follow, long code blocks no longer slow a reply down while it is written, and long lists of chats, dataset outputs, batch results and recorded sessions react faster.
  - [Document folders](LLM-Suite-Chat) that did not change are recognised at the start without reading their whole index, and indexing that is cut off (the app was closed, or the embedding server stopped) goes on from where it was, give or take two minutes.
  - Adventure stories that outgrow the context start their next passage sooner, a small model that has loaded is noticed sooner, and model update checks ask Hugging Face about several repositories at a time.
- **0.95.4** — **Faster with long lists and big projects.**
  - Guided writing opens scenes, the scene list and the book preview without reading every scene's whole history again.
  - Large [dataset](LLM-Suite-Datasets) runs no longer send and save the whole run for every item: finished items are saved together, at the latest after 30 seconds, and when the app closes.
  - Document folders that are not in use give their memory back, and searching right after an update is quicker.
  - Long chat and scene lists redraw only the rows that changed, the Writing editor loads at its first visit, and Discover and [vast.ai](LLM-Suite-vast-ai) set-ups ask Hugging Face for less.
- **0.95.3** — **Two small fixes.** [Document folders](LLM-Suite-Chat) notice a subfolder with a dot in its name (such as `v1.2`) being moved, renamed or deleted right away, and a judge that answers in a plain sentence such as "the winner is a because…" is understood.
- **0.95.2** — **Fixes from an audit.** Over 100 bugs fixed across the app, among them:
  - Document folders with a part the embedding model refuses are indexed anyway, and folders catch up with changes when the app starts.
  - A failed setup on a rental keeps its reason on the card, uploads survive longer connection drops, and a changed host key can be [forgotten from the card](LLM-Suite-vast-ai#if-something-goes-wrong).
  - A load waits until the model being ejected has freed its memory.
  - The [fit verdict](LLM-Suite-Loading-Models#memory-estimate) counts the RAM needed by layers left on the CPU.
  - The benchmark works with several parallel requests.
  - Free OpenRouter models work after the daily limit is reached.
  - Text typed in Guided writing, Adventure or a queued chat note is no longer lost when it is refused.
- **0.95.1** — **Qwen4's embedding table is counted in RAM without a rule.** llama.cpp keeps the large per-layer embedding table of Qwen4 and Gemma 3n/4 models in system RAM by itself.
  - The app counted it as GPU memory unless a `per_layer_token_embd=CPU` rule was set, so the fit message was wrong and **Fill GPU first** could leave the GPUs empty ([details](LLM-Suite-Loading-Models#tensor-overrides-in-the-estimate-0470)).
- **0.95.0** — **NInfer: load progress, room for context and a quality check.**
  - A NInfer model's load shows its real stages (weights, GPU setup, runtime, draft calibration) instead of a bar that stood still.
  - After a load the rental card says how much context NInfer has room for, and the load settings warn when the chosen context and parallel requests need more than the last load with those settings had.
  - **Check quality** on the rental card runs NInfer's perplexity test (about a minute) and compares the score with what was measured for the file ([NInfer models](LLM-Suite-vast-ai#ninfer-models-0910)).
- **0.94.0** — **Decensor.** A new load setting takes the model's refusals out while it runs, with a map worked out on the first load or a map file, and a strength ([Decensor](LLM-Suite-Loading-Models#decensor-0940)). Needs a llama.cpp build of the fork with `--decensor`.
- **0.93.0** — **NInfer and draft counters.** A loaded NInfer model's row on the rental card shows how many drafted tokens it accepts and how much of the prompt it reuses from its cache ([NInfer models](LLM-Suite-vast-ai#ninfer-models-0910)).
  - The API server's [request log](LLM-Suite-Local-API-Server#request-log) shows cached prompt tokens and drafted tokens accepted for every model that reports them, and NInfer's own request id.
- **0.92.0** — **NInfer models: context, vision and token counts.**
  - After a load the app reads the context size and vision from NInfer, Chat counts tokens with NInfer's own counter, and the local API answers `/props` and `/tokenize` for NInfer models too.
  - Room for the answer follows NInfer's rules, and a load checks the GPU has room for the weights first ([NInfer models](LLM-Suite-vast-ai#ninfer-models-0910)).
- **0.91.0** — **NInfer models on vast.ai rentals.** Qwen4-35B-A3B in NInfer's format runs on a rented RTX 5090 with NInfer instead of llama.cpp: prompts are read 5 to 14 times faster and answers written about twice as fast, at slightly lower exactness.
  - Add it under **Remote models** as **A NInfer model**; the rent search, **Set up** and loading handle the rest ([NInfer models](LLM-Suite-vast-ai#ninfer-models-0910)).
- **0.90.1** — **Practice tasks whose program is missing no longer count as failures.**
  - When the RE training kit has lost a task's program (a kit folder moved without its `.exe` files, say), the app used to start the session anyway, so the model searched an empty folder and was graded **Failed**.
  - Now the task is refused with a message naming the missing file, and a session whose program is gone is left ungraded ([Practice tasks](LLM-Suite-Reverse-Engineering#practice-tasks), [getting the programs back](LLM-Suite-Troubleshooting#practice-task--cannot-start-the-kits-copy-of-its-binary-is-missing)).
- **0.90.0** — **Models with a separate PLE file load.**
  - Some Qwen4 GGUFs keep their per-layer embedding table in a file of its own (for example `…-PLE-Q8_0.gguf`), and loading them failed with `tensor 'per_layer_token_embd.weight' not found`.
  - The library now recognises that file, no longer lists it as a model, pairs it with the model beside it and passes it to the engine.
  - The memory estimate counts it in system RAM, and vast.ai rentals upload it with the model ([Sidecar files](LLM-Suite-Model-Library#sidecar-files)).

</details>

<details>
<summary>Versions 0.80 to 0.89</summary>

- **0.89.0** — Testing without interrupting you: when a coding agent such as Claude starts the app to test it, it sets `RULZ_BACKGROUND=1`, and the window then opens minimized on the taskbar without taking the keyboard focus. Started the usual way, nothing changes.
- **0.88.3** — **Better memory estimates for Qwen4, Qwen3.5 and other hybrid models.** The app counted context memory for every layer, while only some layers use it, so **Fill GPU first** stopped too early and the fit message was too pessimistic. Tensors you keep in system RAM no longer add to the GPU estimate either ([details](LLM-Suite-Loading-Models#memory-estimate)).
- **0.88.2** — **Every draft file is in the Draft model list.** A draft file in a folder of its own, or next to another draft that fits the model better, was missing from the list. Now every draft file in your models folder can be picked ([Choosing the draft model](LLM-Suite-Loading-Models#choosing-the-draft-model)).
- **0.88.0** — **The GPU cache remembers its experts.**
  - A mixture-of-experts model with the automatic GPU cache used to start every load with an empty cache, so the first replies were slower while it filled. Now the cache starts with the experts it held when the model was last unloaded (**Remember the cached experts**, on by default).
  - It needs a build of the llama.cpp fork that has `--moe-cache-file`; with an older build nothing changes ([Automatic GPU cache](LLM-Suite-Loading-Models#automatic-gpu-cache-0690)).
- **0.87.0** — **A benchmark you can trust, and a number for what a smaller file loses.**
  - The load-settings benchmark now times each combination on three kinds of text (a chat answer, JSON records and a story) made of notes in which nothing repeats, and marks rows that are too close to tell apart or too noisy; the old prompt, one sentence repeated, made draft tokens and faster repeated text look better than they are ([Benchmarking load settings](LLM-Suite-Model-Library#benchmarking-load-settings)).
  - **Quantize** can measure each new file against its source afterwards: KL divergence, how often it picks the same next token, and the perplexity ratio ([Measure quality](LLM-Suite-Model-Library#measure-quality)).
- **0.86.0** — **Claude Code and other programs work better with local models.**
  - Claude Code no longer makes the model read its whole system prompt again for every new conversation, a reply keeps room for the answer after thinking (**Leave room for the answer** on the Developer page), and an effort level the model does not have is sent as the nearest one instead of failing ([Fixes to requests](LLM-Suite-Local-API-Server#fixes-to-requests-0860)).
- **0.85.0** — **Other programs can send files.** A PDF, Word, PowerPoint, Excel or text file sent to the API server along with a question is now read for the model: its text page by page, and a scanned page as a picture for a model that reads images.
  - Before, the file was left out without a word or the request was refused ([Documents in requests](LLM-Suite-Local-API-Server#documents-in-requests-0850)).
- **0.84.1** — **GPU numbers stay with the card.** Windows can list the same cards in another order after a restart, and saved GPU choices then pointed at the wrong card. The app now remembers your cards, so GPU0 stays the same card ([GPU numbering](LLM-Suite-Building-the-Engine#gpu-numbering)).
- **0.84.0** — **No more re-reading when the model loads a tool.**
  - With on-demand tools, a loaded tool's description now comes back in the result of the load instead of being added to the list at the very start of the chat.
  - The start no longer changes, so llama-server keeps what it has already read and the next reply comes much sooner (10 to 30 seconds saved per load on long Qwen4 chats).
  - The tool budget now counts only the tools listed at the start, and loading a tool never unloads another one.
  - Models at OpenRouter work as before ([MCP Tools](LLM-Suite-MCP-Tools#tool-loading-modes)).
- **0.83.0** — **Fill one GPU first.** A new choice under **GPUs** puts as many layers as fit on the card you pick (up to a limit in GB if you set one), the rest on the other GPUs, and what is still left in system RAM ([Loading Models](LLM-Suite-Loading-Models#fill-one-gpu-first-0830)).
  - The model filters now stay set until you change them, also after a restart, and the load window opens on the last model you used.
  - The [load-settings benchmark](LLM-Suite-Model-Library#benchmarking-load-settings) can also compare GPU choices, the automatic GPU cache, faster repeated text and llama.cpp builds.
- **0.82.0** — **Shorter waits in long tool chats.** Old tool results are now shortened many at once instead of one more at every step, so the model no longer has to read most of the chat again before nearly every reply. It helps most with models such as Qwen4 ([MCP Tools](LLM-Suite-MCP-Tools#shortening-old-tool-results)).
- **0.81.0** — **Voice.** Dictate with the microphone button (or **Ctrl+Shift+Space**) in the chat box, the scene editor, Adventure and the character interview, transcribed on your PC by whisper.cpp. The speaker button under a reply reads it aloud with llama.cpp's `llama-tts` and OuteTTS. **Settings ▸ Voice** downloads what is needed ([Chat](LLM-Suite-Chat#voice-0810)).
- **0.80.0** — **Document folders.** Add folders of notes, PDFs or code in **Settings ▸ Document folders** and tick them in a chat: each message gets the most related parts of those files, and the reply lists where they came from. Indexed with a small embedding model on the CPU; your files are only read ([Chat](LLM-Suite-Chat#document-folders-0800)).

</details>

<details>
<summary>Versions 0.70 to 0.79</summary>

- **0.79.0** — **Quantize your own models.** **Quantize** on My Models makes smaller GGUF files (Q8_0 down to IQ1_M) from a full-precision model or a Hugging Face folder with llama.cpp's `llama-quantize`, optionally with an importance matrix ([Model Library](LLM-Suite-Model-Library#quantize-0790)).
- **0.78.0** — **Python tool.** A built-in `run_python` tool runs the model's Python in a sandbox (Pyodide, standard library only): no files of your PC, no programs, no network, and a time limit. Off until you switch it on in **Settings ▸ Python tool** ([MCP Tools](LLM-Suite-MCP-Tools#python-0780)).
- **0.77.0** — **Web search and fetch tools.** Two built-in tools, `web_search` (DuckDuckGo, Brave Search with your key, or your own SearXNG) and `fetch_url` (a page as text), off until you switch them on in **Settings ▸ Web tools**. They refuse addresses on your PC or network unless you allow them ([MCP Tools](LLM-Suite-MCP-Tools#web-search-and-fetch-0770)).
- **0.76.0** — **Judge model.** **Judge…** in a compare or a writing benchmark run lets a model you choose say which of two answers is better, with a reason, asking in both orders. Its verdicts sit beside your votes, and the scoreboards switch between **Your votes** and **Judge's verdicts** ([Chat](LLM-Suite-Chat#judge-model-0760)).
- **0.75.0** — **Token probabilities.** Switch on **Token probabilities** in a chat's settings and each reply keeps how sure the model was of every token and its five likeliest other picks. The **%** button under a reply shows it; pick another token to branch the chat from there ([Chat](LLM-Suite-Chat#token-probabilities-0750)).
- **0.74.0** — **Dataset generator.** A **Datasets** page writes training data with your local models: inputs (typed, or a `.jsonl`, `.csv` or `.txt` file), a prompt with `{{fields}}`, one to four models and outputs. Keep, reject or edit each output, then **Export training data…** writes `train.jsonl` and `pairs.jsonl` for RulZ LLM Trainer ([Datasets](LLM-Suite-Datasets)).
- **0.73.0** — **A llama.cpp build per model.** **llama.cpp build** in a model's advanced load settings pins it to one build (the app's engine, an updater build, the previous one or any folder), so updating the engine does not change how that model runs ([Loading Models](LLM-Suite-Loading-Models#a-llamacpp-build-per-model-0730)).
- **0.72.0** — **Prompt library.** Type `/` in the chat box to use a saved prompt; fields like `{{audience}}` ask for a value, and `{{date}}`, `{{time}}` and `{{clipboard}}` fill themselves. The book button by the chat box (or **Save as prompt** on your own message) manages, imports and exports them ([Chat](LLM-Suite-Chat#prompt-library-0720)).
- **0.71.0** — **Model update notices.** **Check for updates** on My Models compares your models with the Hugging Face repositories they came from and marks an **Update** (a re-uploaded quant, a fixed chat template) or **Removed upstream**. **Download update** replaces the old files only after the new ones pass the checksum ([Model Library](LLM-Suite-Model-Library#update-notices-0710)).
- **0.70.1** — **Take VRAM back: clearer message.** It now says when replies can stay slow for a while: only with a llama.cpp fork build older than b13413. From b13413 on, the [GPU cache](LLM-Suite-Loading-Models#automatic-gpu-cache-0690) gets its experts back at once.
- **0.70.0** — **Easier screens.** The load panel's **Load for** is now **Settings for**, its switch reads **Save as this model's default settings**, and the fit verdict (**Fits in VRAM** and the others) sits next to **Load model** ([Loading Models](LLM-Suite-Loading-Models#remember-settings)).
  - **Settings** has **On this page** links, and the default load settings sit under **Models** and save as you change them ([Settings and Data](LLM-Suite-Settings-and-Data)).
  - Writing's scene toolbar is grouped as Write, Change the selected text and Review, and its status bar reads in words.
  - **Esc** also stops a Writing action or an adventure passage, tabs and option rows move with the arrow keys, and the page buttons show their Ctrl+number ([Keyboard Shortcuts](LLM-Suite-Keyboard-Shortcuts)).

</details>

<details>
<summary>Versions 0.60 to 0.69</summary>

- **0.69.0** — **Automatic GPU cache, Free VRAM and faster repeated text.**
  - Mixture-of-experts models that are too big for the card can fill the free VRAM with their most used experts: choose **Automatic GPU cache** under **MoE expert offload**.
  - A **Free VRAM** button in the top bar (and an [API address](LLM-Suite-Local-API-Server#free-vram-0690)) gives that memory to another program while the model stays loaded, and takes it back later.
  - **Faster repeated text** copies passages that already appeared in the chat.
  - These need a llama.cpp build that has the options, such as the speedyrulz/llama.cpp fork at b13411 or newer ([Loading Models](LLM-Suite-Loading-Models#automatic-gpu-cache-0690)).
- **0.68.1** — **Restarted rentals keep running.** A [vast.ai rental](LLM-Suite-vast-ai#auto-stop) that you start again on the website, while the app is closed or within ten minutes of its stop, gets a fresh time limit in the app too. Before, the app could stop it again on the old limit.
- **0.68.0** — **Fast resume.** When a model is unloaded or the app closes, long chats (8,000 tokens or more) are saved to disk.
  - After the next load with the same settings they continue without being processed again: in a test, the next reply in a 30,000-token chat started after 1.2 to 1.8 seconds instead of 9 to 17.
  - On by default, up to 50 GB, with **Clear saved chats** in **Settings → Fast resume**.
  - Needs llama.cpp b13375 or newer; with an older build models load as before ([Loading Models](LLM-Suite-Loading-Models#fast-resume-0680)).
- **0.67.4** — **Auto-stop after a restart.** A [vast.ai rental](LLM-Suite-vast-ai) that is stopped and started again always gets its watchdog, the small program that stops it at its limits while the app or the PC is off. Before, the watchdog could end right after such a restart, and the rental then had no automatic stop of its own.
- **0.67.3** — **Up-to-date word counts on the phone.** After you edit a scene or a Bible entry on the computer, the [phone app](Writer-Android-App) now shows the new word counts and entry names right away.
- **0.67.2** — **Saves and projects.** LLM Suite no longer says a save failed when the text was in fact saved. When the [phone app](Writer-Android-App) leaves a project that is still opening, the project is now closed on the computer too.
- **0.67.1** — **Safer saves from the phone.** When [RulZ Writer for Android](Writer-Android-App) reconnects, its earlier connection is dropped at once. Before, a save that arrived late over the old connection could replace newer text if you had undone back to an earlier version meanwhile.
- **0.67.0** — **Compare.** A **Compare** tab in Chat sends one prompt to two candidates (two models, or one model with different sampling, system prompt or LoRA strengths) and shows the replies side by side with tok/s. Optional blind voting, an Elo scoreboard, and **Continue with A/B** to carry on with the winner ([Chat](LLM-Suite-Chat#compare-two-models-side-by-side)).
- **0.66.1** — **Updater for Ninja builds.** The llama.cpp updater also works when your engine was built with Ninja (and ccache) in a folder outside the checkout: it finds the checkout from the build's own settings, builds next to the build in use with the same compiler, and shows the generator and new folder before it starts.
  - First real update done: build 12990 to 13264.
- **0.66.0** — **llama.cpp updater.** **Settings → Engine** updates your llama.cpp checkout to the newest build release, rebuilds `llama-server` into a new folder with the same options, tests it, and switches to it when you say so; **Switch back** is one click ([Building the Engine](LLM-Suite-Building-the-Engine#update-from-the-app-0660)).
- **0.65.0** — **Discover.** Search Hugging Face for GGUF models, see each quantization's size and whether it fits your GPUs before you download, and download into your models folder with pause, resume and a checksum check ([Model Library](LLM-Suite-Model-Library#discover-and-download)).
- **0.64.1** — **Maintenance.** No change to the app itself: a test that compared folder paths wrongly on GitHub's build machines is fixed, and the release is now only built when every test passes.
- **0.64.0** — **Make room by unloading idle models.**
  - With several models loaded, **Load** and **Reload** check whether the new model fits in GPU memory and, if unloading idle models would make room, ask "Unload X and Y to load Z?" ([Several models at once](LLM-Suite-Loading-Models#make-room-for-a-model)).
  - The API server answers 409 `model_wont_fit` in that case unless you let it unload idle models itself ([Local API Server](LLM-Suite-Local-API-Server#a-model-that-wont-fit)).
- **0.63.0** — **Chat export and training data.** Save chats as Markdown or JSON, rate replies with thumbs up or down, and export what you rated, regenerated or edited as training data for RulZ LLM Trainer ([Export and training data](LLM-Suite-Chat#export-and-training-data)).
- **0.62.0** — **Command-line tool `rulz-llm`.** List, load, unload and chat with your models from a terminal, a script or a scheduled task, through the app's API server ([Command-line tool](LLM-Suite-Local-API-Server#command-line-tool)). Needs Node.js 20 or newer.
- **0.61.1** — The shared vast.ai machine lists (favorite and ignored machines) are safer when several RulZ apps save at once: an app that finds an old, abandoned lock no longer removes a lock another app has just taken, so a starred or ignored machine is not lost.
- **0.61.0** — **Planning and Writing models in Guided mode.**
  - A guided story can use one model for planning and another for writing scenes; each job loads the model it needs by itself, both stay loaded when they fit in memory together ([Models](LLM-Suite-Writing-Mode#models)).
  - New stories start from the pair last used.
  - **Fix:** a guided scene draft no longer fails with "Could not count the request's tokens" (counting a large request gets more time, and falls back to counting the text).
  - Update the phone app to Writer 0.13.0 to see the Models section there.
- **0.60.0** — **Longer act outlines.** What happens in each act of a guided story's [act guide](LLM-Suite-Writing-Mode#act-guide-and-canon-rules) may now be up to 4,000 characters (was 2,000). Update the phone app to Writer 0.12.0 too: 0.11.0 shows no act guide once an act is longer than 2,000 characters.

</details>

<details>
<summary>Versions 0.50 to 0.59</summary>

- **0.59.0** — **Act guide and canon rules.** [Guided stories](LLM-Suite-Writing-Mode#act-guide-and-canon-rules) get two optional setup items.
  - **Canon rules** are rules the story must never break, sent with every planning and scene-writing request and checked by the Story check and the scene Check.
  - In the **Act guide** the model suggests the story's acts and you accept or edit them, choose whether the model or you split the chapters over the acts, and then plan chapters inside the acts.
  - The chapter guide groups chapters by act, and **Act…** moves a chapter to another act.
- **0.58.0** — **Scenes per chapter as a range.**
  - [Guided stories](LLM-Suite-Writing-Mode#chapter-guide) take a scene range (for example 3 to 6) in story size, and each chapter can have its own range from its menu in the chapter guide; the model picks a number of scenes within the chapter's range that suits it.
  - **Plan scenes** starts at the chapter's range, and **Try again** repeats it.
  - An out-of-range number in the Plan dialogs now says why and keeps the button off.
- **0.57.0** — **Thinking on the load screen, and a fix for thinking off.**
  - Load settings have a **Thinking** group (Thinking, **Reasoning effort**, **Thinking budget**), passed to `llama-server` as its own switches, locally and on rentals; see [Loading models](LLM-Suite-Loading-Models#thinking).
  - Writing and Adventure requests, which always run with thinking off, no longer fail with *Conflicting thinking settings* on a model loaded with `--reasoning-effort` (Qwen4, for example).
  - [Guided stories](LLM-Suite-Writing-Mode#guided-stories) take up to 100 chapters (was 40).
- **0.56.0** — **Guided stories are recorded for training data.**
  - With the project's **Recording** switch on (the default), guided drafts, **Write it again** and part changes are recorded like the Editor's AI actions; at **Approve** the approved text with your edits becomes the training text and the versions it replaced become preference pairs.
  - **Export training data…** gains **Pair versions written from the same plan, even with a different note**.
  - Phone-started requests are never recorded. Not yet tried with a real model.
  - See [Writing mode](LLM-Suite-Writing-Mode#recording-and-training-data).
- **0.55.0** — **Guided stories: reopen, check and finish the book.**
  - **Check** in Review lists up to 20 findings with **Open**, **Dismiss** and **Fix**.
  - An approved scene can be **Reopened**, and a scene edited in the Editor gets **Update continuity**; approving again reruns continuity, with **Undo (back to the earlier value)** for every replaced summary or fact.
  - Per-story **Writing settings**: skip questions, questions per round (1-8), start the next scene by itself, draft method.
  - When every scene is approved, **Export the book** as Markdown, Word, EPUB or plain text, with author and language; never overwrites a file.
  - Same in [Writer for Android](Writer-Android-App) 0.8.0.
  - Not yet tried with a real model.
  - See [Writing mode](LLM-Suite-Writing-Mode#reopening-checks-and-settings).
- **0.54.0** — **Guided stories: writing scene by scene.** Before each scene the model asks a few questions, proposes a scene plan, then writes the scene beat by beat while you watch; **Stop** keeps what was written.
  - Review it with **Approve**, **Edit the text**, **Ask for changes** (whole scene or a selected part, accepted change by change), **Write it again**, and **Versions** with **Compare**.
  - Approve writes the manuscript, then the scene summary, new characters, places and items, tracked facts and the chapter summary are saved automatically under **Saved for continuity**, each with **Undo** and **Edit**; nothing you changed since is overwritten. Then **Start the next scene**.
  - Same in [Writer for Android](Writer-Android-App) 0.7.0.
  - Not yet tried with a real model.
  - See [Writing mode](LLM-Suite-Writing-Mode#writing-scenes).
- **0.53.0** — **Guided stories: the chapter guide.** The model proposes the chapter list, then each chapter's scenes; you accept, edit or redo each one in turn, or let **Plan all remaining** plan the rest (it can be stopped and picks up where it left off).
  - The story's size (chapters, scenes per chapter, words per scene) follows its length and can be changed per story.
  - **Ready to write** lists what is still missing before **Start writing**, and **Story check** looks over the whole plan.
  - Accepting never overwrites outline edits made since the proposal, and a scene with words, an unsaved edit or later changes is never replaced.
  - Editor fields now keep your typed text when a save conflicts or fails.
  - Same in [Writer for Android](Writer-Android-App) 0.6.0.
  - Not yet tried with a real model.
  - See [Writing mode](LLM-Suite-Writing-Mode#chapter-guide).
- **0.52.0** — **Guided stories in Writing (first stage).**
  - A new project can be a **Guided story** (the recommended choice), and an existing one can be turned into one with **Make this a guided story**.
  - A **Guided / Editor** switch sits above the page.
  - Guided shows a checklist of the story bible to set up (overview, style, characters, places, groups, items, world rules, chapter guide), and each item opens a form that writes the same bible files the Editor uses.
  - **Suggest** asks the model to fill fields or propose entries, and **Use all** takes every suggestion.
  - Unsaved forms are kept while you move between them, and the app asks before you leave Guided or switch projects with unsaved changes.
  - Changes made at the same time on the phone or in the Editor are never overwritten: the save stops and offers **Load the new version** or **Keep my changes**.
  - The same screens are on the phone in [Writer for Android](Writer-Android-App) 0.5.0.
  - Scene-by-scene writing comes in later stages.
  - Not yet tried with a real model.
  - See [Writing Mode](LLM-Suite-Writing-Mode#guided-stories).
- **0.51.0** — **One job at a time on the model.**
  - Every job that uses a model on this computer or a rental now reserves the model for the whole job: a chat reply (with its tool rounds and approvals), a Writing action, the writing and hardware benchmarks, batch and practice runs, Adventure and phone Writing.
  - Another job can no longer slip a request in between, or load a different model under it.
  - A chat sent while another job runs is refused with a sentence naming that job (your message stays).
  - Unload and Eject are refused while a job runs, including your own chat reply.
  - A chat sent while a model loads from the picker waits for the load; Cancel loading and Eject still work during a load.
  - The local API server's requests to a loaded model are unaffected, but a load, reload or unload it asks for answers 503 while a job runs.
  - OpenRouter models are never held back.
  - Not yet tried with a real model.
- **0.50.1** — **Writing with thinking models.** Summarize scene and chapter, Plan chapters and scenes, Update state and Check now always run with thinking off.
  - Before, a thinking model could spend the whole reply reasoning and return nothing: in tests on two models, Plan chapters, Plan scenes, Summarize chapter and Update state came back empty or cut off with thinking on, and valid with it off (Update state on Qwen4: 0 of 10 with thinking, 10 of 10 without).
  - Applies on the desktop and to Writing requests from the phone.
- **0.50.0** — **grep for the model.** Models in Reverse Engineering sessions often tried to call `grep` and got "unknown tool".
  - The new built-in [`grep`](LLM-Suite-MCP-Tools#built-in-file-tools) searches the text inside files (an unpacked app's JavaScript, configs, extracted sources): plain text or a regular expression, with a file-name filter and context lines.
  - On minified one-line bundles it reports every match with its column.
  - In RE sessions with auto-approve on it runs without asking only inside the target's folder and a clone's output folder; anywhere else it asks, and a batch run refuses it.
  - Practice sessions don't get it. Tested with unit tests; not yet tried with a real model.

</details>

<details>
<summary>Versions 0.40 to 0.49</summary>

- **0.49.0** — **Task sets and batch runs over the API.**
  - Other apps on this PC, such as RulZ LLM Trainer's Task scores, can generate a practice task set and start a [batch run](LLM-Suite-Reverse-Engineering#batch-runs-from-other-apps-0490) of a model with or without LoRA adapters, then read both scores try by try.
  - The adapters are used for that run only and never saved in the model's settings.
  - New result **Cut off**: a reply that hit the token limit in the middle of a tool call now ends the task as a failed try that counts in the score, where it ended as an error before.
  - Tried in real runs on a side-by-side build; the Cut off result has not come up in a real run since the change.
- **0.48.0** — **Model labels and column filters.** Give a model a friendly name, tags and a colour in [My Models](LLM-Suite-Model-Library#labels-and-filters-0480); it shows in place of the file name there and in the model picker.
  - My Models has a filter per column (architecture, params, quant, context, size, source, tag, vision), and the model picker has the same filters behind its filter button.
  - Search finds labels and tags too.
  - Not yet seen in the running app.
- **0.47.0** — The [memory estimate](LLM-Suite-Loading-Models#tensor-overrides-in-the-estimate-0470) follows the **Tensor overrides**: tensors that the rules keep in a CPU buffer are taken off the GPU share and counted in RAM, so moving a model's per-layer token embedding table to the CPU no longer shows it as VRAM.
  - The Weights tile and the Tensor overrides hint show how much the rules keep in RAM.
  - Not yet seen in the running app.
- **0.46.0** — **Favorite and ignored vast.ai machines.** Star a machine to list it first, or ignore it to hide it from every later search. The lists are shared with the other RulZ apps that rent on vast.ai.
- **0.45.0** — The [memory estimate](LLM-Suite-Loading-Models#corrected-by-benchmarks-0450) learns from the [load-settings benchmark](LLM-Suite-Model-Library#benchmarking-load-settings): benchmarked settings show the measured VRAM, other settings of the model are corrected by what the benchmarks found, and the fits / likely out of memory verdict follows. A note says what the figure rests on. Not yet seen in the running app.
- **0.44.0** — RE tasks of **RulZ Coding Agent** 0.26.0 can use the same [skills](LLM-Suite-Reverse-Engineering#skills): the [API server](LLM-Suite-Local-API-Server) gives other apps the skill list with `GET /v1/re/skills` and one skill's text with `GET /v1/re/skills/{name}`. Both need the API key and are refused for web pages. Not yet tried with a real model.
- **0.43.0** — [Skills](LLM-Suite-Reverse-Engineering#skills) for Reverse Engineering sessions: the model sees a list of skills (22 from REAP, MIT, plus a folder of your own) and loads the one that fits with `rulz__load_skill`. On for new sessions; practice tasks and batch runs have their own switch, off by default. Not yet tried with a real model.
- **0.42.0** — [Reverse Engineering batch runs](LLM-Suite-Reverse-Engineering#several-models-at-once-0420) with several models on this PC at once, for example one per GPU: up to 4 models, with **Every model runs all tasks** (compare models on the same tasks) or **Share the tasks** (finish a list sooner).
  - Loading one model never unloads another of the run, and results count per model.
  - Not yet tried with real models on the GPUs.
- **0.41.0** — **Convert PEFT adapter** handles Inkling 2 adapters trained with Hugging Face Transformers: it fetches only the base model's `config.json` when no base folder is given and renames the adapter's attention weights to llama.cpp's names in a temporary copy, so they convert without extra steps.
  - See [Model Library](LLM-Suite-Model-Library#converting-a-peft-adapter). Tested by converting a real Inkling-2-Mini adapter; the result has not been loaded in llama-server yet.
- **0.40.0** — LoRA adapters for models on a [vast.ai](LLM-Suite-vast-ai#lora-adapters-on-a-rental) rental: a remote model's **Settings** now have the **Adapters** section.
  - The adapters are uploaded from this PC at **Set up** and loaded with the model there.
  - For a model from Hugging Face, the app reads only the start of the file to learn its architecture, so matching adapters can be offered.
  - Not yet tried with a real adapter on a real rental.

</details>

<details>
<summary>Versions 0.30 to 0.39</summary>

- **0.39.1** — Fix: a model file with broken or extreme Inkling loop values (for example a loop count in the billions) could freeze LLM Suite while it worked out the memory estimate. Such values are now ignored and the model is treated as an ordinary one.
- **0.39.0** — Inkling 2 Mini (loop model) GPU split: llama.cpp divides this model's cache slots, not its weights, over the GPUs, so a split such as 55/45 put every layer on the first GPU and ran out of memory.
  - LLM Suite now converts your custom split (or, on two or more GPUs with the automatic split, each GPU's free memory) into the split llama.cpp needs and shows the value it passes under **GPUs**.
  - The memory estimate places these models as llama.cpp does and counts the large prompt scratch buffer of Inkling models; when that does not fit, it says which micro-batch would.
  - Settings are never changed for you.
  - Tested on two GPUs with the split 27/73 and micro-batch 128; the converted split itself was not loaded on a GPU.
  - See [Loading Models](LLM-Suite-Loading-Models#inkling-2-loop-models).
- **0.38.0** — Fixes from an audit. Quitting stops a running adapter conversion or practice-set generation and removes its partial output.
  - A hardware benchmark no longer starts while a model is answering something (and chat waits for a running benchmark); a refused send keeps your draft.
  - Practice work folders older than 30 days are removed at start.
  - Deleting a Writing project waits for saves in flight.
  - A broken settings file or a failed start-up step no longer stops the app on "Starting...".
  - Wildcard file searches no longer stall on odd patterns.
  - Smaller fixes: stop strings accept Enter, number fields clamp typed values, adapter conversion works on exFAT/FAT drives and network shares.
  - Not tried with a real model, GPU or phone.
- **0.37.0** — [Practice task sets](LLM-Suite-Reverse-Engineering#task-sets) on the Reverse Engineering page: generate a new labelled set of practice tasks with **New set…**, pick a set from the **Set** list, remove a set. Four new task types: hidden environment variable, obfuscated string, bytecode VM crackme and file header magic. Not yet tried with a real model.
- **0.36.1** — The model picker (`Ctrl+L`) has the sampling and thinking settings of [OpenRouter models](LLM-Suite-OpenRouter#sampling-settings), per mode, as it has for local models.
- **0.36.0** — New **[OpenRouter page](LLM-Suite-OpenRouter)** (`Ctrl+0`): models at OpenRouter in Chat, MCP tools, Writing, Adventure, Reverse Engineering and batch practice, with an encrypted key, a daily spending limit ($1 to start with) and the cost per reply. Other apps may use only the models ticked **Allow other apps**. Not yet tried with a real key.
- **0.35.0** — A **Coding** mode next to Chat, Reverse engineering, Adventure and Writing, used by [RulZ Coding Agent](Coding-Agent) ([Settings per mode](LLM-Suite-Loading-Models#settings-per-mode)).
  - The [local API](LLM-Suite-Local-API-Server#settings-per-mode-for-other-apps) lets other apps read a model's Coding and Reverse engineering settings, ask for a reload, and refuse to be answered on a rental.
  - [Writer for Android](Writer-Android-App) can see and reload a model's Writing and Adventure settings.
- **0.34.1** — The load panel has each mode's own sampling, and the sampling that only other programs use is now called [API server sampling](LLM-Suite-Loading-Models#api-server-sampling) and set for all modes; values entered there for a mode can be taken over with one button. A batch run's [context per session](LLM-Suite-Reverse-Engineering#batch-runs) starts from the model's saved Reverse engineering context.
- **0.34.0** — The [practice tasks](LLM-Suite-Reverse-Engineering#practice-tasks) show what the chosen model has solved and failed, and **Only unsolved** goes by that model. The [training data export](LLM-Suite-Reverse-Engineering#recording-and-exporting-training-data) can leave out models.
- **0.33.0** — Each model can have its own load settings, sampling and system prompt for Chat, Reverse engineering, Adventure and Writing: [Settings per mode](LLM-Suite-Loading-Models#settings-per-mode). A bar offers a reload when a model is loaded with other settings than the mode wants.
- **0.32.1** — A PDF that claims a made-up number of pages could freeze the app for seconds. PDFs that claim more than 100,000 pages are now refused.
- **0.32.0** — Models can read PDFs: the built-in [`read_pdf` tool](LLM-Suite-MCP-Tools#reading-pdfs) reads pages or searches a PDF, and PDFs can be [attached to a chat](LLM-Suite-Chat#attachments). Text only, no OCR.
- **0.31.1** — A model on a [vast.ai rental](LLM-Suite-vast-ai) whose type the rental's llama.cpp build doesn't know now fails with a plain explanation and the fix, instead of the server log.
- **0.31.0** — Models from Hugging Face are downloaded onto a rental over 16 connections, with the speed shown, on the **[vast.ai page](LLM-Suite-vast-ai)**. Cancelling a setup stops the download on the instance.
- **0.30.0** — Fix: on the **[vast.ai page](LLM-Suite-vast-ai)** renting was mostly refused with *"That offer is not available any more"*. The offers can be sorted by **DLPerf/$/hr**, and the rent window keeps the last used settings.

</details>

<details>
<summary>Versions 0.20 to 0.29</summary>

- **0.29.0** — New **[vast.ai page](LLM-Suite-vast-ai)** (`Ctrl+9`): rent a GPU and run the model on it, with everything else staying on this PC.
  - Rent, start, stop and destroy from the app with the price shown first, several instances at once, models from Hugging Face or uploaded from this PC, auto-stop with a watchdog on the instance.
  - Remote models work in chat, Reverse Engineering, Writing, Adventure and the API server.
  - **[Batch runs](LLM-Suite-Reverse-Engineering#batch-runs)** can work on several practice tasks at once, on one or more hosts.
  - Not yet tried on a real rental.
- **0.28.1** — Fix: in **[Adventure mode](LLM-Suite-Adventure-Mode)** every passage ended with *"The choices could not be read"* on models that think: they spent the whole choices budget reasoning. Choices are now written without thinking, and at least two are required. On a passage that has none, press **New choices**.
- **0.28.0** — New **[Adventure mode](LLM-Suite-Adventure-Mode)** (`Ctrl+8`): choose-your-own-adventure stories played with the loaded model.
  - Start from your own idea or a Writing project's characters and places; pick a choice (keys 1 to 4) or type what you do; every step is kept as a tree you can go back into, with **Try again**, **New choices**, **Edit**, tracked inventory, stats and facts, a Map and Markdown export.
  - Also playable from [RulZ Writer for Android](Writer-Android-App) 0.2.0.
  - One model job now runs at a time across adventures, phone Writing runs and chats.
  - Not yet tried with a real model.
- **0.27.0** — RulZ Coding Agent 0.22.0 can change the **[Reverse Engineering](LLM-Suite-Reverse-Engineering#practice-tasks)** page's practice kit folder through the new `POST /v1/re/kit`, so both apps use one kit; this window follows the change. Reverse-engineering calls to the [API server](LLM-Suite-Local-API-Server) are now refused when they come from a web page.
- **0.26.2** — Fix: on the **[Reverse Engineering](LLM-Suite-Reverse-Engineering#practice-tasks)** page, practice tasks run by RulZ Coding Agent were listed under the sessions but not counted in the family tiles (solved / tried). They now count there too, and **Start next task** and the batch run's **Only unsolved** skip the tasks they solved.
- **0.26.1** — Fix: on the **[Writing](LLM-Suite-Writing-Mode#outline)** page, rejecting one chapter of a **Plan chapters** card threw the whole plan away. Each planned chapter and scene now has its own **X**; **Reject all** still drops the lot.
- **0.26.0** — **Phone access**: write from an Android phone with [RulZ Writer for Android](Writer-Android-App).
  - Turn on **Settings → Phone access → Let my phone connect** and scan the QR code.
  - Needs Tailscale on both; the phone edits scenes and the story bible with the same save rules and runs the AI actions, summaries, checks, Update state and interviews here on the computer.
- **0.25.1** — A model whose type your llama.cpp build doesn't know now fails with a plain explanation (*"This llama.cpp build does not support the model type '…'"*) and what to do, instead of six lines of server log. See [Troubleshooting](LLM-Suite-Troubleshooting#a-model-fails-with-unknown-model-architecture).
- **0.25.0** — **[Writing benchmark](LLM-Suite-Writing-Mode#writing-benchmark)**: **Settings for all candidates** sets sampling and load settings for every candidate in a run (a candidate's own changes still win), and every output's generation and prompt speed is saved, with each candidate's average tokens/s in the scoreboard.
- **0.24.1** — Fix: with **DRY** on (it is on in the Writing defaults), some llama-server builds refused every reply with "dry_penalty_last_n ... got -1", so Writing actions, writing benchmark outputs and chats failed. -1 (the whole context) is the server's default, so it is no longer sent.
- **0.24.0** — **[Writing benchmark](LLM-Suite-Writing-Mode#writing-benchmark)**: **Adjust settings** on each candidate changes its sampling and its load settings (context, GPU layers, KV cache and more) for that run only, without touching your presets or the model's saved settings. Every candidate now loads with exactly its own settings.
- **0.23.1** — Fix: a model whose load settings had **DRY look-back** set to -1 (the whole context) failed to load with "invalid dry-penalty-last-n = -1". -1 is the server's default, so it is no longer passed when loading.
- **0.23.0** — **[Writing mode](LLM-Suite-Writing-Mode)** stage 4: **[Recording](LLM-Suite-Writing-Mode#recording-and-training-data)** of what you do with each AI suggestion, and **Export training data** as SFT and DPO files; adapter base-model hints; a blind **[Writing benchmark](LLM-Suite-Writing-Mode#writing-benchmark)** that ranks models, adapters and sampling settings by your votes. Not yet tried with a real model.
- **0.22.0** — **[Writing mode](LLM-Suite-Writing-Mode)** stage 3: **[Check](LLM-Suite-Writing-Mode#consistency-check)** a scene or chapter for continuity, character, timeline, POV and tense problems, marked in the text; **[Tracked state](LLM-Suite-Writing-Mode#tracked-state)** of who is where and knows or carries what, scene by scene, which goes into every request; **Update state** proposals you accept per change; **[Character interviews](LLM-Suite-Writing-Mode#character-interview)** and voice notes for dialogue.
  - Not yet tried with a real model.
- **0.21.0** — **[Writing mode](LLM-Suite-Writing-Mode)** (`Ctrl+7`): write a novel with a local model.
  - Projects are plain Markdown folders with an outline of chapters and scenes, a story bible whose entries are pulled into requests by keyword, and a scene editor where **Continue**, **Draft scene**, **Rewrite**, **Expand**, **Condense** and **Dialogue** come back as changes you accept or reject.
  - Requests are assembled to fit the model's context, and your text is protected by atomic saves, an unsaved-text journal, conflict warnings, history and a trash.
  - Not yet tried with a real model.
- **0.20.0** — **[Repetition and variety](LLM-Suite-Chat#repetition-and-variety)** samplers for fiction: **DRY** stops the model repeating whole phrases, **XTC** now and then drops the most likely word for less predictable prose, and **Avoid words** discourages words you list (such as "tapestry").
  - Set them per chat, in **Settings → New chats** or as a model's defaults; they are off unless you turn them on.
  - Not yet tried with a real model.

</details>

<details>
<summary>Versions 0.10 to 0.19</summary>

- **0.19.0** — **[Benchmark load settings](LLM-Suite-Model-Library#benchmarking-load-settings)** from My Models: pick values for GPU layers, MoE offload, KV cache type, draft tokens, context and batch sizes, and the app loads the model with every combination (up to 48), runs the same prompt, and shows load time, time to first token, prompt and generation speed, draft acceptance and peak VRAM next to the memory estimate.
  - The fastest row is marked, and any row can be saved as the model's defaults.
  - Not yet tried on a real GPU.
- **0.18.0** — **[LoRA adapters](LLM-Suite-Loading-Models#lora-adapters).** Load a model with one or more adapters from your models folder, each with a default strength, and change the strengths [per chat](LLM-Suite-Chat#chat-settings-right-panel) without reloading.
  - **My Models** lists the [adapters](LLM-Suite-Model-Library#adapters) and can **convert a Hugging Face PEFT adapter** to GGUF.
  - Other apps can pick adapters through the [load-config API](LLM-Suite-Local-API-Server#load-settings-from-other-apps), and [batch runs](LLM-Suite-Reverse-Engineering#batch-runs) record which adapters a model had.
  - Not yet tried with a real adapter.
- **0.17.0** — **New look and icon.** The same dark and light colours, fonts, buttons and keyboard focus outline as the launcher. The app has its own icon, a brain circuit.
- **0.16.0** — **[Batch runs](LLM-Suite-Reverse-Engineering#batch-runs)** on the Reverse Engineering page: run the practice tasks one after another without you (family, task cap, tries per task, a time limit per task, only unsolved) and compare models on a scoreboard with a score per family and each task's result.
  - Tool calls that would ask are refused instead of waiting, and a stopped run can be carried on later.
  - Not yet tried on a real model.
- **0.15.1** — Fixes from an audit. Sending while a model is still loading waits for that load instead of restarting it with the saved settings, and reloading a model keeps it the active one.
  - A follow-up question no longer turns a solved practice task into a failed one.
  - A clone's output folder can't be inside the target, and a target path pasted in quotes is protected too.
  - A tool error no longer leaves a chat stuck on **Stop**, typed sampling values stay within the slider's range, and RE recordings stay in order and disappear with their chat.
  - The API server answers bad requests with `400` and too-large ones with a `413` the client actually receives.
  - Long replies stream more smoothly: Markdown is re-read block by block instead of whole on every update.
- **0.15.0** — **[Clone](LLM-Suite-Reverse-Engineering#cloning-a-program)** on the Reverse Engineering page: rebuild specific pieces of a program (file format, protocol, algorithm, …) or the whole program as new code, in a language you pick, into an output folder.
  - The model gets write and read tools that only work in that folder, and up to 400 tool rounds.
  - Other apps can now [list RE sessions and practice tasks and start practice tasks](LLM-Suite-Reverse-Engineering#sessions-from-other-apps) through the API, which **RulZ Coding Agent** 0.18.0 and its phone app use.
- **0.14.0** — [MoE expert offload](LLM-Suite-Loading-Models#moe-expert-offload): keep a mixture-of-experts model's experts (all, or those of the first N layers) in system RAM while the rest runs on the GPU, with the memory estimate counting them. New **Tensor overrides** field under Advanced. Other apps, such as **RulZ Coding Agent** 0.17.0, can set it through the API (`cpuMoe`).
- **0.13.0** — [Reverse Engineering](LLM-Suite-Reverse-Engineering#sessions-from-other-apps) sessions run from **RulZ Coding Agent** (0.16.0) are recorded through the API server too, and listed, graded and exported on the Reverse Engineering page. Other apps can do the same with the `x-rulz-re-session` header and `/v1/re/sessions/{id}`. New option **Record sessions from other apps**.
- **0.12.0** — New **[Reverse Engineering](LLM-Suite-Reverse-Engineering)** mode (**Ctrl+6**): pick a program and a goal, and a local model analyses it with the REA tools, using a built-in calculator, RE sampling settings and up to 80 tool rounds.
  - Read-only tools run without asking. Sessions can be recorded, graded and exported as `train.jsonl` for fine-tuning, and practice tasks from the RE training kit are checked automatically.
  - New and not yet tried on a real model.
- **0.11.0** — Long chats keep your latest question: **Truncate middle** now drops whole older exchanges and always keeps the current one with its tool calls, and it works with Gemma 3.
  - Tool use is faster (the model no longer re-reads the whole chat every round), **Stop** cancels a running tool, and the approval question shows on every page.
  - **Esc** only stops a reply when it isn't closing something else, and number fields let you finish typing.
  - The API server never unloads a model that is in use and restarts itself when you change its port.
  - In a folder with several models, each gets its own vision projector, memory estimates for Gemma and similar models are much closer, a damaged settings file is kept aside instead of replaced, and the download is smaller.
- **0.10.0** — New loads use a `Q8_0` KV cache by default (about half the memory); the **Save VRAM** button switches an existing model's settings to it.
  - New **Keep vision projector on CPU** option.
  - Two loads started together take turns instead of leaving two models in memory; stopping a model makes sure its process ends.
  - Smoother streaming and a faster model library.

</details>

<details>
<summary>Versions 0.3.9 to 0.9.1</summary>

- **0.9.1** — Claude Code works with models whose chat templates only allow a system message at the start, such as Qwen 3.5-based ones: the [API server](LLM-Suite-Local-API-Server#using-claude-code-with-your-local-models) moves its later system messages into the system prompt.
- **0.9.0** — Each model has its own [sampling defaults](LLM-Suite-Loading-Models#api-server-sampling) (temperature, top P and more) for programs using the API, with a switch to [override what programs like Claude Code send](LLM-Suite-Loading-Models#api-server-sampling).
- **0.8.0** — Other programs can [unload a model](LLM-Suite-Local-API-Server#endpoints) with `POST /v1/models/{id}/unload` to free its memory when they're done with it.
- **0.7.0** — The [API server answers model names you don't have](LLM-Suite-Local-API-Server#a-model-you-dont-have) with your loaded or default model, so [Claude Code can use your local models](LLM-Suite-Local-API-Server#using-claude-code-with-your-local-models) with two settings.
- **0.6.0** — [Deleting a message](LLM-Suite-Chat#working-with-messages) also deletes the reply that answers it, and a pop-up offers **Undo** to put them back.
- **0.5.0** — [Send a message while the model is replying](LLM-Suite-Chat#sending-while-it-replies): **Send now** stops the reply, keeps what it had (thinking included) and carries on with your note; **Send after reply** queues the note until the reply ends.
- **0.4.0** — New setting **Settings → New chats → Keep reasoning open after the answer**: the [reasoning block](LLM-Suite-Chat#reasoning) stays open once the answer starts instead of folding away. Off by default.
- **0.3.9** — First release from the suite repository. [Choose the draft model](LLM-Suite-Loading-Models#choosing-the-draft-model) for speculative decoding, including a model's [built-in MTP layers](LLM-Suite-Loading-Models#built-in-mtp-layers), also from other apps through the [API](LLM-Suite-Local-API-Server#load-settings-from-other-apps) (`draftFile`, `draft_choices`).

</details>

## Status and roadmap

Download the latest installer from the [Releases page](https://github.com/speedyrulz/RulZ-AI-Tools-Suite/releases). The app is young and moves quickly, so check the release notes when you update.

The three features planned here earlier have all shipped: [Fast resume](LLM-Suite-Loading-Models#fast-resume-0680) (0.68.0), chatting with your documents through [document folders](LLM-Suite-Chat#document-folders-0800) (0.80.0) and [voice](LLM-Suite-Chat#voice-0810) (0.81.0).

Found a bug or want a feature? Open an [issue](https://github.com/speedyrulz/RulZ-AI-Tools-Suite/issues).
