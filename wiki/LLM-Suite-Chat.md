# Chat

The Chat page (Ctrl+1) has your chats on the left, the conversation in the middle, and that chat's settings on the right (hide them with **Ctrl+B**).

![Chat](https://raw.githubusercontent.com/speedyrulz/RulZ-AI-Tools-Suite/main/apps/rulz-llm-suite/docs/screenshots/chat-dark.png)

## Chats

- **New chat** (Ctrl+N) starts an empty chat with your default system prompt and sampling settings, or the selected model's own [Chat settings](LLM-Suite-Loading-Models#settings-per-mode). A chat is saved as you go.
- Each chat has a **⋯** button with rename (double-clicking the chat also renames it), pin, move to a folder, duplicate and delete. **Delete moves the chat to the Recycle Bin.**
- Use **New folder** to group chats, and the search box to find one. Pinned chats stay at the top. A folder's **⋯** menu has **Project settings**, **Rename** (both 0.104.0+) and **Delete folder (keeps chats)**.
- Click the chat's title above the conversation to rename it.

## Search

*(0.99.0)* The search box above the chat list filters titles as you type, and after a short pause also lists **messages** that contain the text, newest chat first, with a few words around each match. Click one to open the chat at that message, with the words highlighted.

- It looks in messages, thinking, tool calls and their results, and the text of attached files. A match outside the visible text says so (Thinking, Tool or File), and opens the folded block for you.
- It finds the words as they are written, whatever the capitals; a space also matches a line break, and bold or italic marks around it. Type at least two characters.
- A reply still being written is found once it is finished.

**Ctrl+F** searches the open chat: it counts the messages and blocks that match, and **Enter** and **Shift+Enter** go through them, including parts that are folded or not on screen yet. **Esc** closes it; while it is open, a reply being written is stopped by the next **Esc**.

## Project folders

*(0.104.0)* **Project settings** in a folder's **⋯** menu gives the folder:

- **instructions**, added after the preset's or the model's own system prompt;
- a **preset**, for the system prompt and sampling settings;
- **[document folders](#document-folders-0800)** the chats draw on;
- a **preferred model**.

The **+** on the folder starts a chat with these settings. They are copied into the chat, so changing the project later doesn't change chats you already have (only an open, empty one that you haven't changed). **Apply project settings** in a chat's menu gives a chat the current ones, with **Undo**; its messages stay as they are.

- Moving a chat with messages into a project changes only its folder. The pop-up offers **Apply project settings**.
- With nothing loaded, a new project chat uses the preferred model, and your first message loads it. With another model loaded, the message box offers **Load** or **Use** instead of switching by itself. A preferred model at OpenRouter is never connected by itself: the message box offers **Connect**.
- Renaming a folder takes its chats and settings along. Deleting it keeps the chats with the settings they have; only its project settings are gone.
- The settings are kept in `folder-settings.json` beside the chats.

## Sending messages

Type in the box at the bottom and press **Enter** (Shift+Enter for a new line). **Esc** or the stop button stops a reply. If a dialog or menu is open, or you are editing a message or a title, Esc closes or cancels that instead.

The line under the message box says which model answers, and where: for example **Chatting with ... on vast.ai** for a model on a [rental](LLM-Suite-vast-ai), or that your messages go to OpenRouter for an [OpenRouter](LLM-Suite-OpenRouter) model. Settings an OpenRouter model does not take are greyed out in the chat settings panel.

If the model you picked isn't loaded yet, sending a message loads it first with its saved settings (for an OpenRouter model, it connects it). If it is already loading, the message waits for that load instead of restarting it (since 0.15.1).

### Sending while it replies

You can keep typing while the model answers: **Enter** stops the reply and sends your note, and the model carries on from where it was.

<details>
<summary>More details</summary>

Since 0.5.0 you can keep typing while a reply is being written, for example when you see the model thinking about something you already know the answer to. While a reply streams in the open chat:

- **Enter** (or the arrow button) is **Send now**: the reply stops, what it had so far stays in the chat (its thinking too, marked *Stopped here to add your note*), and your note is sent right away. The note reaches the model together with a quote of its thinking so far, so it carries on from there instead of starting over. The restart is quick because the engine reuses what it already read.
- **Ctrl+Enter** (or the clock button) is **Send after reply**: the note waits above the message box and is sent as soon as the reply finishes. Use its arrow to send it now instead, or **×** to cancel it. If you press Stop yourself, a waiting note stays there until you send or cancel it.

A local model can't read new input in the middle of a reply, which is why both options stop or wait for it.

Each reply shows its **tokens per second**, the number of generated tokens, the time to first token, the prompt size (and how much was served from cache), and why it stopped (**Finished**, **Hit the token limit**, **Called tools**, **Stopped** or **Error**). A reply from an [OpenRouter](LLM-Suite-OpenRouter) model also shows its **Cost at OpenRouter** when OpenRouter reports a cost above zero.

</details>

### Reasoning

Models that "think" before answering show a collapsible **Thinking** block with a running timer; it folds away when the answer starts. **Settings → New chats → Expand reasoning blocks by default** keeps them open, including in chats you open later. **Keep reasoning open after the answer** (since 0.4.0) only stops a block from folding when the answer starts, so older replies still open folded. Either way you can fold a block by clicking it.

### Thinking mode

How much a reasoning model thinks before it answers. Changes apply to the next reply without reloading.

<details>
<summary>More details</summary>

The **Thinking** section of the chat settings panel controls how much a reasoning model thinks. The settings are sent with each message, so changes apply to the next reply without reloading the model.

| Setting | What it does |
| --- | --- |
| **Thinking** | **Auto** keeps the model's own behaviour; **On** or **Off** asks the chat template to think or skip thinking (the template's `enable_thinking` switch). |
| **Reasoning effort** | **Minimal** through **Max**, for models whose template takes an effort level (gpt-oss, for example). **Model's default** sends nothing. Since 0.86.0 a level the model's template does not have is sent as the nearest one it has, where before the reply failed. |
| **Thinking budget** | The most tokens the model may spend thinking before it has to answer. Empty = unlimited; 0 skips thinking. |
| **Budget message** | Shown once a budget is set: text added when the budget runs out, such as "Okay, time to give the answer." |

With **Thinking** set to **Off**, the effort and budget settings are hidden and not sent. Presets save these settings along with sampling, and **Settings → New chats** sets them for new chats. Models that don't support a setting simply ignore it.

</details>

### Attachments

Attach images (for models loaded with a vision projector), text files, PDFs and Word, Excel or PowerPoint files with the paperclip, by dragging or pasting.

<details>
<summary>More details</summary>

Click the paperclip, drag files onto the window, or paste.

- **Images** (up to 20 MB) are sent to the model **if it was loaded with a vision projector**. Otherwise you get a warning and the images are ignored. See [Model Library](LLM-Suite-Model-Library#sidecar-files).
- **Text and code files** (up to 2 MB) are inserted into your message as fenced code blocks.
- **PDFs** (up to 50 MB, since 0.32.0): their text is inserted the same way, with a marker for each page, so it works with any model. It is cut at 400,000 characters, with a note. A scanned PDF has no text to read, so nothing is attached (there is no OCR). A long PDF fills the context quickly; let the model read parts of it with the [`read_pdf` tool](LLM-Suite-MCP-Tools#reading-pdfs) instead.
- **Word, Excel and PowerPoint files** (`.docx`, `.xlsx`, `.pptx` and their macro versions, up to 50 MB, since 0.96.0): their text is inserted the same way, with a marker for each slide or sheet, and cut at 400,000 characters with a note. Only text is read: no pictures, charts, comments, speaker notes, headers, footers or footnotes. Excel cells give the stored value, so a date or a percentage appears as a plain number. Save an old `.doc`, `.xls` or `.ppt` in the new format first, and take the password off a protected file.

</details>

### Working with messages

Hover a message for its actions: **copy**, **edit**, **regenerate** (or resend, for your own message), **continue** (keep going from where a reply stopped), **branch** (copy the chat up to that message into a new chat) and **delete**. Editing your own message can resend it from that point.

### Versions of a reply

*(0.98.0)* A reply you regenerated shows **2 of 3** with arrows. The arrows only show the other versions; nothing in the chat changes. On the last reply, **Use this reply** makes the version you are reading the chat's reply, and the others stay available. The model sees that version from then on, and the training data export treats it as the one you kept.

- Each version keeps its own thinking, rating, sources and speed numbers. Token probabilities are not kept for earlier versions, because they would make the chat file very large. Versions regenerated away before 0.98.0 have only their text, thinking and rating.
- Under later messages the versions are read-only, because those messages answer the text that is there. To go on from another version, **branch** at that reply and choose it in the new chat.
- The newest eight other versions are kept, and always the one you just replaced.

**Copy** copies the message's text without its reasoning. **Delete** on your own message also deletes the reply that answers it, so no answer is left without its question; on a reply it deletes only that reply. Since 0.6.0 a pop-up offers **Undo**, which puts the deleted messages back where they were. Delete is unavailable while a reply is being written.

## Prompt library (0.72.0)

Save prompts you use often and call them up by typing **/** in an empty chat box: `/sum` lists the prompts whose title starts with or contains "sum", the ones you use most first. **↑ ↓** choose, **Enter** or **Tab** uses one, **Esc** closes the list. The text goes into the box, where you can still change it before you send.

A prompt can have fields, written `{{name}}` or `{{name|default}}`. Picking such a prompt asks for them in a small form (**Ctrl+Enter** inserts). `{{date}}`, `{{time}}` and `{{clipboard}}` fill themselves.

The **book** button next to the paperclip opens the library: **New prompt**, edit the title (the `/` command) and text, **Delete**, and **Import** or **Export** the whole list as JSON. **Save as prompt** on any message you wrote opens it with that text. The library is kept in `prompts.json` in the app's data folder.

## Token probabilities (0.75.0)

Switch on **Token probabilities** in a chat's settings panel (right side). Each reply then keeps how likely every token was, with the model's five likeliest other picks.

- The **%** button under a reply shows the reply token by token, shaded by how unsure the model was.
- Click a token to see the other picks and their odds.
- The fast-forward button next to another pick opens a branch of the chat where the model took that token instead, and lets it write on from there.

This works with models on this PC and on vast.ai rentals (llama-server). OpenRouter does not send token probabilities, and llama-server sends none in a reply that offers the model tools.

## Compare two models side by side

The **Compare** tab at the top of the Chat page (0.67.0) sends one prompt to two candidates and shows both replies next to each other, each with its speed in tokens per second.

1. **New compare** opens the setup. Each side (A and B) is a model plus its own temperature, top-p, max tokens, system prompt and LoRA strengths. Both sides can use the same model with different settings or LoRAs, which compares them without reloading.
2. Type a prompt and send. You can keep going for several turns; each side keeps its own history.
3. Vote **A**, **B**, **Tie** or **Skip** (keys 1, 2, 3 and S). Each vote updates the **Scoreboard**, an Elo rating across all your compares, worked out the same way as the [Writing benchmark](LLM-Suite-Writing-Mode).
4. **Continue with A** (or B) turns that side into a normal chat with the same model, settings and LoRA strengths.

**Blind mode** hides which candidate is which. The sides are shuffled each turn and nothing shows in either column until both have finished. The names, speeds and any errors appear after you vote. A blind compare of two *different* models needs both loaded before you start (with **Unload previous model on load** turned off), so no load during a turn gives the answer away. Blind compares of one model against itself load as usual.

Compare runs on models on this PC. While it answers, nothing else (a chat, a batch, a phone job) uses the models. **Stop** ends both sides; if a model is still loading, Compare waits for the load to finish and unloads it again before anything else can start. Sessions are saved and can be reopened or deleted from the Compare list.

### Judge model (0.76.0)

**Judge…** in a compare (and in a [writing benchmark](LLM-Suite-Writing-Mode#writing-benchmark) run) lets a model of your choice, on this PC, a rental or OpenRouter, read both answers to each prompt and say which is better, with a one-line reason.

- **Both orders** (on by default) asks twice with the answers swapped. A judge that changes its mind gives a tie.
- You can say what to judge on; the default asks for the more helpful, correct and well-written answer.
- Verdicts are kept beside your votes, never in place of them. In blind mode the judge's verdict shows after you vote, and the run shows how often the judge agreed with you.
- The scoreboard switches between **Your votes** and **Judge's verdicts**.

Judging runs in the background, one pair at a time, so chats can use the model between pairs. A stopped judging run carries on where it left off.

## Export and training data

Since 0.63.0. **Export** in the chat header, in a chat's menu, or in a folder's menu:

- **Export as Markdown** or **Export as JSON** saves the chat (or every chat in the folder) into a folder you pick. The
  Markdown has the model's thinking in a collapsed block, names the attachments and summarises tool calls. An existing
  file is never overwritten: a number is added to the name. Files never go into the app's own data folder.
- **Thumbs up / thumbs down** under a reply rate it. Click the same thumb again to take the rating back.
- **Export training data…** (also **from all chats**) writes into a new, empty folder:
  - `train.jsonl`: replies you rated up, kept after regenerating others away, or edited (your text is used), each with
    the conversation before it.
  - `pairs.jsonl`: preference pairs: the kept or rated-up reply over the ones you regenerated away or rated down, and
    your edited text over the model's own.
  - `manifest.json`: what was exported, and how many replies were left out and why.

  RulZ LLM Trainer reads the folder as it is. RulZ LLM Trainer learns from every reply in a training row, so a reply
  that comes after one you rated down, stopped, or that ended on an error or the token limit is left out of
  `train.jsonl` (its pairs are still exported). Replies that were cut off, stopped, ended on an error or are empty are
  never training targets; prompts with images are left out, and email addresses are replaced.

Regenerated and edited replies are recorded from 0.63.0 on; older chats have only what you rate in them.

## Document folders (0.80.0)

A chat can draw on folders of your own files: notes, Markdown, text, code, PDFs (scanned PDFs have no text) and, since 0.96.0, Word, Excel and PowerPoint files (their text only). Folders you added before pick up their Office files by themselves.

1. In **Settings ▸ Document folders**, choose an **embedding model**: a small GGUF embedding model from your models folder, such as nomic-embed-text, bge-small or multilingual-e5. It runs in its own `llama-server` on the CPU by default (**GPU layers 0**), so the chat model keeps the GPUs.
2. **Add folder**. The app splits the files into parts and indexes them; the index lives in the app's data and your files are only read. It updates when files change and, since 0.95.2, when the app starts, and **Index again** does it by hand. Hidden folders, `node_modules`, `.git` and build folders are skipped.
3. In a chat's settings panel, tick the folders under **Document folders**.

Each message then gets the parts of those files most related to it (6 by default, within a token budget you set), placed before your message. The reply shows **From your documents:** with the files and lines (or PDF pages and slides); click it for the list and scores. **Try a search** in Settings shows what a message would get.

Chats with OpenRouter models get no parts unless you switch on **Also for OpenRouter chats**, because the text would then leave your PC.

## Voice (0.81.0)

**Dictation.** The microphone button next to the chat box (or **Ctrl+Shift+Space**) records until you click it again; whisper.cpp then writes the words into the box. The same button is in Writing's scene editor (it types at the cursor), the character interview and Adventure. Audio stays on your PC.

**Read-aloud.** The speaker button under a reply reads it aloud (code, links and thinking are skipped); click it again to stop. **Read new replies aloud** in Settings does it for every reply.

**Setting it up** in **Settings ▸ Voice**:

- **Get whisper.cpp** (CPU or CUDA) downloads the official Windows build from whisper.cpp's GitHub release, checked against GitHub's sha256. Or point to your own `whisper-server.exe`.
- **Get speech model** downloads a whisper model (Base or Small, English-only or any language, or Large v3 turbo), checked against its sha256. Base and Small are fast enough on the CPU, which is the default (**Use the GPU** off).
- **Language**: detect, or a fixed language.
- Read-aloud uses `llama-tts` from your llama.cpp build (build the `llama-tts` target too) with the OuteTTS and WavTokenizer models: **Get read-aloud models** downloads them (670 MB). It runs on the GPU by default (**GPU layers**; 0 for the CPU, slow).

whisper.cpp starts on first use and stops after ten idle minutes.

## Context

A meter above the conversation shows how much of the model's context window the chat uses, for example `3.3K / 8K`. It includes the tool descriptions sent with every message, so it matches what the model actually receives.

When a chat grows past the window, **Chat settings → Context** decides what happens:

- **Truncate middle** (default) drops the oldest exchanges in the middle, each with its replies and tool calls, and keeps the system prompt, your first message and the current exchange. If that still isn't enough, your first message goes next, then the older tool steps of the current reply.
- **Stop and show an error** leaves the chat alone and tells you to load a larger context or start a new chat.

### Handoff to a new chat

When a chat nears the end of the model's context, the model writes a summary and a new chat carries on from it.

<details>
<summary>More details</summary>

When a chat reaches **85%** of the context window, a popup offers a handoff. You can also start one at any time with the **arrow button** in the chat header (it asks to confirm).

If you accept:

1. The model writes a detailed handoff message, in your voice, covering the goal, key facts and decisions, important specifics, progress so far, and open questions and next steps. You watch it being written and can cancel.
2. A new chat opens with the **same model, system prompt, sampling settings, preset and folder**, and the handoff is sent as its first message.
3. The original chat stays as it was.

To leave room for the summary, the model's reasoning is switched off while it writes the handoff. Images from the old chat aren't carried over. If you choose **Not now** in the automatic popup, it won't ask again for that chat; the button still works.

</details>

## Chat settings (right panel)

Each chat's system prompt, sampling, thinking and tool settings, which you can save as presets.

<details>
<summary>More details</summary>

| Section | What it holds |
| --- | --- |
| **Preset** | Save the chat's system prompt, sampling and thinking settings under a name, and apply or delete presets. |
| **System prompt** | Instructions the model sees at the start of the chat. |
| **Sampling** | Temperature, Top K, Top P, Min P, repeat, presence and frequency penalties, max response tokens, seed and stop strings. The reset button restores the model's own defaults for the chat's mode, or those from **Settings → New chats**. |
| **Repetition and variety** | DRY, XTC and **Avoid words** (see below). A badge shows how many are on. |
| **Thinking** | Thinking on or off, reasoning effort, thinking budget and budget message. See [Thinking mode](#thinking-mode). |
| **Tools (MCP)** | **Let the model use tools** switches tool use on or off, and in on-demand mode it lists the tools loaded in this chat (click one to unload it, or **Clear**). See [MCP Tools](LLM-Suite-MCP-Tools). |
| **Adapters** (0.18.0+) | Shown when the chat's model was loaded with [LoRA adapters](LLM-Suite-Loading-Models#lora-adapters): an on/off switch, a 0–2 strength slider and a number box (-4 to 4) for each, starting from the strengths it was loaded with. **Use model defaults** goes back to them. Changes apply from the next message without reloading, but the model processes the chat again from the start. Models at OpenRouter have no adapters. |
| **Structured output** | Constrain replies to a JSON schema. The schema must be valid JSON. |
| **Context** | The overflow behaviour described above. |

The preset, system prompt, sampling, thinking, adapter and structured output settings belong to each chat, so changing them doesn't affect your other chats. The **Let the model use tools** switch and the **Context** choice are app-wide: they apply to every chat.

</details>

### Repetition and variety

Three optional samplers for long creative writing that cut word-for-word repeats and add variety. All off by default.

<details>
<summary>More details</summary>

Three samplers that help with long creative writing. All are off by default, so chats you don't change send the same requests as before.

- **DRY** penalises text that would repeat an earlier passage word for word, which works better for prose than **Repeat penalty** (that one also penalises common words and names). Turn it on with **DRY multiplier** (0.8 is typical). **Sequence breakers** reset the matching; add character names there so DRY doesn't steer away from them.
- **XTC** now and then removes the most likely next words when several are likely, for less predictable prose. **XTC probability** turns it on (0.5 is typical); **XTC threshold** above 0.5 turns it off.
- **Avoid words** discourages each word you list, one per line, at the **Strength** you set (100 means effectively never). It works on tokens, so list distinctive words such as *tapestry* or *testament*: in a phrase made of common words, every word of it would be avoided.

DRY and XTC can also be set as a model's defaults in its load settings, and the [local API server](LLM-Suite-Local-API-Server) accepts them in a model's load config.

</details>

## Markdown and code

Replies render Markdown with tables, task lists and syntax-highlighted code blocks with a copy button. Maths written as `$…$`, `$$…$$`, `\(…\)` or `\[…\]` renders with KaTeX.

### Diagrams

*(0.105.0)* A finished **Mermaid** code block (a flowchart, sequence diagram, Gantt chart, pie chart and so on) has a **Draw** button beside **Copy**. It shows the diagram in place of the code; **Code** switches back. Nothing is drawn until you press it. Drawing works without internet.

- The diagram uses the app's dark or light theme, also when the text asks for another one. A wide or tall diagram scrolls inside its block.
- If a diagram can't be drawn, the reason stands above the code.
- Very big diagrams are refused, because they could freeze the window: more than 20,000 characters or 300 connections, for example. One that takes longer than 5 seconds is stopped.
- Pictures inside a diagram and animated lines are not drawn.
- A search that finds words inside a drawn diagram switches it back to code to show them.
