# Chat

The Chat page (Ctrl+1) has your chats on the left, the conversation in the middle, and that chat's settings on the right (hide them with **Ctrl+B**).

![Chat](https://raw.githubusercontent.com/speedyrulz/RulZ-AI-Tools-Suite/main/apps/rulz-llm-suite/docs/screenshots/chat-dark.png)

## Chats

- **New chat** (Ctrl+N) starts an empty chat with your default system prompt and sampling settings, or the selected model's own [Chat settings](LLM-Suite-Loading-Models#settings-per-mode). A chat is saved as you go, and a reply about every 2 seconds while it is written (0.115.0).
- Each chat has a **⋯** button with rename, pin, move to a folder, duplicate, export and delete. Double-clicking the chat also renames it. **Delete moves the chat to the Recycle Bin.** If Windows cannot move it there, the chat stays and a message says why.
- Use **New folder** to group chats, and the search box to find one. Pinned chats stay at the top. A folder's **⋯** menu has **Project settings**, **Rename** (both 0.104.0+) and **Delete folder (keeps chats)**.
- Click the chat's title above the conversation to rename it.
- A chat that could not be saved is tried again every few seconds. If you close the app before that worked, it asks **Some text could not be saved. Close anyway?** and names the chats (0.115.0).

## Project folders

*(0.104.0)* **Project settings** in a folder's **⋯** menu gives the folder:

- **instructions**, added after the preset's or the model's own system prompt;
- a **preset**, for the system prompt and sampling settings;
- **[document folders](#document-folders-0800)** the chats draw on;
- a **preferred model**.

The **+** on the folder starts a chat with these settings. They are copied into the chat, so changing the project later doesn't change chats you already have (only an open, empty one that you haven't changed). **Apply project settings** in a chat's menu gives a chat the current ones, with **Undo**; its messages stay as they are.

<details>
<summary>Moving chats, the preferred model, and renaming</summary>

- Moving a chat with messages into a project changes only its folder. The pop-up offers **Apply project settings**.
- With nothing loaded, a new project chat uses the preferred model, and your first message loads it. With another model loaded, the message box offers **Load** or **Use** instead of switching by itself. A preferred model at OpenRouter is never connected by itself: the message box offers **Connect**.
- Renaming a folder takes its chats and settings along. Deleting it keeps the chats with the settings they have; only its project settings are gone.
- The settings are kept in `folder-settings.json` beside the chats.

</details>

## Search

*(0.99.0)* The search box above the chat list filters titles as you type, and after a short pause also lists **messages** that contain the text, newest chat first, with a few words around each match. Click one to open the chat at that message, with the words highlighted.

**Ctrl+F** searches the open chat: it counts the messages and blocks that match, and **Enter** and **Shift+Enter** go through them, including parts that are folded or not on screen yet. **Esc** closes it; while it is open, a reply being written is stopped by the next **Esc**.

<details>
<summary>What is searched</summary>

- It looks in messages, thinking, tool calls and their results, and the text of attached files. A match outside the visible text says so (Thinking, Tool or File), and opens the folded block for you.
- It finds the words as they are written, whatever the capitals; a space also matches a line break, and bold or italic marks around it. Type at least two characters.
- A reply still being written is found once it is finished.

</details>

## Sending messages

Type in the box at the bottom and press **Enter** (Shift+Enter for a new line). **Esc** or the stop button stops a reply. If a dialog or menu is open, or you are editing a message or a title, Esc closes or cancels that instead.

The line under the message box says which model answers, and where:

- **Chatting with ... on vast.ai** for a model on a [rental](LLM-Suite-vast-ai).
- That your messages go to OpenRouter, for an [OpenRouter](LLM-Suite-OpenRouter) model. Settings such a model does not take are greyed out in the chat settings panel.

If the model you picked isn't loaded yet, sending a message loads it first with its saved settings (an OpenRouter model is connected). If it is already loading, the message waits for that load instead of restarting it (since 0.15.1).

### Sending while it replies

You can keep typing while the model answers: **Enter** stops the reply and sends your note, and the model carries on from where it was.

<details>
<summary>More details</summary>

Since 0.5.0 you can keep typing while a reply is being written, for example when you see the model thinking about something you already know the answer to. A local model can't read new input in the middle of a reply, so both options stop the reply or wait for it.

**Send now** (**Enter**, or the arrow button)

- The reply stops. What it had so far stays in the chat, its thinking too, marked *Stopped here to add your note*.
- Your note is sent right away, together with a quote of the model's thinking so far, so it carries on from there instead of starting over.
- The restart is quick because the engine reuses what it already read.

**Send after reply** (**Ctrl+Enter**, or the clock button)

- The note waits above the message box and is sent as soon as the reply finishes.
- Use its arrow to send it now instead, or **×** to cancel it.
- If you press Stop yourself, a waiting note stays there until you send or cancel it.

</details>

### The line under a reply

Each reply shows its speed in tokens per second and why it stopped.

<details>
<summary>Everything the line shows</summary>

- **Tokens per second**, the number of generated tokens and the time to first token.
- The prompt size, and how much of it was served from cache.
- Why it stopped: **Finished**, **Hit the token limit**, **Called tools**, **Stopped** or **Error**.
- **Cost at OpenRouter** for a reply from an [OpenRouter](LLM-Suite-OpenRouter) model, when OpenRouter reports a cost above zero.

</details>

### Reasoning

Models that "think" before answering show a collapsible **Thinking** block with a running timer; it folds away when the answer starts. You can fold or open a block by clicking it.

Two switches in **Settings → New chats** change this:

- **Expand reasoning blocks by default** keeps them open, including in chats you open later.
- **Keep reasoning open after the answer** (since 0.4.0) only stops a block from folding when the answer starts, so older replies still open folded.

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

### Diagrams

*(0.105.0)* A finished **Mermaid** code block (a flowchart, sequence diagram, Gantt chart, pie chart and so on) has a **Draw** button beside **Copy**. It shows the diagram in place of the code; **Code** switches back. Nothing is drawn until you press it. Drawing works without internet.

<details>
<summary>Looks and limits</summary>

- The diagram uses the app's dark or light theme, also when the text asks for another one. A wide or tall diagram scrolls inside its block.
- If a diagram can't be drawn, the reason stands above the code.
- Very big diagrams are refused, because they could freeze the window: more than 20,000 characters or 300 connections, for example. One that takes longer than 5 seconds is stopped.
- Pictures inside a diagram and animated lines are not drawn.
- A search that finds words inside a drawn diagram switches it back to code to show them.

</details>

### Page previews

*(0.106.0)* A finished **HTML** or **SVG** code block has an **Open preview** button. It opens the page in a window of its own, and its scripts run there. Nothing runs until you press it. One preview is open at a time.

The page was written by a model, so it is shut in: it runs in a separate process that can't reach the internet, your network, your files or the app.

<details>
<summary>What doesn't work in a preview, and when it closes</summary>

- A page that loads files from the internet (a script library, a font, a picture) looks wrong or does nothing. A note under the code says so. Ask the model to put everything in one file.
- Links to other pages, submitting forms, saved data (`localStorage`), pop-ups, downloads, 3D graphics and drag and drop don't work.
- Heavy animations are slower than in a browser, because a preview doesn't use the GPU, which holds your models.
- After a click a page can copy text to the clipboard, as any web page can.
- The preview closes when its page stops responding, uses more than about 1.5 GB of memory or goes to another address right away. The reason stands above the code. It also closes when the app's window is hidden or closed.
- Pages over 2 MB are not opened.

</details>

### Attachments

Attach images (for models loaded with a vision projector), text files, PDFs and Word, Excel or PowerPoint files with the paperclip, by dragging or pasting.

<details>
<summary>More details</summary>

Click the paperclip, drag files onto the window, or paste.

- **Images** (up to 20 MB) are sent to the model **if it was loaded with a vision projector**. Otherwise you get a warning and the images are ignored. See [Model Library](LLM-Suite-Model-Library#sidecar-files).
- **Text and code files** (up to 2 MB) are inserted into your message as fenced code blocks.
  - They can be UTF-8, UTF-16 or Windows-1252, as Notepad and PowerShell write them (0.115.0).
- **PDFs** (up to 50 MB, since 0.32.0): their text is inserted the same way, with a marker for each page, so it works with any model.
  - The text is cut at 400,000 characters, with a note.
  - A scanned PDF has no text to read, so nothing is attached (there is no OCR).
  - A long PDF fills the context quickly; let the model read parts of it with the [`read_pdf` tool](LLM-Suite-MCP-Tools#reading-pdfs) instead.
- **Word, Excel and PowerPoint files** (`.docx`, `.xlsx`, `.pptx` and their macro versions, up to 50 MB, since 0.96.0): their text is inserted the same way, with a marker for each slide or sheet.
  - The text is cut at 400,000 characters, with a note.
  - Only text is read: no pictures, charts, comments, speaker notes, headers, footers or footnotes.
  - Excel cells give the stored value, so a date or a percentage appears as a plain number.
  - Save an old `.doc`, `.xls` or `.ppt` in the new format first, and take the password off a protected file.

</details>

### Working with messages

Hover a message for its actions:

| Action | What it does |
| --- | --- |
| **Copy** | Copies the message's text without its reasoning. |
| **Edit** | Changes the text. Editing your own message can resend it from that point. |
| **Regenerate** (**Resend** on your own message) | Asks for the reply again. |
| **Continue** | Keeps going from where a reply stopped. |
| **Branch** | Copies the chat up to that message into a new chat. |
| **Delete** | On your own message, also deletes the reply that answers it, so no answer is left without its question. On a reply, deletes only that reply. |

Since 0.6.0 a pop-up offers **Undo** after a delete, which puts the deleted messages back where they were. Delete is unavailable while a reply is being written.

### Versions of a reply

*(0.98.0)* A reply you regenerated shows **2 of 3** with arrows. The arrows only show the other versions; nothing in the chat changes. On the last reply, **Use this reply** makes the version you are reading the chat's reply, and the others stay available. The model sees that version from then on, and the training data export treats it as the one you kept.

<details>
<summary>What versions keep, and versions under later messages</summary>

- Each version keeps its own thinking, rating, sources and speed numbers. Token probabilities are not kept for earlier versions, because they would make the chat file very large. Versions regenerated away before 0.98.0 have only their text, thinking and rating.
- Under later messages the versions are read-only, because those messages answer the text that is there. To go on from another version, **branch** at that reply and choose it in the new chat.
- The newest eight other versions are kept, and always the one you just replaced.

</details>

## Prompt library (0.72.0)

Save prompts you use often and call them up by typing **/** in an empty chat box.

- `/sum` lists the prompts whose title or text contains "sum": titles that start with it first, then the ones you use most.
- **↑ ↓** choose, **Enter** or **Tab** uses one, **Esc** closes the list.
- The text goes into the box, where you can still change it before you send.

The **book** button next to the paperclip opens the library: **New prompt**, edit the title (the `/` command) and text, **Delete**, and **Import** or **Export** the whole list as JSON. **Save as prompt** on any message you wrote opens it with that text. It asks before it deletes a prompt, and before it drops text you changed and did not save (0.107.5+).

<details>
<summary>Prompts with fields, and where the library is kept</summary>

- A prompt can have fields, written `{{name}}` or `{{name|default}}`. Picking such a prompt asks for them in a small form (**Ctrl+Enter** inserts).
- `{{date}}`, `{{time}}` and `{{clipboard}}` fill themselves.
- The library is kept in `prompts.json` in the app's data folder.

</details>

## Token probabilities (0.75.0)

Switch on **Keep each token's probability** under **Token probabilities** in a chat's settings panel (right side). Each reply then keeps how likely every token was, with the model's five likeliest other picks.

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

Compare runs on models on this PC. While it answers, nothing else (a chat, a batch, a phone job) uses the models. Sessions are saved and can be reopened or deleted from the Compare list.

**Blind mode** hides which candidate is which until you have voted.

<details>
<summary>Blind mode and stopping</summary>

**Blind mode**

- The sides are shuffled each turn, and nothing shows in either column until both have finished.
- The names, speeds and any errors appear after you vote. **Continue with** appears once every turn is voted on or skipped.
- A blind compare of two *different* models needs both loaded before you start (with **Settings → Models → Unload the previous model when loading another** turned off), so no load during a turn gives the answer away.
- Blind compares of one model against itself load as usual.

**Stop** ends both sides. If a model is still loading, Compare waits for the load to finish and unloads it again before anything else can start.

</details>

### Judge model (0.76.0)

**Judge…** in a compare (and in a [writing benchmark](LLM-Suite-Writing-Mode#writing-benchmark) run) lets a model of your choice, on this PC or at OpenRouter, read both answers to each prompt and say which is better, with a one-line reason.

- **Ask in both orders** (on by default) asks twice with the answers swapped. A judge that changes its mind gives a tie.
- You can say what to judge on; the default asks for the more helpful, correct and well-written answer.
- Verdicts are kept beside your votes, never in place of them. In blind mode the judge's verdict shows after you vote.
- You also see how often the judge agreed with you.
- The scoreboard switches between **Your votes** and **Judge's verdicts**.

Judging runs in the background, one pair at a time, so chats can use the model between pairs. A stopped judging run carries on where it left off.

## Export and training data

Since 0.63.0. **Export** in the chat header, in a chat's menu, or in a folder's menu saves chats as files, or turns the replies you liked into training data for RulZ LLM Trainer.

- **Export as Markdown** or **Export as JSON** saves the chat (or every chat in the folder) into a folder you pick.
- **Thumbs up / thumbs down** under a reply rate it. Click the same thumb again to take the rating back.
- **Export training data…** (also **from all chats**) writes three files into a new, empty folder:

| File | What is in it |
| --- | --- |
| `train.jsonl` | Replies you rated up, kept after regenerating others away, or edited (your text is used), each with the conversation before it. |
| `pairs.jsonl` | Preference pairs: the reply you kept, rated up or edited over the ones you regenerated away (unless you had rated those up), and your edited text over the model's own. |
| `manifest.json` | What was exported, and how many replies were left out and why. |

RulZ LLM Trainer reads the folder as it is.

<details>
<summary>What is left out, and file details</summary>

**Markdown and JSON**

- The Markdown has the model's thinking in a collapsed block, names the attachments and summarises tool calls.
- An existing file is never overwritten: a number is added to the name.
- Files never go into the app's own data folder.

**Training data**

- RulZ LLM Trainer learns from every reply in a training row. So a reply that comes after one you rated down, stopped, or that ended on an error or the token limit is left out of `train.jsonl` (its pairs are still exported).
- Replies that were cut off, stopped, ended on an error or are empty are never training targets.
- Prompts with images are left out, and email addresses are replaced.
- Regenerated and edited replies are recorded from 0.63.0 on; older chats have only what you rate in them.

</details>

## Document folders (0.80.0)

A chat can draw on folders of your own files: notes, Markdown, text, code, PDFs (scanned PDFs have no text) and, since 0.96.0, Word, Excel and PowerPoint files (their text only). Folders you added before pick up their Office files by themselves.

1. In **Settings ▸ Document folders**, choose an **embedding model**: a small GGUF embedding model from your models folder, such as nomic-embed-text, bge-small or multilingual-e5.
2. **Add folder**. The app splits the files into parts and indexes them.
3. In a chat's settings panel, tick the folders under **Document folders**.

Each message then gets the parts of those files most related to it, placed before your message. The reply shows **From your documents:** with the files and lines (or PDF pages and slides); click it for the list and scores.

For a web page (`.html`, `.htm`) it shows only the file name. When folders could not be searched, a note under the reply says why (0.115.0), for example that one is not indexed yet or was indexed with another embedding model.

<details>
<summary>Indexing and settings</summary>

- The embedding model runs in its own `llama-server` on the CPU by default (**GPU layers** 0), so the chat model keeps the GPUs.
- The index lives in the app's data, and your files are only read.
- The index updates when files change and, since 0.95.2, when the app starts. **Index again** does it by hand. In a big folder a change can take up to a minute to be found; a search in the folder shortens that to about 5 seconds (since 0.108.1).
- Hidden folders, `node_modules`, `.git` and build folders are skipped.
- A message gets 6 parts by default (**Parts per message**), within a token budget you set (**Most tokens they take**, 3,000 by default).
- **Try a search** in Settings shows what a message would get.

</details>

Chats with OpenRouter models get no parts unless you switch on **Also for OpenRouter chats**, because the text would then leave your PC. A note under the reply says that the folders were not searched.

## Voice (0.81.0)

**Dictation.** The microphone button next to the chat box (or **Ctrl+Shift+Space**) records until you click it again; whisper.cpp then writes the words into the box. Audio stays on your PC.

The same button is in Writing's scene editor (it types at the cursor), the character interview and Adventure.

**Read-aloud.** The speaker button under a reply reads it aloud (code, links and thinking are skipped); click it again to stop. **Read new replies aloud** in Settings does it for every reply.

**Setting it up** in **Settings ▸ Voice**:

- For dictation: **Get whisper.cpp** (CPU or CUDA), then **Get speech model**.
- For read-aloud: build the `llama-tts` target of your llama.cpp too, then **Get read-aloud models** (670 MB).

<details>
<summary>More about the voice settings</summary>

**Dictation**

- **Get whisper.cpp** downloads the official Windows build from whisper.cpp's GitHub release, checked against GitHub's sha256. Or point to your own `whisper-server.exe`.
- **Get speech model** downloads a whisper model (Base or Small, English-only or any language, or Large v3 turbo), checked against its sha256. Dictation uses the model you downloaded last, unless you choose one yourself.
- Base and Small are fast enough on the CPU, which is the default (**Use the GPU** off).
- **Language**: detect, or a fixed language.
- whisper.cpp starts on first use and stops after ten idle minutes.

**Read-aloud**

- It uses `llama-tts` from your llama.cpp build with the OuteTTS and WavTokenizer models.
- It runs on the GPU by default (**GPU layers**; 0 for the CPU, slow).

</details>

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
| **Token probabilities** | Keeps how likely each token of a reply was. See [Token probabilities](#token-probabilities-0750). |
| **Document folders** | The folders of your own files this chat draws on. See [Document folders](#document-folders-0800). |
| **Tools (MCP)** | **Let the model use tools** switches tool use on or off, and in on-demand mode it lists the tools loaded in this chat (click one to unload it, or **Clear**). See [MCP Tools](LLM-Suite-MCP-Tools). |
| **Adapters** (0.18.0+) | On/off and strength of each LoRA adapter the chat's model was loaded with (see below). |
| **Structured output** | Constrain replies to a JSON schema. The schema must be valid JSON. |
| **Context** | The overflow behaviour described above. |

**Adapters**

- Each [LoRA adapter](LLM-Suite-Loading-Models#lora-adapters) has an on/off switch, a 0–2 strength slider and a number box (-4 to 4), starting from the strengths it was loaded with. **Use model defaults** goes back to them.
- Changes apply from the next message without reloading, but the model processes the chat again from the start.
- Models at OpenRouter have no adapters.

**Which chats a setting applies to**

- **Let the model use tools** and the **Context** choice are app-wide: they apply to every chat.
- All the others belong to each chat, so changing them doesn't affect your other chats.

</details>

### Repetition and variety

Three optional samplers for long creative writing that cut word-for-word repeats and add variety. All off by default.

<details>
<summary>More details</summary>

Three samplers that help with long creative writing. All are off by default, so chats you don't change send the same requests as before.

- **DRY** penalises text that would repeat an earlier passage word for word, which works better for prose than **Repeat penalty** (that one also penalises common words and names). Turn it on with **DRY multiplier** (0.8 is typical). **DRY sequence breakers** reset the matching; add character names there so DRY doesn't steer away from them.
- **XTC** now and then removes the most likely next words when several are likely, for less predictable prose. **XTC probability** turns it on (0.5 is typical); **XTC threshold** above 0.5 turns it off.
- **Avoid words** discourages each word you list, one per line, at the **Avoid strength** you set (100 means effectively never). It works on tokens, so list distinctive words such as *tapestry* or *testament*: in a phrase made of common words, every word of it would be avoided.

DRY and XTC can also be set as a model's defaults in its load settings, and the [local API server](LLM-Suite-Local-API-Server) accepts them in a model's load config.

</details>

## Markdown and code

Replies render Markdown with tables, task lists and syntax-highlighted code blocks with a copy button. Maths written as `$…$`, `$$…$$`, `\(…\)` or `\[…\]` renders with KaTeX.
