# LLM Suite: plan for nine more features (December 2026, second plan)

Status: **plan only, nothing built.** Written 2026-12-24 against LLM Suite 0.95.10. The first plan
([feature-plan-2026-12.md](feature-plan-2026-12.md)) has shipped in full.

Each feature was designed against the code, then two separate reviewers looked for holes. Their findings are folded in, and
the ones that changed a design are marked **Review**. Line numbers are from 0.95.10 and will drift: search for the names.
All paths are under `apps/rulz-llm-suite`.

## 1. Order of work

One feature at a time, each in its own pull request and minor version, merged before the next starts. Nearly every feature
touches `main/index.ts`, `shared/ipc.ts`, the README, the wiki and the version files, so building them side by side would mostly
produce merge conflicts. The next free minor version is set just before each merge.

| Step | What ships | Size | Level | Why here |
| --- | --- | --- | --- | --- |
| 1 | **4** Office files in chat and document folders | Small | 1 | Reuses an existing reader, and fixes Word files being attached as unreadable text |
| 2 | **6A** Dataset flags, no model needed | Small | 3 | Starts with an export fix that is worth having by itself |
| 3 | **3** Flip between regenerated replies | Small to medium | 3 | Changes the chat message shape that search depends on |
| 4 | **1** Search inside chats, and Ctrl+F | Medium | 2 | Written once, against the final message view |
| 5 | **7** Model rules for API names | Small to medium | 3 | Independent of the rest; other programs rely on this code |
| 6 | **8** Benchmark several models | Medium | 2 | Reworks a job loop, so it goes before notifications |
| 7 | **6B** Judge model for datasets | Medium | 3 | Adds a job type, so it also goes before notifications |
| 8 | **2** Notifications | Small to medium | 1 | Attaches once to the final end point of every job |
| 9 | **9** Project folders | Medium to large | 2 | The largest change to `stores/chat.ts`, so after 3 and 1 |
| 10 | **5A** Mermaid diagrams in chat | Small to medium | 2 | After 1, so search highlighting and drawings are checked together |
| 11 | **5B** Isolated preview window for HTML and SVG | Medium | 3 | Highest risk, because it runs code a model wrote |

Notifications rank second in value but come eighth. Shipping them sooner is possible, at the cost of reworking two of their
hooks after steps 6 and 7.

"Level" is the staffing level in the owner's global rules. Level 3 means a high-effort Opus build and two independent reviews.

## 2. Decisions for the owner

Everything else has a default written into its feature below. These seven change what you would notice. Going ahead without an
answer means taking the recommendation.

| # | Question | Recommended | Alternative |
| --- | --- | --- | --- |
| 1 | Feature 3: what do the arrows do? | Only show the other versions. **Use this reply** makes one count | Each arrow press switches the chat's reply, which also changes training data |
| 2 | Feature 7: a rule needs a model that is not loaded, while another is in use or reserved | Refuse with 503 and unload nothing | Unload the other model, as an exact name does today |
| 3 | Feature 7: may a rule load its model at all? | Yes, with an **Only if already loaded** tick per rule | Always load |
| 4 | Feature 9: when do project settings apply? | Copied into a chat when it is created, plus **Apply project settings** for older chats | Live, so an edit changes every chat in the folder |
| 5 | Feature 6: how does the judge answer? | Keep or reject, with a one-line reason | A 1 to 10 score with a threshold |
| 6 | Feature 5B: may previewed pages use the internet? | Never. Pages that load libraries from the web will look wrong | Allow chosen hosts, each a way for a page to send text out |
| 7 | Feature 5A: which Mermaid version? | 13.0.0, pinned (released 2026-12-16). Draws in a worker that can be stopped | 12.4.1: longer in use, but runs in the app window and cannot be stopped if it hangs |

## 3. The features

### Step 1. Feature 4: Office files in chat and document folders

- **What you get:** drop, paste or pick a `.docx`, `.xlsx` or `.pptx` and its text is attached, as a PDF's is now. Document
  folders index them too, with slide numbers in the sources.
- **Limits:** text only. No pictures, charts, comments, notes, headers or footnotes. Excel dates and percentages appear as the
  stored numbers. Date formatting can follow later.
- **Today:** `readOffice` (`main/pdf/office.ts`) and its worker job exist, but only the API server uses them. `isTextFile`
  (`renderer/src/lib/attachments.ts`) looks for `xml` in the file type, and Office types contain `openxmlformats`, so a Word file
  under 2 MB is attached as raw zip bytes.
- **Design:**
  - Add `attachments:readOffice` beside `readPdf`, with the same 50 MB size check, cancel path and 400,000-character cut with
    a notice. The result is an ordinary text attachment, so sending, counting and export need no change.
  - **Review:** decide by file extension first and use the file type only when there is no extension. Windows with Excel
    installed can report `.csv` as an Excel type, and CSV must keep attaching as text.
  - **Review:** `readOffice` also returns its parts (`{label, text}[]`), and the folder index uses those. Searching the joined
    text for `[slide N]` would misread a document that contains such a line.
  - **Review:** the folder's status says how many files were only partly indexed because of the text limit.
  - Skip Word's `~$` lock files. Old or password-protected files get a clear message.
- **Saved data:** no format change. Existing folders pick up their Office files at the next update without re-embedding the rest.
- **Tests:** each type with its real Windows file type; `data.csv` reported as an Excel type; cut, empty, old and damaged files;
  slide and sheet labels; an existing index gaining one file.
- **On the PC:** drop real files from Explorer, including a CSV; index a folder with one file open in Word.
- **Done when:** all three types can be asked about in a chat and from a folder.

### Steps 2 and 7. Feature 6: sorting dataset outputs

**6A, flags without a model**

- **What you get:** outputs marked as duplicate, refusal or cut off, a **Flagged** filter, and **Reject flagged** with a count and
  Undo.
- **Export fix first (Review):** `datasetRows` (`shared/dataset.ts`) skips cut-off outputs as good answers but accepts them as the
  *rejected* side of a pair. Rejecting a cut-off output today therefore writes truncated text to `pairs.jsonl`, which could teach
  a model that long answers are worse. The rejected side must pass `usable()` too, and skipped ones are counted in the manifest.
- **Design:**
  - Flags are worked out in the window and never stored. They never set a verdict by themselves.
  - **Review:** a duplicate means the same text **for the same input**. Comparing across inputs would flag every repeated
    "yes" in a labelling run.
  - **Review:** **Reject flagged** covers refusals only. Duplicates and cut-off outputs are left out of the export instead of being
    rejected, so they never become bad examples.
  - Refusal detection is a short list of phrases, checked only at the start of the output.
  - `dataset:markMany` changes only outputs that still have the expected verdict and returns the ids it changed. **Review:** Undo
    uses that list, so it cannot clear verdicts you set by hand.
- **Tests:** a labelling run with repeated answers; no cut-off text on either side of a pair; Undo with a hand-set verdict.

**6B, the judge**

- **What you get:** a model you pick reads each undecided output and suggests Keep or Reject with a reason. **Accept suggested
  keeps** and **Accept suggested rejects** are separate buttons with counts and Undo. A suggestion never changes a verdict or the
  export until you accept it.
- **Design:**
  - The loop lives in `DatasetService`, which already owns the run file. It takes the model lock one output at a time, so chats
    get the model in between. It refuses to start while the run is being written, and the other way round.
  - The existing judge compares two answers and stops at 2,000 items. This needs its own one-answer prompt and parser, with the
    run's own limit of 80,000. An unclear answer gives no suggestion.
  - **Review:** one failed output is counted and skipped. The job stops only when the model cannot load or several requests in a
    row fail. Text is cut to fit the judge's context.
  - **Review:** each suggestion stores its model and a hash of the criteria. Changing the criteria makes old suggestions out of
    date, and **Judge again** replaces them.
  - **Review:** writing outputs again while judging waits for the judge to finish stopping, or the reset outputs would never be
    written.
  - An OpenRouter judge first shows how many outputs would be sent.
- **Saved data:** an optional `judged` on each output. `cleanRun` rebuilds outputs field by field, so it must copy it. Older app
  versions drop the suggestions but keep verdicts.
- **Tests:** stop and continue; edit, delete and write again during judging; one output too long for the judge; the export is the
  same with and without suggestions.
- **On the PC (GPU, ask first):** judge about 50 real outputs, then quit halfway and continue. Without a GPU: open a made-up run of
  20,000 outputs and check that the page stays usable.
- **Done when:** a run can be flagged, judged, continued after a restart, accepted in bulk and undone.

### Step 3. Feature 3: flip between regenerated replies

- **What you get:** a **2 of 3** control under a regenerated reply. Looking changes nothing. **Use this reply** on the last reply
  makes it the chat's answer: the model sees it next, and training exports treat it as the kept one.
- **Today:** up to eight replaced replies are saved as `replacedReplies`, but only the export reads them. They keep the text,
  thinking and rating. Speed, sources and your edit's original text are lost.
- **Design:**
  - Save stats, sources, thinking time, original text and error state with each version from now on.
  - Swapping builds the message **only** from the chosen version, so nothing leaks from the other one. All versions stay, in the
    order they were written.
  - **Review:** old token probabilities are not kept. With them, one reply could add an estimated 14 MB to a chat file that is
    rewritten on every save.
  - **Review:** add no new "incomplete" field, because older versions would ignore it and export cut-off text. A restored cut-off
    reply gets the existing "stopped" state, which old and new versions already leave out of training rows.
  - Earlier replies are read-only, since later messages were written against the current text. Branch the chat to change one.
  - No control on replies that call tools. **Use this reply** is hidden in Reverse Engineering practice chats.
  - In `pairs.jsonl`, a version you edited and then replaced uses the model's own text as the rejected side, not your correction.
- **Saved data:** new optional fields on replaced replies. Old chats open as they are.
- **Tests:** swapping there and back gives the original message; nothing leaks between versions; training rows and pairs follow the
  swap; refused while busy, on earlier replies and on tool replies.
- **On the PC:** back up the chats folder first. Swap, ask a follow-up, restart, and compare `pairs.jsonl` before and after.
- **Done when:** every saved version can be read and, on the last reply, brought back, and the export follows the choice.

### Step 4. Feature 1: search inside chats

- **What you get:** the search box still filters titles at once, and also lists matching messages with a snippet. Clicking one opens
  the chat at that message with the words highlighted. **Ctrl+F** searches the open chat, with next, previous and a count.
- **What is searched:** messages, thinking, tool calls and results, and attached text. Hits outside the visible text are labelled.
- **Design:**
  - No index file. The main process reads the chats once and keeps their text in memory, then rereads only changed files.
  - Plain text matching, ignoring case. **Review:** escape only true regex characters, or a search for `llama-server` would throw.
  - Find counts matching messages and highlights every occurrence. It uses its own bar, because Electron's page search misses
    collapsed blocks and messages not drawn yet.
  - Highlighting uses the browser's highlight API, so the message view itself is not changed.
  - **Review:** a jump switches a message back to its current reply, in case another version is being viewed.
  - If the sidebar search and Ctrl+F turn out too large together, the sidebar search ships first.
- **Saved data:** none.
- **Tests:** snippets around emoji and symbols; changed and deleted chats; damaged files; jump to a message that is gone.
- **On the PC:** time the first and a repeat search on your real chats; jump to the start of a long chat; matches inside thinking,
  tool results and code.
- **Done when:** a phrase from an old chat is found and shown in place, and Writing's own Ctrl+F still works.

### Step 5. Feature 7: model rules for API names

- **What you get:** a list on the Developer page such as `claude-haiku*` to a small model and `text-embedding-*` to an embedding
  model, each with optional Coding or Reverse engineering load settings. The request log shows which rule answered.
- **Order of matching:** a model's exact name, then your rules from top to bottom, then today's partial match, then today's
  fallback. With no rules, nothing changes. A request that names no model never uses a rule.
- **Design:**
  - Only `*` is a wildcard, matched without a regular expression because the name comes from outside.
  - Rules can only point at local models. No rule can reach OpenRouter or a rental.
  - **Review:** check exact names against **all** models, including rentals that are not loaded. Otherwise a `*` rule would answer
    for a rental model that is refused today.
  - **Review:** the existing in-use check covers only requests running at that moment. It must also respect models reserved
    through `X-RulZ-Mode` and models held by a practice run. Add this as a separate option, so Compare keeps its behaviour.
  - **Review:** counting tokens never loads a model through a rule.
  - Requests that change or unload a model do not follow rules. They must only act on the model they name.
- **What to expect:** with **Unload the previous model** on, which is the default, switching between two names reloads a model each
  time and an idle main model is still unloaded. The card says so. Two models that don't fit together get today's 409.
- **To confirm on the PC:** embedding models probably need `--embeddings` in their extra arguments.
- **Saved data:** `apiServer.modelMap` in settings. A bad row is dropped by itself and must never reset the port or API key.
- **Tests:** the matching order; paid models never reached; a reserved model stays loaded; an unloaded rental still gets 409; a
  damaged row.
- **On the PC (GPU, ask first):** Claude Code with a large and a small model; an embedding request; a rule fired during a long reply.
- **Done when:** mapped names reach their model, and exact names behave exactly as before.

### Step 6. Feature 8: benchmark several models

- **What you get:** tick up to eight local models, press Start once, and get one table: best speed per kind of text, prompt speed,
  time to first token, peak VRAM, context and load time. No quality column, because this benchmark does not measure it.
- **Design:**
  - A queue of ordinary runs tied by a series id, so existing results and the VRAM estimate keep working. Each model starts from
    its own saved load settings, and settings it cannot use are left out and listed.
  - All requests are checked before anything is unloaded. The model lock is held for the whole queue. Stop ends all of it, and one
    failed model does not stop the rest.
  - **Review:** chat, the busy check, the reload bar and the Stop button all look for a run in progress, and between two models there
    is none. They all need to use one shared "benchmark active" check.
  - **Run the models that did not finish** works while the app stays open. **Review:** the table takes the newest run of each model.
- **Saved data:** an optional `series` on a run, which `cleanBenchRun` must copy. Each model uses one of the 100 saved runs.
- **Tests:** lock taken and released once, also after a stop or failure; stop during the first model never starts the second; single
  benchmarks unchanged.
- **On the PC (GPU, ask first):** three models with one varied setting, then stop during the second and check VRAM returns to normal.
- **Done when:** one Start fills the table, survives a failing model and stops cleanly.

### Step 8. Feature 2: notifications

- **What you get:** a Windows notification when a long job finishes or fails while the app is not the active window. Clicking it
  opens the right page. On by default, with a switch in Settings.
- **Jobs:** dataset writing and judging, RE practice runs, both benchmarks, Compare and Writing judging, quantize, downloads (one
  message when the queue is empty) and llama.cpp builds.
- **Design:**
  - One small `main/notify.ts` decides whether to show. It stays quiet when the window is active, when you stopped the job
    yourself, while quitting, and in background test runs.
  - Messages contain the job, model or run name and counts, never prompts or replies.
  - A benchmark queue gives one notification, not one per model.
  - **Review:** a cancelled llama.cpp build ends with no build record, so the update status needs an explicit "cancelled" mark.
    Without it, cancelling would announce a failure.
- **Saved data:** one setting, `notifyWhenDone`.
- **Tests:** each quiet case; two downloads give one message; a cancelled build gives none.
- **On the PC:** the installed app, minimized and in the tray, once per job type. Notifications may not appear in development runs.
- **Done when:** each job gives exactly one notification at its own end and the click lands on the right page.

### Step 9. Feature 9: project folders

- **What you get:** **Project settings** on a chat folder: instructions, a preset, document folders and a preferred model. A **+** on
  the folder starts a chat with them. Folders can also be renamed, which is not possible today.
- **Design:**
  - Settings are copied into a new chat, as presets are. Instructions go after the normal system prompt. Sampling comes from the
    preset.
  - Moving a chat into a folder never rewrites it. A message offers **Apply project settings**, which changes settings and never
    messages.
  - If another model is loaded, the chat offers **Load** for the preferred one. It never switches or connects to OpenRouter by
    itself.
  - Rename saves the new name before removing the old one, so a failure halfway loses no chat.
  - **Review:** `followed` always holds the plain model defaults, and project instructions are added once on top. Otherwise an empty
    chat doubles its instructions or stops following model changes.
  - Also carries document folders over in a chat handoff, which is missed today.
- **Saved data:** a new `folder-settings.json`. `folders.json` keeps its format, so older versions still read it. A file that cannot
  be read is never overwritten.
- **Tests:** new, moved and handed-off chats; two model switches on an empty chat; rename with a failed save; missing model or
  preset; odd folder names.
- **On the PC:** the whole flow in both themes, with nothing, the preferred model and another model loaded.
- **Done when:** new chats carry the settings, and no existing chat is rewritten or lost.

### Steps 10 and 11. Feature 5: previews in chat

**5A, Mermaid diagrams**

- **What you get:** **Draw** on a finished Mermaid block shows the diagram in place, and **Code** switches back. A bad or slow diagram
  shows an error above the code.
- **Design:** Mermaid runs in a worker in its strictest mode and is stopped after 5 seconds. The result is shown as an image, which
  cannot run scripts. The app's content security policy stays as it is. No button while the reply is still being written.
- **Review:** SVG blocks move to 5B. A test SVG of about 1,600 characters froze the page for more than 15 seconds and passed every
  limit in the first design. In its own window, a frozen drawing can simply be closed.
- **New dependency:** `mermaid`, about 3 MB, loaded on first use.

**5B, a separate window for HTML and SVG**

- **What you get:** **Open preview** on HTML and SVG blocks opens the page or drawing in its own window, offline. A note says when the
  page wanted files from the internet.
- **Isolation, all of it required:**
  - its own window, process and in-memory session, sandboxed, with no preload and no access to app, files or Node;
  - its own address type and a policy that allows only the page's own inline code;
  - every network request refused, plus a dead proxy that also covers this PC, because the app's API server is local;
  - **Review:** name lookups blocked for the whole app (`host-resolver-rules`). The first design still let a page send text out inside
    a lookup, which the reviewer reproduced. No use of Electron's own networking was found in the main process, but check voice, web
    tools and downloads once with it on;
  - no permissions, pop-ups, downloads, outside links, WebGL or WebGPU;
  - app messages never go to this window, and calls from it are refused;
  - closed when it hangs, uses more than 1.5 GB, or when the app closes or hides to the tray.
- **Left over:** a page can use a lot of CPU until its window is closed, and a flaw in Chromium's own sandbox would get past all of
  this. Keep Electron up to date.
- **Tests:** the exact policy text; request rules; no preload; app messages skip the window. A deliberately hostile page checks
  network, name lookups, this PC's addresses, storage and pop-ups.
- **On the PC:** the hostile page again on Windows, where names are looked up differently, with the API server on; an endless loop;
  quitting with a preview open.
- **Done when:** the hostile page reaches nothing, two reviews are done and the PC checks pass. If the lookup check fails on
  Windows, 5B does not ship.

## 4. Checks for every step

- `npm test` and `npm run typecheck` pass, with new tests as listed.
- Every diff is read and the tests rerun before merging. An agent's report is not proof.
- Screens follow the RulZ AI Tools design guide, using its token and component names.
- Old saved files are opened in a test wherever a format changes.
- The README, the wiki's LLM Suite pages and the version are updated in the same pull request, as `.claude/ship.json` says.
- Nothing runs on a GPU without the owner's yes for that job.
- A cloud session has no Windows and no GPU, so the "On the PC" checks stay open until they are done there, and each pull request
  lists them.
- Level 3 steps built in the cloud get reviews from Claude only. A Codex review on the PC is suggested for steps 2, 3, 5, 7 and 11.

## 5. Stop points

- **After step 4** the everyday chat improvements are in, and the rest can be reordered.
- **Before step 11** decide again whether HTML previews are worth the risk. 5A works without it.
