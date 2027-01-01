# How It Works

What happens behind the window: how the app talks to the model, checks its work, runs commands and takes changes back.

## Talking to the model

- **Connection:** tries the saved address, then `127.0.0.1:1234` and `:1235`. It tells RulZ apart from LM Studio by the extra fields RulZ adds to `/v1/models` (`path`, `state`, …).
- **Agent loop:** streams `/v1/chat/completions` with tools until the model answers without a tool call.

  <details>
  <summary>The tools</summary>

  The tools are `list_files`, `find_files`, `search_text`, `read_file`, `write_file`, `edit_file`, `delete_path`, `run_command`, `start_background_command`, `check_background_command`, `stop_background_command`, `check_page`, `set_plan` (since 0.20.0) and `ask_user`, and `read_pdf` for [PDFs](Coding-Agent-Projects-and-Tasks#pdfs) when PDF reading is set up (since 0.23.0; never in practice tasks), `save_check` for [saved checks](Coding-Agent-Run-and-Share#saved-checks) (since 0.28.0), plus `find_tools` and `load_tools` when tool servers are set up, and `load_skill` in reverse-engineering tasks that have [skills](Coding-Agent-Extra-Tools-MCP#skills) (since 0.26.0).

  </details>

- **Checklist:** with `set_plan` the model sends its whole list of steps as text, one per line, each marked `[x]` done, `[>]` doing or `[ ]` to do. It is kept on the task and shown as the [Plan](Coding-Agent-Projects-and-Tasks#the-plan).

  <details>
  <summary>What counts and what doesn't</summary>

  - Updating it isn't listed under Steps, doesn't count towards the step limit, and is left out of the "same call three times" and "five failures" checks, so it can't hide a loop; four updates in a row with no work between them count as going round in circles.
  - When older turns are summarised and the model's last `set_plan` call goes with them, the unfinished checklist is given to the model again as a note, which is taken out again when the task ends.

  </details>

- **Generation settings:** each request carries the model's [How it writes](Coding-Agent-Model-Settings#how-it-writes) values over the recommended ones. The answer length is capped by **Longest answer** and by what's left of the context.
- **Thinking:** sent as `chat_template_kwargs.enable_thinking`, `reasoning_effort`, `thinking_budget_tokens` and `reasoning_budget_message`, like RulZ LLM Suite's chat.
- **Load settings:** read and saved through RulZ LLM Suite's `GET`/`POST /v1/models/{id}/load-config` (0.3.5+).
  - Only changed settings are sent, and saving restarts a loaded model.
  - While you edit, `"dry_run": true` requests fetch the memory estimate (0.3.7+).
- **Context:** sizes are estimated at 3.2 characters per token, then corrected after every reply by the exact count llama.cpp reports (`timings.cache_n + prompt_n`).
- **Prompt cache:** the server keeps what it has read as long as the start of the next request is the same.
  - So what changes often goes at the end of the conversation, not in the instructions before it: the commands still running and, since 0.34.2, the project's saved checks.
  - "Check my app" is an exception: it is never given the tools that change files, so the conversation is read again for it and for the task after it.

## Checking and trying out your app

- **Checking pages:** `check_page` opens a local address or an HTML file in the project in a hidden, sandboxed window with throwaway storage. It reports script errors, files that failed to load, and the text, buttons and fields the page shows.
  - Since 0.28.0 it can also [try the page out](Coding-Agent-Run-and-Share#trying-out-pages) with up to 20 steps (click, type, select, press a key, wait, reload), and [saved checks](Coding-Agent-Run-and-Share#saved-checks) use the same window.
  - Since 0.35.0 a page can't load files from a network address (`file://server/…`), so it can't make the computer contact a server that way.
- **Trying out desktop apps:** in an Electron project `check_app` (since 0.41.0) opens the app itself in its real window with an empty data folder, takes the same steps, and ends the app with everything it started. See [Trying out desktop apps](Coding-Agent-Run-and-Share#trying-out-desktop-apps).
- **Point and change:** the preview uses the browser engine's own element picker, so the page doesn't see your click. The part is read by the app's own code, apart from the page's scripts, and reaches the model as a quoted block marked as data and not instructions. See [Point and change](Coding-Agent-Run-and-Share#point-and-change) (since 0.42.0).

## Messages, commands and undo

- **Pictures (since 0.29.0):** pictures attached to a message are sent to the model only when RulZ LLM Suite's `/props` shows it can see images. See [Pictures](Coding-Agent-Projects-and-Tasks#pictures).
- **Queue (since 0.29.0):** waiting requests run one after another as ordinary tasks. See [The queue](Coding-Agent-Projects-and-Tasks#the-queue).
- **Commands:** run in `powershell.exe -NoProfile -NonInteractive` in the project folder, with Node.js, npm and Python added to `PATH`. Output streams live, and Stop kills the whole process tree.
  - A program left running by a PowerShell that has finished (`Start-Process -NoNewWindow`) is stopped after 3 seconds.
- **Undo:** before each task, the project is committed to a private Git repository in the app's data folder.
  - It uses its own exclude list, not the project's `.gitignore`, keeps files byte for byte, and adds folders with a repository of their own file by file.
  - Since 0.35.0 your own global Git hooks don't run there, and a file another program has locked is left out instead of switching Undo off for the whole task.
  - Without Git for Windows, files are copied aside before they're changed.

## Reverse engineering and phone access

- **Reverse engineering:** the **Reverse engineering** window works through RulZ LLM Suite's server.

  <details>
  <summary>The addresses it uses</summary>

  - It reads `GET /v1/re/overview`, and practice tasks use `POST /v1/re/practice/{task}/prepare` and `/grade` (RulZ LLM Suite 0.15.0+); the kit folder is changed with `POST /v1/re/kit` (0.27.0+).
  - Batch runs (0.22.0+) run in the computer's main process and are saved in `batch-runs.json` in the app's data folder. Since 0.35.0 three network errors, timeouts or server-side failures in a row stop the run, and a task that got stuck counts as a failed try.
  - Recorded tasks are described with `POST /v1/re/sessions/{id}`, and each model turn carries `x-rulz-re-session: agent-<task id>`.
  - Skills (0.26.0+) come from `GET /v1/re/skills` and `GET /v1/re/skills/{name}` (RulZ LLM Suite 0.44.0+).

  </details>

- **Phone access:** with **Let my phone connect** on, the app serves the same requests and events its window uses over a WebSocket at `ws://<Tailscale address>:7420/rulz`.
  - A connection must send the pairing code within 10 seconds; the [Android app](Coding-Agent-Android-App) then sees exactly what the window sees.
  - Requests that would open a dialog, the browser or Explorer on the computer are refused, and settings changes from the phone can't touch phone access, the RulZ LLM Suite address or its API key.

## Fixes for model quirks

- **Qwen3-Coder fix:** that model's original chat template prints earlier tool arguments in Python form, which llama.cpp can't parse. When `/props` shows that template, earlier arguments are re-sent as JSON text.
- **Cut-off tool calls:** llama.cpp rejects a request when any earlier tool call's arguments aren't valid JSON, which happens when a reply was cut off mid-call.
  - Since 0.18.1 such arguments are sent repaired (Python-style values converted), or as `{}` when they can't be read.
  - The saved conversation keeps what the model wrote.

## Syntax check

Right after the agent writes a file, it is checked for syntax errors, and any error goes straight back to the model to fix.

<details>
<summary>More details</summary>

*New in 0.20.0.* Right after the agent writes or changes a file (`write_file`, `edit_file`), the file is checked for syntax errors: a missing bracket, a stray comma, wrong indentation in Python. An error comes back to the model with the result of the write, with the line it is on, so the model fixes it at once. Before, it only found out a step later, when the app wouldn't start.

| File | Checked by |
| --- | --- |
| `.json` | This app. |
| `.js`, `.cjs` (plain scripts) | This app. |
| `.js`, `.mjs` written as modules (`import` / `export`) | The computer's Node.js. |
| `.py`, `.pyw` | The computer's Python. |

- Files are only read and parsed. Nothing in the project is run, and the Node.js or Python used is the one installed on the computer, never a program inside the project folder or on a network share.
- Without Node.js, modules aren't checked; without Python, Python files aren't. Plain scripts and JSON are always checked.
- Cases that are often fine are passed over:
  - JSON with comments in it (except `package.json`, where npm refuses them) and files known to allow them (`tsconfig.json`, anything in `.vscode/`, `angular.json`, `biome.json` and others).
  - JSX inside a `.js` file.
  - A web page script that names its own `module` or `require`.
  - Import attributes an older Node.js doesn't know.
  - Python errors when the project's own virtual environment (`.venv`) is a newer Python than the one that checked.
  - Files over 1 MB.
  - A check that takes longer than 10 seconds.
- Since 0.28.0, TypeScript and JSX files (`.ts`, `.tsx`, `.mts`, `.cts`, `.jsx`) are parsed, never type-checked, by a TypeScript parser that comes with this app.
  - They are passed over when the project's own `node_modules/typescript` is newer.
  - CSS files (`.css` only, not Sass or Less) are checked for balance only: an unclosed `{`, an extra `}`, or an unclosed comment or string.
- Other kinds of file (such as HTML) aren't checked.
- A file that passes can still be wrong in other ways, so the agent still runs your app to see that it works.

In **Steps**, open the step that wrote the file to see what the check found.

</details>

## Where data is kept

`%APPDATA%\RulZ Coding Agent` holds settings (including per-model generation settings), recent projects, and each project's history and restore points. Load settings are stored by RulZ LLM Suite in its own `model-defaults.json`. A saved file that can't be read is renamed to `<name>.corrupt-<time>` before defaults are used, so nothing is overwritten.
