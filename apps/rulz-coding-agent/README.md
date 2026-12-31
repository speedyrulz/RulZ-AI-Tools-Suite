# RulZ Coding Agent

A Windows desktop app that builds software from plain English. Describe an app ("make a video upscaler with a
drag-and-drop window") and a local AI model creates the files, installs what is needed, runs it, reads the errors
and fixes them, asking for your OK before risky steps.

Everything runs on your computer unless you choose otherwise. The model is served by
[RulZ LLM Suite](https://github.com/speedyrulz/RulZ-AI-Tools-Suite/tree/main/apps/rulz-llm-suite); this app is the "hands" that edit files and run
commands. It has no accounts of its own. A model on a rented computer or on OpenRouter is used only when you pick one
(see below), and then your messages and files go there.

**Documentation:** setup, guides and troubleshooting are in the [wiki](https://github.com/speedyrulz/RulZ-AI-Tools-Suite/wiki/Coding-Agent).

## Screenshots

| Dark | Light |
| --- | --- |
| ![Conversation, Steps and Files changed (dark)](docs/screenshots/conversation-dark.png) | ![Conversation, Steps and Files changed (light)](docs/screenshots/conversation-light.png) |

The light look is one click away: use the sun/moon button in the top bar (or **Settings > Look**).

![First-run wizard](docs/screenshots/first-run-wizard.png)

![Approval prompt before a command](docs/screenshots/approval.png)

![Run my app panel](docs/screenshots/run-my-app.png)

![A changed file as a diff](docs/screenshots/file-diff.png)

## Getting started

1. In **RulZ LLM Suite**, open the **Developer** page and click **Start server**. If LM Studio is also running it
   uses port 1234, so give RulZ port **1235**. This app finds either.
2. Install and start RulZ Coding Agent (the installer from the
   [Releases](https://github.com/speedyrulz/RulZ-AI-Tools-Suite/releases) page, or `install.bat` then `run.bat`, which need
   [Node.js](https://nodejs.org) 22.12 or newer).
3. The first-run wizard finds the server, lets you pick a model (Qwen3-Coder works best), explains approvals and
   creates your first project.
4. Type what you want and press **Enter**.

## What you see

- **Conversation** on the left: what you asked and what the agent says, in plain words. **Stop** (or `Esc`) stops it
  at any moment, even mid-command.

  <details>
  <summary>Notes and message buttons</summary>

  - While it works you can type a note: `Enter` (**Add note**) hands it over before the agent's next step,
    `Ctrl+Enter` (**Now**) cuts its current reply short so the note applies at once (running commands are never
    cut).
  - Hover a message to **Copy** it, **Edit** or **Run again** your latest request (its file changes are undone
    first), or **Delete** a request or a reply.
  - **Remember this** on one of your own messages opens **Notes** with its text added at the end, for you to trim and
    save.
  - Text you typed but didn't send stays with its project when another one is opened, until the app closes (0.35.0).
  - If a question comes while you are typing, the first `Enter` only tells you to read it; a second `Enter` sends your
    text as the answer (0.35.0).

  </details>

- **Steps** on the right: each thing the agent does ("Installing the pieces your app needs") with a status icon.
  Click a step to see the exact command and its output.
- **Plan**, above the steps: for a task that takes more than a few steps, the agent writes itself a short checklist
  in plain words and ticks it off as it goes ("2 of 5 done"), so you can see what is left. Small tasks have none.
  A step still marked as started when the task ends was never ticked off by the agent.
- **Files changed**: every file the task created, changed or deleted. Click one to see what changed.
- **Run my app** starts the project, with its output in a panel and **Preview** and **Open in browser** buttons for web
  servers. When the app crashes or prints an error, **Fix this** stops it and hands the error to the agent to find and fix.

  <details>
  <summary>How it starts your app</summary>

  - It runs `npm start` / `npm run dev` (after `npm install` when `node_modules` is missing), or `main.py`,
    `app.py`, `gui.py` or `run.py` with the project's `.venv` when it has one, or opens `index.html`,
    `public/index.html` or `src/index.html` in the preview window.
  - If it can't tell how, **Ask the AI to work it out** finds the command and remembers it, or **I know the
    command** lets you type it; **Show details → Reset how to run** forgets the saved command.
  - A command the agent would refuse is never started, whoever wrote it. A command the AI worked out is also turned
    down when it hides what it runs, and a page it names (`open:`) must be an `.html` file in the project.

  </details>

- **Point and change**: press **Point**, click a part of your page and type what to change.
- **Preview window**: your web pages open in a window of the app. **Fix this** hands the page's errors to the agent.

<details>
<summary>More about pointing and the preview</summary>

- **Point and change**: press **Point** in the panel, click a part of your page in the preview, and type what to change
  ("make this bigger"). Up to 4 parts go with one message, an answer or a request in the queue. The model gets each
  part's text, HTML and place in the page, marked as data and not instructions, and a small picture when it can see
  pictures.

  What is in the page's fields isn't sent: no picture is taken with a filled-in field in or right next to the part. The
  page itself doesn't get the click (on a touch screen a double tap may still press it). Not on the phone.
- **Preview window**: your web pages open in a window of the app, with **Open in browser** one click away. The panel
  lists the page's errors and missing files, and **Fix this** hands them to the agent. After a task that changed files,
  a page of your project is loaded again.

  The page can't read files outside the project folder, or files that may hold keys or passwords, and links to other
  sites open in your browser. A page that reads its own `.json`, `.csv` or `.txt` file is refused there, because that
  also fails when you double-click the page; the panel says so. A phone's **Run my app** opens a page in the computer's
  browser instead.

</details>

- **Undo last task** puts the project back exactly as it was before the last task (press again to go further back).
  A task that changed nothing, such as **Check my app**, is passed over (this needs Git for Windows; the phone's Undo
  still takes the very last task).
  Without [Git for Windows](https://git-scm.com), what the agent's commands change can't be undone.
- **Bring it back** returns what the newest Undo removed, and **History** can go back to before any of the latest 60 tasks.

<details>
<summary>Bring it back and History</summary>

- **Bring it back**, on the newest Undo notice, returns what that Undo removed: the files, the saved checks and the
  Second look reports. Several undos come back one at a time, newest first, also after a restart. If you changed files
  since, or something is in the way, it names them and changes nothing.

  It is gone once a new task that can change files starts, and after **Run again**. An undo that failed halfway and was
  finished later has no way back. It needs Git for Windows and is only in this window, not on the phone.
- **History** lists the project's latest 60 tasks, newest first, with when it ran and how many files it changed.
  **Go back to before this** on any task puts the project back to how it was then, undoing that task and every
  later one in a single step (after a confirmation that lists them).

</details>

- **Check my app** runs your app, tries it out and tells you in plain words what works and what is broken, without
  changing any file (the agent isn't even given the tools that write or delete files,
  nor your tool servers). Edit its request to say what to look at, and it stays a check.

  <details>
  <summary>What it tries, and what it can't see</summary>

  - For websites it opens the pages and tries the main features (add, click, fill in, reload to see what was saved);
    for desktop apps made with Electron it does the same in the app's own window. Other apps with a window (tkinter
    and the like) it starts and reads their output for errors, but it can't click buttons in them.
  - Commands ask first, as usual.
  - When it finds problems, the conversation shows **Fix these**, which starts a normal task that fixes them.
  - If something did change while it ran (a command can), a warning names the files and **Undo last task** puts them
    back.
  - Changes in folders the restore point skips (such as `dist/`, caches and very large files) are not seen or
    undone, and without Git for Windows (a copy restore point) changes made by commands are not seen at all, which
    the check then says.
  - Commands it started in the background are stopped when it ends.

  </details>

- **Saved checks** ("Keep what works working"): once the agent gets a feature of a web app working, it saves a short
  check for it: a page (a local address or an HTML file in the project), a few steps (type, click, ...) and texts
  that must then be on the page, with no errors.

  <details>
  <summary>How saved checks run</summary>

  - It is saved only if it passes right away.
  - After every later coding task that changes files, the app runs the project's checks itself (one at a time, two
    minutes at most for all of them) and posts one notice: "3 of 4 saved checks still work.", with a line for each
    broken one in plain words and for each that could not run (the app could not start, time ran out).
  - **Fix these** starts a task to fix the broken ones; **This changed on purpose** retires them when you asked for
    the change.
  - **Checks** in the top bar lists the checks with their last result; **Run now**, **Run all now** and **Delete**
    are there (not during a task, and not from the phone).
  - For pages of a server, the app uses **Run my app** when it is running (and leaves it running), otherwise it
    starts the app with the Run my app command and stops it again afterwards.
  - Undo of a task also undoes the checks it saved or retired.
  - At most 20 checks per project; checks are kept in the app's data, not in the project.

  </details>

- **Share my app** packages the project into one file to give to other people: a single `.exe` for Electron
  apps (electron-builder, portable) and Python apps (PyInstaller, one file), or a `.zip` for websites. When it's
  done, the conversation names the file with a **Show in folder** button. Commands ask first, as usual.
- **Save to GitHub** backs the project up to a private repository in your GitHub account. See
  [Save to GitHub](#save-to-github) below.
- **Notes** ("Things to always remember") are per-project notes, such as "use blue, not purple", sent with every
  request so they survive long conversations and summaries.
- **Memory** under the message box shows how full the model's context is ("23% of 100K"), using the exact token
  counts RulZ reports after each reply. When the model is loaded with 16K or less, the agent says once that bigger
  projects need a larger context length in RulZ.
- **Drafts** next to Memory: when the model drafts tokens ahead (a draft model or built-in MTP layers), the share of
  drafted tokens it accepted and about how much time that saved in the task.
- **Thinking**: with a model that reasons before it answers (Qwen3, gpt-oss, DeepSeek-R1 and the like), each reply
  gets a **Thinking…** box above it that fills in live as the model reasons and folds away once it starts answering.

  <details>
  <summary>More about the Thinking box</summary>

  - Click it to open or close it again, now or later, to see why the agent did what it did.
  - Turn on **Keep thinking open after the answer** in Settings to leave it open instead (you can still fold it by
    hand).
  - Thinking written inline as `<think>…</think>` goes in the same box.
  - It's shown only; it is never sent back to the model.

  </details>

- **Just ask** answers without changing anything, and **Plan first** writes a plan you can edit.
- **Second look** makes the model read its own changes again.
- **Tell me when you need me** shows a Windows notification, and **Extra tools** uses the tool servers of RulZ LLM Suite.

<details>
<summary>Just ask, Plan first, Second look, notifications and extra tools</summary>

- **Just ask** and **Plan first**: the picker beside the paperclip says what a message is for. **Just ask** reads your
  project and answers, and changes and runs nothing. **Plan first** reads your project, asks you up to three questions and
  writes a plan; **Review plan** opens it in a box you can edit, and **Build this** builds it. Both can only read files, so
  they need no restore point and **Undo last task** passes over them. **Build** works as always.
- **Second look**: under a finished task that changed files, one press makes the model read what it changed again, in a
  fresh request without the conversation. The report says what was done, what is missing and likely bugs, and names the
  files it left out (`.env` and other private files are never sent). It only reads and can be wrong; **Fix these** starts a
  normal task that checks each point first.
- **Tell me when you need me** (in Settings, on by default): when the agent needs your OK, has a question, is stuck or
  is done while you are in another window, Windows shows a notification and the taskbar button flashes. A queue, batch
  run or practice run tells you once, at its end or when a problem stops it, not after every task; what you stopped
  yourself says nothing.

  The notification names the project and never shows code or commands; clicking it only brings the window up. Windows
  shows notifications for the installed app; started with `run.bat`, you may only see the flashing button.
- **Extra tools**: tool servers you set up in RulZ LLM Suite (its MCP page, saved in its `mcp.json`), such as
  [REA](https://www.npmjs.com/package/rea-agents) for reverse engineering, work here too with nothing to set up
  twice. Settings lists them and can start them; otherwise they start the first time the agent needs one. Ask for
  them by name ("use REA to study the app in C:\Apps\Viewer").

</details>

- **PDFs** (0.23.0): attach up to 10 PDFs (50 MB each) to a message with the paperclip or by dropping them on the
  message box; the agent reads them with its `read_pdf` tool, a few pages at a time, and can search them. It also
  reads PDFs that are in the project. Text only: scanned pages have none.

  <details>
  <summary>More about PDFs</summary>

  - Attached PDFs are copied to the app's data folder and go when their message is deleted.
  - Practice tasks don't get the tool.

  </details>

- **Pictures**: the same paperclip (or a drop) also takes up to 4 PNG, JPEG or WebP pictures per message, 10 MB
  each. Since 0.37.0 the phone can send them too (a phone's picture must also be named like one). Pictures are only
  accepted when the model in use can see images; otherwise the message is refused with a sentence saying so and
  nothing is sent.

  <details>
  <summary>How pictures are handled</summary>

  - A picture is checked by its first bytes, not its name, scaled down to at most 1,536 pixels on its long side and
    written anew (so camera and place data are not kept); a WebP is stored as a PNG or JPEG.
  - The model sees the pictures of the task you send them with.
  - The app reads whether the model can see images (a vision projector, `mmproj`, loaded in RulZ LLM Suite) from the
    Suite's `/props`.
  - In later tasks a picture is replaced by a line of text.
  - Each picture counts as about 1,000 tokens of the memory.
  - The picture files live in the app's data folder (`attachments/<project>/<id>/`), never in the conversation or
    the project file; they are deleted with the request (delete, Run again, or when older history is folded into a
    summary), and unused ones are swept a day after the project opens.

  </details>

- **Settings per mode** (0.23.0, RulZ LLM Suite 0.35.0): coding tasks use the model's **Coding** settings from RulZ
  LLM Suite, and reverse-engineering, practice and batch tasks its **Reverse engineering** settings: sampling,
  system prompt and load settings.

  <details>
  <summary>Which settings win</summary>

  - Coding sampling set in this app's Model settings wins over the Suite's; for reverse engineering the Suite's is
    used as it is.
  - When the loaded model has other load settings, a bar offers to reload it (**Keep as is** hides it); nothing
    reloads by itself.
  - **Settings for** in Model settings edits each mode's load settings.

  </details>

- **Models on a rented computer** (vast.ai, from RulZ LLM Suite) are marked **on a rental** and only used when you choose
  one; every other request says it must not be answered there. Your messages, attached PDFs, the files the agent reads
  and what its tools return go to that computer. A batch run there asks first, for every run.
- **OpenRouter models** (0.24.0, from RulZ LLM Suite 0.36.0, only those ticked **Allow other apps** there) are
  marked **OpenRouter, Free** or **Paid** and only used when you choose one; your code and messages go to
  OpenRouter.

  <details>
  <summary>Cost and limits</summary>

  - A task shows what it cost.
  - When the Suite's daily limit, the key or the credits refuse a request, the task ends with that sentence and a
    batch run stops with the rest kept for later.
  - A batch run asks first, for every run.
  - The context limit is set on the Suite's OpenRouter page.

  </details>

- **Settings → Record tasks for reverse-engineering training** (off by default): RulZ LLM Suite records each task as
  a reverse-engineering session, exactly as the model saw it. Needs RulZ LLM Suite 0.13.0 or later; older versions
  ignore it.

  <details>
  <summary>What is recorded</summary>

  - The sessions show on the Suite's Reverse Engineering page, labelled RulZ Coding Agent, where you grade them and
    export the good ones as `train.jsonl` for fine-tuning.
  - Each model turn carries an `x-rulz-re-session: agent-<task id>` header, and the task's title, project folder and
    request are sent once to `POST /v1/re/sessions/{id}`.

  </details>

- **Reverse engineering** (top bar, and a card on a new project's first screen): the tasks RulZ LLM Suite's Reverse
  Engineering page offers, run by the agent in the open project. Needs RulZ LLM Suite 0.15.0 or later. These tasks
  are recorded in the Suite by default (**Record for training**), even when the setting above is off.

  <details>
  <summary>Tasks, practice and skills</summary>

  - **Start a task** analyses a program or folder with the Suite's question templates (Overview, License check,
    Network, …) or **clones** it: specific pieces (file format, protocol, algorithm, …) or the whole program, as new
    code in the language you pick, written into the project.
  - **Practice** lists the training kit's tasks with how often the model you use tried, solved and failed each (all
    models together before RulZ LLM Suite 0.34.0); **Start** has the Suite copy the task's program into a fresh work
    folder, and when the agent finishes, its `ANSWER:` line is checked and the result shows in the chat.
  - **Done** lists every RE session the Suite knows (its own chats and other apps' tasks) with its grade.
  - With **Record for training** on, practice tasks are graded in the Suite automatically.
  - **Batch runs** of practice tasks: since 0.35.0, three tasks in a row that fail with a network error, a timeout or
    a server-side failure stop the run, and they count as not tried.
  - When the Suite says that one task can't be prepared, only that task fails and the run goes on. A task that got
    stuck counts as a failed try (0.35.0).
  - **Skills**: RulZ LLM Suite 0.44.0 and later has written methods for kinds of RE work (22 bundled REAP skills
    plus the ones in your own skills folder).
  - A task with skills gets them listed in its system prompt and a `load_skill` tool that returns one skill's text;
    it never asks for approval, since it only returns text.
  - Analyse and clone tasks get skills when the Suite's **Offer skills to the model** is on.
  - Practice tasks and batch runs are measured, so they get skills only when you turn the **Skills** switch on
    (default off, so results stay comparable with earlier runs); a run with skills shows a "skills" badge on the
    scoreboard, and one that asks for skills the Suite cannot give is refused instead of running without them.
  - Whether a task has skills is decided when it starts and kept, also when it is run again.
  - With an older Suite the switch is off and says to update.

  </details>

- **Switch models from the top bar**: click the model name to pick another model (not during a task). **Settings →
  Model settings** has two parts, how the model writes and how it loads. Load settings need RulZ LLM Suite 0.3.5 or
  later, and newer ones a newer version.

  <details>
  <summary>All model settings</summary>

  - **How it writes** sets temperature, top P, top K, repeat penalty, the longest answer and thinking (on/off,
    reasoning effort, thinking budget and its message), saved per model; empty boxes use the recommended values
    (Qwen's for Qwen3-Coder).
  - **How it loads** sets context length, GPU layers, expert offload for mixture-of-experts models (all experts, or
    those of the first N layers, kept in system RAM), flash attention, KV cache types, the GPU split (all, one GPU,
    one GPU filled first, or a slider per GPU), and draft-model (MTP) speed-up and tuning, with RulZ's memory
    estimate updating as you change them.
  - **Draft model** picks which draft to use: automatic, the MTP layers built into the model, or any draft file in
    RulZ's models folder (for example another quantization's `mtp-*.gguf`).
  - These are saved in RulZ LLM Suite as that model's load defaults, and a loaded model restarts with them.
  - The GPU split, draft tuning and estimate need 0.3.7 or later, **Fill GPU n first** needs 0.83.0 or later, the
    draft model choice needs 0.3.9 or later, and expert offload needs 0.14.0 or later.

  </details>

- **Settings → Instructions for every project** adds your own instructions to the agent's system prompt in all
  projects. **Show my built-in instructions** displays the fixed part they're added to (it holds the tool and
  safety rules, so it can't be replaced).

## Queue

Line up several requests for the open project and let the agent work through them, one after another, while you do
something else. Type a request and press **Add to queue** (beside **Send**; also while a task runs) instead of sending it.

The **Queue** list above the message box shows each request with its state (waiting, running, done, stopped, failed),
**Show** for the task a request started, and up, down and remove for requests that have not started.

- **Start queue** runs the waiting requests in order. Each one is an ordinary task, with its own restore point and
  **Undo last task**. Nothing is approved for you: at **Careful** and **Balanced** every command waits for your yes, a
  question waits for your answer and an "I'm stuck" pause waits for you, here or on the phone, so choose **Hands-off**
  if you'll be away. The conversation says so when the queue starts.
- After a task that finished, the next request starts at once. When something goes wrong, the queue pauses and says
  why.

  <details>
  <summary>When it pauses, and what Start again does</summary>

  - It **pauses** when a task was stopped, failed, ended because the model's replies kept getting cut off, or when
    the saved checks after it found something broken or could not run: later requests usually build on earlier ones,
    so have a look, then press **Start again** to go on with the next request (the one that failed is not run again;
    add it again if you want).
  - When the error was not the request's own (the connection or the server, the model could not be used, a rented
    computer or OpenRouter refused), the queue pauses too, but **Start again** runs that request again.
  - When the list is done (also when you pressed **Pause** during the last request), the conversation says "The
    queue is finished."

  </details>

- **Pause** pauses once the running task has finished; **Stop queue** stops it now and pauses. **Clear finished** takes
  the done, stopped and failed requests off the list.
- While the queue runs, also between two requests, everything that would start other work is refused with "The queue
  is running. Pause it first."

  <details>
  <summary>What is refused, and what still works</summary>

  - That covers typing a task, Undo, Redo, Delete, Run again, Fix this, Share my app, Check my app, Fix these, Run
    now in Checks, batch runs and opening another project.
  - Answering approvals and questions, notes, Stop and adding to the queue keep working.
  - A batch run and the queue never run together.
  - Settings stay open, but the model, the server address and the API key can only change once the queue is paused.

  </details>

- With a model on a rented computer or at OpenRouter, Start asks for your yes first (every time; the app checks it
  itself). Before each request, and again where the task picks its model, the model is checked: the queue pauses if the
  model went off this computer without that yes, or changed while it was off it.
- The computer is kept from going to sleep while the queue runs (Windows' "prevent app suspension"); the display may
  still turn off. Since 0.37.0 the same goes for any task, practice batch and coding practice run.
- Up to 30 requests of up to 4,000 characters, text only (no attachments). The list is saved with the project. If the
  app is closed while the queue runs, it opens paused ("The app was closed while the queue ran."), with the request that
  was running marked stopped; it never carries on by itself.
- **Known limit**: a task that ends by asking you something in its last message (rather than with the question tool)
  counts as done, and the queue goes on with the next request.

## Save to GitHub

**Save to GitHub** in the top bar backs the open project up to a **private** repository under your own GitHub account.
The app does every step itself; the model is never involved. It needs:

- [Git for Windows](https://git-scm.com), 2.32 or newer: the app runs it with none of your own git settings (no
  global or system config, an empty home folder for git, no hooks).
- The [GitHub CLI](https://cli.github.com) (`gh`), signed in once with `gh auth login` in a terminal.

Both are taken from the computer's PATH, never from the project folder.

How it works:

- **The first save** asks for the repository's name (the project folder's name, cleaned up) and makes a new private
  repository for it, with its wiki, issues and GitHub Actions turned off. If you already have a repository with that
  name, pick another: the app only ever saves into a repository it made itself.
- **Every save** shows what will be sent before anything leaves the computer: the repository (marked Private), how
  many files and how big, what is left out, and the description of the save ("Saved from RulZ Coding Agent" and the
  tasks since the last save). Nothing is sent until you press **Save to GitHub** there. When it's done, the
  conversation shows a link to the repository.
- **What is saved**: the project's files, following its own `.gitignore` files. Your own `.git` folder, if the
  project has one, is never read or changed: the app keeps its own copy of the history in its data folder.

  <details>
  <summary>Folders it won't save</summary>

  It saves one project folder: not a whole drive, your user folder, a folder that holds the app's own data, anything
  inside Windows or Program Files, or a folder with more than 20,000 files.

  </details>

- **Always left out**: installed packages, `.env` files, keys and certificates, password vaults, sign-in files and
  **databases, which are never saved**. If a `.gitignore` lets one of these back in (`!.env`), the save stops rather
  than sending it.

  <details>
  <summary>The full list</summary>

  - Files and folders: `node_modules/`, `.env`, `.env.*`, `*.env`, `.envrc`, `.dev.vars`, key and certificate files
    (`*.pem`, `*.key`, `*.p8`, `*.p12`, `*.pfx`, `*.jks`, `*.keystore`, `*.ppk`, `id_rsa*`, `id_ed25519*`,
    `id_ecdsa*`), password vaults (`*.kdbx`), `.npmrc`, `.netrc`, `.pypirc`, `.yarnrc.yml`, `.git-credentials`,
    `credentials` and `credentials.*`, `service-account*.json`, the folders `.aws/`, `.ssh/` and `.gnupg/`,
    Terraform state and `*.tfvars`, `.venv/`, `venv/`, `__pycache__/`, `.DS_Store`, `Thumbs.db` and
    `.github/workflows/` (workflows would run on GitHub on your Actions minutes).
  - Databases (`*.db`, `*.sqlite`, `*.sqlite3`): they often hold people's data and sign-ins.
  - Names are matched the way Windows reads them, so `.env.` or `.env ` (a trailing dot or space) counts as `.env`.
  - Folders that are git projects of their own are left out and named.

  </details>

- **What is checked**: every file that would be sent, up to the 50 MB limit, is read to its end, whatever its size.

  <details>
  <summary>How each kind of file is read</summary>

  - Text files (UTF-8 or UTF-16) are read line by line; in binary files the readable text inside them is checked.
  - Pictures, PDFs, archives, fonts, WebAssembly, sound and video are sent after that check (the dialog lists them);
    any other binary file stops the save.
  - The dialog says how many files were checked.

  </details>

- **Stops the save**: anything that looks like a password or key, and files the check can't vouch for. The dialog
  names the file and line and shows only the first 4 characters. Take the secret out (a `.env` file is never sent),
  or press **Leave this file out**.

  <details>
  <summary>What stops it</summary>

  - Files that stop it: files over 50 MB, folder and file links (symbolic links and junctions), a link that appears
    or a file that changes while the save is being checked, and binary files of a kind the check can't read.
  - Secrets it knows: private keys (also PGP), AWS, GitHub, GitLab, OpenAI, Anthropic, Slack, Google, Stripe,
    Hugging Face, npm, SendGrid, Twilio and Azure storage keys, Google service account keys, JSON web tokens, Slack
    and Discord webhook addresses, passwords in web addresses (`https://user:password@host`), and long random values
    given to names like `password`, `secret`, `token`, `api_key`, `secret_key`, `private_key`, `encryption_key` or
    `db_pass`.
  - A task title that looks like it holds a key is left out of the save's description (the dialog says so).
  - The **Leave this file out** list is kept in the app's data, not in the project, and holds at most 500 files and
    folders (leave out a whole folder instead).

  </details>

- **Limits of the check**: it looks for common kinds of keys, so it can't find every secret. Look over what you save.
  - Short or plain passwords (`hunter2`, `password = summer2024`) look like any other word and are not found. Long
    passwords made only of letters (`password = correcthorsebatterystaple`) are not found either.
  - Django's own generated key (`django-insecure-…`, in every new Django project) is not reported.
  - Some ways of writing a key are not found: `define('DB_PASSWORD', '…')`, an `Authorization: Bearer …` header, and
    `<add key="…" value="…">` in XML config files.
  - Hard links (a second name for the same file somewhere else on the disk) can't be told apart from ordinary files,
    so one inside the project is sent.
  - The app checks that no folder in the project is a link just before and just after it reads the files; a program
    that swaps a folder for a link in the few milliseconds between those checks is not caught.
  - A secret that was already saved to GitHub stays in the repository's history when you take it out later: change
    that password or key.
- **Safe by design**: the app never makes a repository public and never forces a push.

  <details>
  <summary>When a save stops, for your safety</summary>

  - Before every push it checks that the repository is still private, still the one it made (same id and name, not
    renamed or moved) and still yours; otherwise it stops.
  - If the repository on GitHub has changes the app didn't make, the save stops rather than overwriting them.
  - If the app's data folder was lost (a new PC), the next save carries on from what is on GitHub.
  - If a save was cut off and GitHub has anything other than the app's last save or the save it was sending, every
    save stops until you have sorted it out on GitHub.
  - If the project's saved repository details look damaged, the app asks for a repository name again instead of
    using them.

  </details>

- **This computer only**: the phone can't start a save or see this dialog, and nothing else (a task, the queue, a
  practice run, Undo, a check) runs while a save is going.

## Coding practice

**Coding practice** (the trophy button at the top of a project, or on the start page) measures how well the model in use
writes small web pages on its own, so you can compare models and their settings.

- **What it measures**: a built-in kit of 8 tasks.

  <details>
  <summary>The tasks, and how they are graded</summary>

  - Six **build** tasks (a counter, a to-do list, a temperature converter, a tip calculator, tabs, a sign-up form
    check) start from an empty folder; two **fix** tasks (a cart total, a filter that drops the last item) start
    from a small page with a bug.
  - Each task runs unattended for at most 15 minutes, and may only read and change files in its own folder and look
    at its own page (a file in that folder, never an address, not even one on this computer): practice tasks can't
    run commands or use tool servers (whatever your approval level), and skills stay off.
  - Before grading, anything the task started and **Run my app** are stopped; if they can't be, the task counts as
    could not grade.
  - The app then grades the folder itself, outside the project: it opens the page in a hidden window and clicks
    through the task's checks.
  - A task **works** or is **broken**; **could not grade** (the check window failed) and errors are shown but not
    counted.

  </details>

- **Scoreboard**: solved / tried for build and fix tasks and the average time per task, one line per model, settings
  (mode, sampling, reply length, context size, your instructions; skills and tool servers off; project memory is not
  part of it, as practice folders start empty) and kit version. Runs of different kit versions are never mixed.
  - A run that ended early shows as **stopped**, with why.
- **What stops a run**: **Stop after this task** or **Stop now**; the model, where it runs, the server address or
  its settings changing during the run; the model's settings not being readable within 30 seconds; three tasks in a
  row failing with a server or connection error; a rental or OpenRouter refusing the model; a task that does not
  stop within a minute of its time limit; the app closing.
- **Uses the GPU**: a run keeps the model busy the whole time, like a batch run. You choose all tasks, the build or
  fix tasks, or one task, and 1 to 3 tries per task. Models on a rental or OpenRouter need their switch on, for
  every run.

  <details>
  <summary>While a run goes</summary>

  - Nothing else (a task, the queue, a batch run, a GitHub save) runs while it goes, and while it goes the practice
    task can't be stopped, answered or changed from the project or the phone, and the settings the run depends on
    (server, model, its load settings and mode, sampling, reply length, instructions, approval and the like) can't
    be changed; the theme and phone access can. Stop the run in Coding practice first.
  - The app also stays on the server address the run started with: if RulZ LLM Suite stops answering there, tasks
    fail as server errors instead of moving to another address.

  </details>

- **Folders**: each task runs in a new folder, `coding-practice\<run>\<task>-<try>` in the app's data folder
  (`%APPDATA%\RulZ Coding Agent`), opened like a project but never added to your recent projects.

  <details>
  <summary>Opening them, and when they are deleted</summary>

  - **Open folder** shows it.
  - A practice page can load nothing but files in its folder, and since 0.37.1 runs no web workers, which got past
    that.
  - Your own project opens again when the run ends; if the app closes during a run, it opens again the next time the
    app starts.
  - Practice folders, with their Undo history, are deleted when the app starts 30 days after the run (also the data
    of an old run whose folder you deleted yourself); the scores stay.
  - Removing a run deletes its folders at once (not while one of them is the open project, or a project is being
    opened; while folders are being removed, opening or closing a project is refused).
  - Data that can't be deleted then (a locked file) is deleted at the next start.
  - If the note of which project to reopen can't be read, no run starts until you open your project yourself and
    delete `coding-return.json` in the app's data folder.

  </details>

- **From the phone**: the scoreboard and the runs, read only; runs start and stop on the computer.

## Phone access

Watch and control your projects from your Android phone with
[RulZ Coding Agent for Android](https://github.com/speedyrulz/RulZ-AI-Tools-Suite/tree/main/apps/rulz-coding-agent-android): give it tasks, answer
approvals, follow the steps and changed files, run your app and undo, while everything still runs here. The wiki's
[Android App](https://github.com/speedyrulz/RulZ-AI-Tools-Suite/wiki/Coding-Agent-Android-App) page describes it.

0. Install the app: on the RulZ AI Tools Suite launcher's home page press **Coding Agent for Android** (or open this
   app's page there), scan the QR code with the phone's camera, download the APK and open it. The code always points
   at the newest release.
1. Install [Tailscale](https://tailscale.com) on this computer and the phone, signed in to the same account.
2. **Settings > Phone access**: turn on **Let my phone connect**. The first time, Windows may ask whether RulZ Coding
   Agent may use your networks: allow it.
3. Scan the QR code with the phone's camera (or type the address, port and pairing code into the app).

Settings lists the phones connected now, and this window follows what the phone opens, closes or undoes. Settings
changed on the phone show here at once (0.35.0).

How the connection is protected:

- The app listens only on this computer's Tailscale address (port 7420), so only your own devices can reach it.
- Each connection needs the pairing code. 10 wrong codes lock a device out for 10 minutes (also when tried side by
  side).
- Web pages from other sites are turned away.
- A device can't hold more than 8 connections waiting for the code (16 in all).
- **Make a new code** disconnects every phone using the old one.

The phone can do what this window does, except change phone access, the RulZ LLM Suite address and API key, or open
dialogs, the browser or Explorer here. Also only in this window
([details](https://github.com/speedyrulz/RulZ-AI-Tools-Suite/wiki/Coding-Agent-Android-App#only-on-the-computer)):

- the **Checks** list and attaching pictures
- expert offload (MoE) and **Record tasks for reverse-engineering training**
- starting or stopping a **Coding practice** run
- **Save to GitHub**

**Browse from the phone** (0.30.0): the phone's **Browse** tab lists the open project's files and shows a file's
text, read-only. The pairing code is still the key to this computer: a paired phone can start tasks and run commands
here.

<details>
<summary>What can be browsed</summary>

- Only projects opened or created in this window at least once can be browsed (projects already in the recent list
  count); a folder opened only from the phone says to open it here once.
- A drive, your user folder, its Desktop, Documents, Downloads, Pictures, Music, Videos, OneDrive and AppData, and
  folders such as `.ssh` in it, are never browsable.
- Inside a project, sensitive names (`.env`, keys such as `*.pem` and `id_*`, key stores such as `*.jks`, `*.ppk`
  and `*.kdbx`, `*.tfvars` and other sign-in files, `.ssh`, `.aws`, `.git`, and names with secret, credential, token
  or password) are listed with a lock and never shown, installed folders such as `node_modules` aren't opened, and
  files over 1 MB or that aren't text aren't shown.
- Since this version the phone's view of a task's changes also only shows files that task changed, and never
  sensitive names.

</details>

The computer stays awake while a task runs. The phone can also ask for a picture of your app.

<details>
<summary>Keeping the computer awake, and pictures of your app</summary>

**Awake for the phone** (0.37.0): this computer doesn't go to sleep by itself while a task, a **Second look**, a
practice batch or a coding practice run is going, also while a task waits for your answer, however long that takes.

**Settings > Phone access > Stay awake while phone access is on** (off at first, and only changed here) keeps it awake
the whole time phone access is on, so the phone can always connect; that uses more power. The display may still turn
off.

Neither wakes a computer that is already asleep, nor stops a sleep you choose (the Start menu, the power button, closing
the lid).

**A picture of your app** (0.37.0): the phone can ask for a picture of the open project's web page, at a phone's width
(390 x 844) or a computer's (1280 x 800). The page is the one **Run my app** runs or opened, never one the phone names,
and the project must be one the phone may browse.

It is a fresh visit in the hidden window `check_page` uses: not signed in, first screen only. A plain HTML page can only
show files that are really inside the project and have no sensitive name, and runs no web workers there; a running app's
page shows whatever the app itself serves.

A picture may be taken while a task runs, but the agent's own page checks go first: a picture is refused, or dropped,
when one is running or starts. Not during coding practice.

</details>

## Approvals

| Level | Asks before |
| --- | --- |
| Careful | every file change and every command |
| **Balanced** (default) | every command and every delete; file edits run freely because Undo covers them |
| Hands-off | deletes and risky commands only |

**Exception:** in a reverse-engineering batch run nobody is asked. What would ask is allowed; what is always refused stays refused. Only use batch runs with practice kits you trust.

**Always asks, at every level**, before:

- deleting (deleted files go to the Recycle Bin)
- installing software for the whole computer
- using admin rights
- touching anything outside the project folder, also when the path is written as Linux tools do (`/mnt/c/…`, `/c/…`)
- changing Windows settings
- closing other programs
- sending anything to the internet (`git push`, publishing, a value put in a web address)

A command with several of these risks names them all, and **Allow for this task** covers only those.

**Asks every time**, with no **Allow for this task** button, when code is hidden or put together while it runs:

- an encoded script that can't be decoded, or that comes from a variable or a file (one that can be decoded is
  checked as what it really runs)
- `Invoke-Expression`
- a downloaded program

**Always refuses**, with an explanation:

- formatting or repartitioning disks
- deleting outside the project, including in the folders of Linux itself when a command runs in WSL
- emptying the Recycle Bin with `Clear-RecycleBin` or by deleting its folder (0.35.0), because deleted files wait there
- editing the registry
- turning off security software
- shutting down, restarting or signing out of the PC
- changing its user accounts
- downloading and running scripts unchecked, also a download piped into PowerShell, cmd, bash, Node.js, Python or
  another common interpreter (0.35.0)

It sees through how a command is written: quotes, escape characters, aliases, line breaks and encoded scripts.

**Saved checks**: saving one needs no approval. Starting your app for them is asked like any command.

<details>
<summary>More about these questions</summary>

- Trying out its page the first time asks at the careful level, like the agent's own page checks (one question per
  run when the app runs them).
- Starting your app for them is asked at balanced and careful, and every time when the command has risks; it is
  never remembered, and **Allow for this task** on these questions counts only once (it never covers the agent's own
  commands).
- A start command the safety rules refuse never runs, and a check that needed it says it could not run.
- If the start script (`package.json` scripts, or the file the command names) changes between your yes and the
  start, the app is not started.

</details>

The question starts on **Don't allow**, and its buttons wait a moment before they work, so a key pressed while
typing can never approve anything. `Esc` in a dialog or menu only closes it; it stops the task only when nothing
else is open.

## How it works

- **Connection**: tries the saved address, then `127.0.0.1:1234` and `:1235`, and tells RulZ apart from LM Studio
  by the extra fields RulZ adds to `/v1/models` (`path`, `state`, …). A model that isn't loaded is loaded by RulZ on
  the first request ("Loading the model…").
- **Agent loop**: streams `/v1/chat/completions` with tools until the model answers without a tool call.

  <details>
  <summary>The tools</summary>

  The tools are `list_files`, `find_files`, `search_text`, `read_file`, `write_file`, `edit_file`, `delete_path`,
  `run_command`, `start_background_command`, `check_background_command`, `stop_background_command`, `check_page`,
  `set_plan` and `ask_user`, plus, when they apply, `check_app` (in an Electron project), `read_pdf`,
  `save_check`, `load_skill`, `find_tools` and `load_tools`.

  </details>

- **Checklist**: with `set_plan` the model sends its whole list of steps as text, one per line, each marked `[x]`
  done, `[>]` doing or `[ ]` to do. It is kept on the task and shown as **Plan**.

  <details>
  <summary>What counts and what doesn't</summary>

  - Updating it isn't listed under Steps, doesn't count towards the step limit and is left out of the "same call
    three times" and "five failures" checks (so it can't hide a loop); four updates in a row with no work between
    them count as going round in circles.
  - When older turns are summarised and the model's last `set_plan` call goes with them, the unfinished checklist is
    given to the model again as a note, so a long task doesn't lose track of what is left.
  - The note is taken out again when the task ends.

  </details>

- **Syntax check**: right after `write_file` or `edit_file`, a JavaScript (`.js`, `.cjs`, `.mjs`), TypeScript or JSX
  (`.ts`, `.tsx`, `.mts`, `.cts`, `.jsx`), Python (`.py`, `.pyw`), JSON or CSS file is checked for syntax errors,
  and an error (with its line) comes back with the result of the write, so the model fixes a typo at once instead of
  finding it a step later when the app won't start.

  <details>
  <summary>What is checked, and by what</summary>

  - Files are only parsed, never run: JSON and plain scripts inside this app, modules (`import` / `export`) by the
    computer's Node.js and Python files by the computer's Python, never by a program inside the project or on a
    network share.
  - Without Node.js, modules aren't checked; without Python, Python files aren't.
  - Cases that are often fine are passed over: JSON with comments (except `package.json`) and known
    JSON-with-comments files (`tsconfig.json`, `.vscode/`, `angular.json`, `biome.json` and others), JSX in a `.js`
    file, a web page script's own `module` or `require`, import attributes an older Node.js doesn't know, Python
    errors when the project's own `.venv` is a newer Python than the one that checked, files over 1 MB and a check
    that takes more than 10 seconds.
  - TypeScript and JSX (0.28.0) are parsed, never type-checked, by the TypeScript parser that comes with this app
    (loaded only when such a file is written), and passed over when the project's own `node_modules/typescript` is
    newer.
  - CSS (0.28.0; `.css` only, not Sass or Less) is checked for balance only: an unclosed `{`, an extra `}`, or an
    unclosed comment or string.
  - HTML is not checked.

  </details>

- **Page screenshots**: when the model can see images, `check_page` takes a `screenshot` option (absent from its
  tools and prompt otherwise).

  <details>
  <summary>More about screenshots</summary>

  - The picture is taken after the page's steps, scaled to at most 1,280 pixels, and comes back in one message after
    the step's tool results.
  - Only the newest screenshot of a task is sent to the model; older ones are deleted from disk and become text.
  - "Check my app" and saved checks take none.

  </details>

- **Trying out desktop apps**: in an Electron project the agent also gets `check_app`. It opens the project's own app
  in its real window with an empty data folder, runs the same steps as `check_page`, reports, and ends the app and
  everything it started. It asks every time, at every approval level, without **Allow for this task**.

  <details>
  <summary>More about trying out desktop apps</summary>

  - The question names the places outside that folder the code seems to use (Documents, Windows' settings, web
    addresses…). That look can miss things.
  - An app that has to be built is built first, as a step of its own with the usual command rules.
  - If the code changes while the question is open, the app is not started.
  - Not offered in batch runs, practice, reverse engineering, **Just ask** and **Plan first**.
  - Python windows, Tauri, .NET, Flutter and Electron Forge apps that need a build are not supported, nor are saved
    checks of desktop apps.

  </details>

- **Checking pages**: `check_page` opens a local address (`localhost`) or an HTML file in the project in a hidden,
  sandboxed window with its own throwaway storage. It reports script errors, files that failed to load, and the
  text, buttons and fields the page shows, so the agent sees a broken or empty page that a server log wouldn't
  reveal.

  <details>
  <summary>What a page may do, and how it is tried out</summary>

  - Internet addresses and network file addresses (`file://server/…`) are refused, the page can't leave its own
    server or the project folder, and downloads, pop-ups and permission requests (camera, notifications, …) are
    blocked.
  - With `actions` the agent also tries the page out in that window, in one call: up to 20 steps (click, type,
    select, press a key, wait, reload), naming buttons and fields by the labels the report lists (`Delete #2` or
    `Delete near "milk"` when several share one).
  - The report says what each step did, stops at the first one that fails (a hidden, disabled or covered button),
    lists errors after each step, and shows what text appeared or went away.
  - Typing works with React fields; `alert`, `confirm` and `prompt` are answered (OK, or the default text) without
    showing anything; links and windows that would leave the app (redirects and frames included) are reported; and
    the page may send data (anything but GET/HEAD) only to its own server or other servers on this computer.
  - While it tries the page out, the page's own requests that send data to the internet (fetch, forms, beacons,
    WebSockets) are blocked; pictures, styles and scripts from the web still load.
  - WebRTC is refused in the page and in its frames, and as a backup the window allows no direct UDP for WebRTC.
  - Service workers are refused and cleared after the check, and between checks the check window keeps blocking
    anything that would send data to the internet, so nothing left behind can.
  - A whole check, steps included, takes at most 60 seconds.
  - At the **careful** level the agent asks before clicking and typing in the page (its own **Allow for this task**,
    separate from file changes); after a try-out the task's changed files are checked again, since a local server
    may save what a click sends it.

  </details>

- **Tool servers (MCP)**: read from `%APPDATA%\RulZ LLM Suite\mcp.json` (the same `mcpServers` format as Cursor and
  LM Studio).

  <details>
  <summary>How tools are loaded and approved</summary>

  - REA alone has 207 tools, about 240K tokens of descriptions, so none are sent up front: when a server is set up,
    the model gets `find_tools` (keyword search) and `load_tools`, and loaded tools are offered from the next step.
  - Loaded tools may use 15% of the context; the oldest are unloaded first.
  - Approvals: a server's ordinary tools ask once per task (with **Allow for this task**), tools the server marks as
    destructive (running or instrumenting programs, installing to a phone, …) ask separately, and Hands-off skips
    the question only for ordinary ones.
  - The servers' own advice to the model is added to the system prompt.

  </details>

- **Qwen3-Coder fix**: its original chat template prints earlier tool arguments in Python form, which the model
  then copies and llama.cpp can't parse. When `/props` shows that template, earlier arguments are re-sent as JSON
  text (shared with RulZ LLM Suite).
- **Path guard**: file tools only work inside the project folder; `..`, absolute paths elsewhere and links that
  lead out are rejected.
- **Commands** run in `powershell.exe -NoProfile -NonInteractive` in the project folder, with Node.js, npm and
  Python folders added to `PATH`. Output streams live, each command has a time limit (10 minutes by default), and
  Stop kills the whole process tree.

  <details>
  <summary>Background and left-over programs</summary>

  - Background commands keep PowerShell waiting for the programs it starts (it normally doesn't wait for programs
    with a window), so stopping one also closes the app's window.
  - If PowerShell finishes but a program it started keeps its output open (`Start-Process -NoNewWindow`), that
    program is stopped after a few seconds and the agent is told to use a background command instead, so a command
    can't hang.

  </details>

- **Loop guard**: the same call three times in a row, five failures in a row, or the step limit (40 by default)
  pauses the task and asks you whether to keep going, try another way, or stop (at the step limit only keep
  going or stop).
- **Get help from another model**: when the loop guard pauses a task (not at the step limit), the pause also offers
  the other models of the model list. The one you pick carries on this task from where it is, and your model setting
  is not changed.

  <details>
  <summary>How the switch works</summary>

  - The app loads it, reads its context length and whether it sees pictures, tidies up the history if it has less
    room, and notes "Switched to ... for the rest of this task."
  - The next task uses your own model again.
  - A model on a rented computer or at OpenRouter (which costs money) shows the same warning as the model list and
    needs your yes; the app checks that yes itself, whatever the screen sends.
  - If the model can't be loaded, the task stays with its first model (loaded again if needed) and asks again.
  - A recorded task stops recording at the switch, so a training sample never mixes two models.
  - Not offered in batch runs, practice tasks or **Check my app**.

  </details>

- **Context**: requests stay under ~80% of the model's context. Older tool results are shortened first; if that
  isn't enough, older turns are summarised. The system prompt and the current task are never dropped. Sizes are
  estimated at 3.2 characters per token, then corrected after every reply by the exact count llama.cpp reports
  (`timings.cache_n + prompt_n`), so the agent uses the context it really has.
- **System prompt**: the built-in instructions, then your Settings instructions, then the project's Notes, then a
  summary of earlier work, then the model's own instructions from RulZ LLM Suite when you set some there. Parts for
  tools, saved checks, skills, PDFs and pictures are added when they apply. The safety rules are told to come first.
- **Undo**: before each task, the project is committed to a private git repository in the app's data folder (never a
  `.git` inside your project, so your own repositories are untouched). Package, build and cache folders
  (`node_modules`, `dist`, `out`, `target`, `.venv`, `venv`, `coverage`, `__pycache__`, `.next`, `.cache` and
  similar), `*.log` files and files over 50 MB are left out, so Undo does not bring them back.
- **Undo without Git for Windows**: files are copied aside before the agent changes them with its file tools; what its
  commands change can only be undone with Git installed.

  <details>
  <summary>How files are kept</summary>

  - The project's own `.gitignore` doesn't decide what is kept, because it often lists files that matter (`.env`, a
    data folder); only a whole ignored folder with more than 1,000 files or 100 MB (build output) stays out.
  - Files are kept byte for byte (`.gitattributes` doesn't change line endings), and folders with a git repository
    of their own (`git init web`, `cargo new app`) are kept file by file, leaving their own `.git` alone (the agent
    won't delete such a folder either).
  - Your own global git hooks don't run on restore points, and a file that another program has locked is left out,
    so the rest of the task can still be undone (0.35.0). When Undo can't remove a new file because it is still
    open, it names the file.
  - Without Git, Undo says when a task's backup is missing or damaged, and puts none of that task's files back
    (0.35.0).
  - When the disk fills up while the agent writes a file, the file's old content is put back, or the agent is told that
    the file is incomplete (0.35.0).
  - Going back from History resets to that task's commit; with copied files, each later task is restored in turn,
    newest first.
  - The agent is told what was undone at the start of its next task.

  </details>

- **Data**: `%APPDATA%\RulZ Coding Agent` holds settings, recent projects, each project's history and restore points.
  If a project can't be saved (a full disk, say), the conversation warns you once, with the reason (0.35.0). Until
  saving works again, new messages, tasks and restore points are lost when the app closes.

  <details>
  <summary>After a crash or with a damaged file (0.35.0)</summary>

  - If the window crashes, it loads again by itself and a running task goes on. After more than two crashes in a minute
    the app asks first.
  - A project file with damaged parts still opens: those parts are left out, and a copy of the file is kept next to it
    as `.corrupt-<time>`.

  </details>

## Development

Needs [Node.js](https://nodejs.org) 22.12 or newer.

```
npm install
node node_modules/electron/install.js   # first time only: Electron downloads its binary lazily
npm run dev          # run with hot reload
npm test             # unit tests
npm run test:e2e     # builds, then drives the app with Playwright against a mock RulZ server
npm run typecheck
npm run build:win    # installer → dist/RulZ-Coding-Agent-Setup-<version>.exe
```

Real-model check (needs RulZ LLM Suite serving a model; builds a to-do app, adds dark mode, undoes it, and writes
`test-results/real-model.md`; the latest results are in [docs/real-model-check.md](docs/real-model-check.md)):

```
$env:RULZ_REAL = '1'; npx vitest run --config vitest.e2e.config.ts real-model
```

Add `$env:RULZ_REAL_REA = '1'` to also run the REA check (needs REA set up in RulZ LLM Suite): the agent studies a
small minified app with REA and rebuilds its features.

### Releases

Merging a new `version` to `main` makes the release, so merge a version bump only when you want one:

- The **Auto tag** workflow (`.github/workflows/auto-tag.yml`) pushes the tag `coding-agent-v<version>` and starts the
  suite's **Apps** workflow. Pushing the tag to the suite repository by hand does the same.
- The version must match `package.json`.
- The Apps workflow builds the installer and attaches it to a GitHub Release there.

## Later

Not in the app yet:

- several agents at once
- models of your own in the cloud (only the ones RulZ LLM Suite lists)
- web browsing
- a built-in code editor
- git branches
- publishing apps
- plug-ins

## License

MIT, except the RulZ name and logo; see [LOGO-NOTICE.md](LOGO-NOTICE.md).
