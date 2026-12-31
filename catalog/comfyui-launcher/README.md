# RulZ ComfyUI Launcher

A Windows app that starts and stops ComfyUI servers, whether ComfyUI is installed inside WSL or
directly on Windows. Each saved configuration has its own port, GPUs, ComfyUI options and
environment, and several can run at the same time. Part of the RulZ AI Tools family.

**[Download](https://github.com/speedyrulz/RulZ-AI-Tools-Suite/releases)** (or install it from the [RulZ AI Tools Suite](https://github.com/speedyrulz/RulZ-AI-Tools-Suite) launcher, under **ComfyUI**) · **[Wiki: guides, FAQ and troubleshooting](https://github.com/speedyrulz/RulZ-AI-Tools-Suite/wiki/ComfyUI-Launcher)**

| Dark (default) | Light |
| --- | --- |
| ![Settings of a configuration in dark mode](docs/screenshots/01-settings-dark.png) | ![The same in light mode](docs/screenshots/02-settings-light.png) |

![The log of a configuration](docs/screenshots/03-log.png)

<sub>Screenshots show made-up configurations, graphics cards and log text.</sub>

## What it does

| | |
| --- | --- |
| **Configurations** | Create, duplicate, reorder and delete them. Changes are saved as you make them. Start one, or tick several and press **Start checked**. |
| **Switch to this server** | [Stops the servers](#switching-to-another-server) that share a GPU or the port, then starts this one. |
| **WSL or Windows** | Runs a ComfyUI inside a WSL distro or one [installed on Windows](#comfyui-on-windows). |
| **GPUs by name** | One or more cards, all, CPU only, or the [least used one](#how-gpu-selection-works) at each start. Memory, load and temperature are shown live. |
| **ComfyUI options** | Every command line option of your own ComfyUI, with its help text, grouped and searchable. |
| **Environment** | Variables and bash commands that run before ComfyUI starts, with an import from `~/.bashrc`. |
| **Logs** | One per server, shown the way a terminal shows it, with search, and a file for each run if you want. |
| **Start-up report** | Which custom nodes [failed to load](#start-up-report), and why. |
| **Open folder** | [Opens](#open-folder) the Output, Input, Models or Custom nodes folder. |
| **Drive and folder check** | [Refuses a start](#drive-and-folder-check) on an unmounted drive; warns about a missing folder or low space. |
| **Status** | What each server is doing, for example "1 running · 5 waiting · 14.2 GB", and **Not responding** when it stops answering. |
| **Looks after servers** | [Restart after a crash](#settings-of-a-configuration), stop when idle, tray notifications, low-RAM warnings. |
| **Protects renders** | **Stop** and **Restart** ask first, or [wait for the queue](#stopping-when-the-queue-is-done). Keeps the PC awake. |
| **Keeps the queue** | **Restart** can [save the waiting jobs](#restarting-with-the-queue) and queue them again. |
| **Job messages** | A tray message when a queue finishes or a job fails. |
| **Phone alerts** | [A message on your phone](#phone-alerts) or in a chat about crashes and jobs. Off by default. |
| **Keeps servers running** | A server in WSL can [outlive the launcher](#servers-that-keep-running). |
| **Automation** | [Start with Windows](#preferences), the `rcl` command and an optional HTTP service on this PC: [Remote control](#remote-control). |

<details>
<summary>More about each feature</summary>

- **Checks before starting:** a port used twice, a port that another program already uses, options that conflict, missing
  values, and two configurations on the same GPU (a warning you can accept).
- **Options** that exclude each other (for example `--highvram` and `--lowvram`) switch each other off. The list is read
  from your own ComfyUI install, so it stays correct after an update (**Re-read from ComfyUI**).
- **Import from ~/.bashrc** finds the variables your terminal sets (CUDA paths and the like) and adds them, because a
  server started from the launcher does not read `~/.bashrc`. A variable that is already in the table gets the new
  value where it is; new ones are added at the end. The import and the bash commands are for WSL only.
- **Log:** progress bars update in place. Error lines, and the lines about a custom node
  that failed to load, are red. **Ctrl+F** searches (Enter and Shift+Enter move to the
  next and previous match), **Save log...** writes what it shows to a text file.
- **Custom node start-up report.** After a start, the launcher reads ComfyUI's list of custom nodes. When some
  failed, "2 custom nodes failed to load" stands under the server's name; click it. See "Start-up report" below.
- **Open folder.** The button beside the tabs opens the Output, Input, Models or Custom nodes folder of the
  selected configuration in Explorer. See "Open folder" below.
- **Drive and folder check.** Before every start and restart the launcher looks at the folders the server
  will use. A start whose folder is on an unmounted drive is refused; a missing folder or little free space
  is a warning. See "Drive and folder check" below.
- **Restart if it crashes** never restarts after a Stop you pressed, after a clean exit, or when a start check failed
  (folder, Python, port, GPU). A restart uses the settings the server was started with. It is refused (with the reason in
  the log) for a conflict on a port or GPU, an option error, low RAM, or a drive that is not mounted. A missing folder or little
  free disk space is only written in the log.
- **Options a new ComfyUI no longer has.** When a start fails on one (typically after a ComfyUI update), the log names it
  and says to untick it under **ComfyUI options** (or remove it from **Extra arguments**). The launcher then reads that
  install's option list again and does not restart the server, as it would fail the same way.
- **Server status** is read from the server's own queue every 5 seconds (every 15 while the window is hidden in the
  tray). An idle server shows, for example, "Idle · 14.2 GB". The header of the selected server adds, for each card, how
  much memory this server holds and how much of the card is free. These are different numbers: the first is what this
  server's PyTorch has reserved, the second is the whole card.
- **Not responding** (yellow, not red) appears when a server that has answered before stops answering for three reads in
  a row. It may only be busy loading a large model, so the launcher never stops it for this.
- **Stop when idle** uses the normal stop (Ctrl+C first). One minute before, the log and the status bar warn you (not
  when it is set to 1 minute). It never stops a server that does not answer or whose state cannot be read.
- **Queue finished and job failed.** While a server runs, the launcher reads the jobs ComfyUI has finished (`/api/jobs`,
  or `/history` on an older ComfyUI). A job that ends with an error gives a message at once, with the node and a short
  reason, at most one a minute for each server; those that fail within that minute are told together when it is over ("2
  more jobs failed.").

  When a queue is done (empty for at least 15 seconds, as for **Stop when the queue is done**), a message gives the
  number of jobs, how many failed and how long it took, for example "Queue finished: 6 jobs, 1 failed, 2 h 10 min".

  A queue that ran for less than a minute gives no message unless a job in it failed, and one failed job does not give
  two. Cancelled jobs count neither as jobs nor as failures. A server that crashes, is stopped or restarts gives no
  message for the queue it drops.

  Each finished job also gets a line in the log. Jobs from RulZ Render count too, so both apps may show a message. Jobs
  that ended before the launcher first looked are not reported, and the times are only as exact as the launcher's
  readings (5 seconds, 15 in the tray).

  After very many jobs between two readings (about 10 on an old ComfyUI without `/api/jobs`), or when ComfyUI's history
  is cleared, some are not counted.
- **Phone alerts.** A message on your phone or in a chat when a server crashes, is not restarted again, stops
  answering, a job fails or a queue has finished, through ntfy, a Discord webhook, a JSON webhook or a command of your
  own. Off by default. See "Phone alerts" below.
- **WSL RAM:** the status bar shows how much RAM WSL has available while a server in WSL is active (Windows RAM, labelled
  "RAM", while only servers on Windows run). It turns red with the word "low" under the limit set in Preferences.
  With no configuration that runs in WSL it appears once there is a reading.
- **Clean stop:** Stop sends Ctrl+C to ComfyUI. If it has not stopped after the waiting time, the launcher forces it.
  **Force stop**, shown while it is stopping, skips the wait.
- **Asks before a render is stopped.** Stop, Restart and Stop all ask first when a server is rendering: now, when
  the queue is done, or not at all. **Stop when the queue is done** is also in the small menu next to Stop. What
  waits is shown in the list and in the header, with **Cancel**. See "Stopping when the queue is done" below.
- **Restarts without losing the queue.** Restart can also save the waiting jobs, restart the server and queue them
  again. See "Restarting with the queue" below.
- **Switch to this server.** Right click a configuration (or use its menu in the tray) to stop the servers that share
  a GPU or the port with it and then start it. See "Switching to another server" below.
- **Keeps the PC awake.** While a server renders or has jobs waiting, Windows does not go to sleep by itself. On by
  default; it can be switched off in Preferences.
- **RulZFlow page:** a configuration can open the RulZFlow page of its server instead of ComfyUI's own page. This needs
  the RulZFlow extension on that ComfyUI.
- **Dark and light theme:** black and red by default, or white and red, like the other RulZ apps. Switch with the button
  at the bottom left, Ctrl+Shift+L, or in Preferences.

</details>

## Requirements

- Windows 10 or 11 and a ComfyUI install: inside a WSL 2 distro, or on Windows itself (a folder with a `venv` or
  `.venv`, or the official portable build). WSL 2 is only needed for configurations that run in WSL.
- NVIDIA driver on Windows (for `nvidia-smi`) if you want GPU selection.
- To run from source: Python 3.10 or newer and `python -m pip install -r requirements.txt`.

## Running it

- **Installed:** from the RulZ AI Tools Suite launcher (under **ComfyUI**), or download
  `RulZ-ComfyUI-Launcher-v<version>-win64.zip` from the suite's Releases page, unzip it anywhere and double-click
  `RulZ ComfyUI Launcher.exe`. Keep the folder together.
- **Built yourself:** `dist\RulZ ComfyUI Launcher\RulZ ComfyUI Launcher.exe` (see [below](#building-the-exe)).
- **From source:** double-click `Launch.cmd`, or run `pythonw main.pyw`.

| Switch | Does |
| --- | --- |
| `--config <file>` | Uses another config file, which gives you a second, separate launcher. |
| `--minimized` | Starts hidden in the tray. |
| `--autostart` | What the [sign-in shortcut](#preferences) passes. |
| `--version` | Prints the version (from source: `python main.pyw --version`). |

## Building the .exe

```powershell
.\build.ps1 -Test
```

The script makes its own `.venv`, installs the requirements and PyInstaller into it, and builds the folder
`dist\RulZ ComfyUI Launcher`. With `-Test` it runs the tests first (always on in GitHub Actions, where a failing test
stops the release).

To run the tests on their own:

```powershell
python -m pip install -r requirements-dev.txt
python -m pytest -q
```

With `RULZ_BACKGROUND=1` set, the window opens minimized and never takes the keyboard focus. It is meant for a coding
agent that tests the app while you work.

## Settings of a configuration

The **Command** box always shows what will run.

> **Listen on** decides who can reach ComfyUI. `127.0.0.1` is this PC only. `0.0.0.0` opens it to every device on your
> network, and ComfyUI itself has no login.

| Field | Meaning |
| --- | --- |
| Runs in | **WSL** (ComfyUI inside a WSL distro) or **Windows** (ComfyUI installed on Windows). Configurations made before 2.1.0 run in WSL. |
| WSL distro | The distro ComfyUI lives in. "Default distro" is what plain `wsl` opens. WSL only. |
| ComfyUI folder | The folder that holds `main.py`. WSL: a Linux path, for example `~/ComfyUI`. Windows: a path such as `C:\ComfyUI` (**Browse** picks it); for the portable build, the `ComfyUI` folder inside `ComfyUI_windows_portable`. |
| Python | WSL: a path inside the ComfyUI folder (`venv/bin/python`), a full path, or a command name. If an `activate` script sits next to it, the virtual environment is activated first. Windows: leave it [empty to find it](#comfyui-on-windows). |
| Port | `--port`. Default 8188. |
| Listen on | `--listen`. Default `127.0.0.1`. Separate several addresses with commas. |
| Linux user | Leave empty for the distro's default user. WSL only. |
| GPUs | **Selected GPUs** (`--cuda-device`; the primary one is `cuda:0` inside ComfyUI), **All GPUs** (nothing is passed), **CPU only** (`--cpu`), or **Least used**: the allowed card with the most free memory at each start (tick cards to limit the choice, none to allow every card). |
| ComfyUI options | Tick an option to pass it. Options with a value have a field next to them. On Windows, quotes around a pasted path are dropped. |
| Environment | `NAME` and value pairs, applied from top to bottom. In WSL, `$NAME` and `${NAME}` are replaced by bash, so `$CUDA_HOME/bin:$PATH` works; everything else is literal, and `\$` is a dollar sign. On Windows every value is literal: `%NAME%` and `$NAME` are not replaced. |
| Commands to run first | Bash lines that run in the ComfyUI folder after the environment is set. WSL only. |
| Extra arguments | Added at the end of the command, split into words as in a terminal. In WSL a word that starts with `~/` is your home folder, here and in option values. Other shell features (`$NAME`, `*`) are passed as text. |
| Restart if it crashes | Starts the server again when it ends with an error: at most the number of restarts you set within the minutes you set (3 in 10). Off by default. |
| Stop when idle for | Stops the server after its queue has been empty for this many minutes (1 to 1440; ticking it starts at 30). An edit applies from the next start. Off by default. |
| Save the log of each run to a file | Writes each run's output to `logs\<configuration name> (<id>)\` next to `config.json`. **Open log folder** on the Log tab opens it. Off by default. |
| Keep running when the launcher closes | See [Servers that keep running](#servers-that-keep-running). WSL only. Applies from the next start. Off by default. |
| Open the browser when the server is ready | Opens the server's page once it accepts connections. |
| Open the RulZFlow page instead of ComfyUI's | Opens `<server address>/rulzflow/`, both when the server is ready and from **Open in browser**. Takes effect at once, without a restart. If the server has no RulZFlow extension, ComfyUI's normal page opens and the status bar says why. |

## Preferences

| Setting | Meaning |
| --- | --- |
| Theme | Dark (default) or Light. |
| Pause between simultaneous starts | Default 3 s (0 to 120). Also the pause between automatic restarts of several servers that crashed together. |
| Wait for a clean stop | How long a server gets after Ctrl+C before it is forced. Default 10 s (1 to 300). |
| Log lines kept per server | Default 5000 (200 to 200000). |
| Closing the window keeps the launcher in the tray | The close button hides the window; **Exit** in the tray menu quits. Also **Close to tray** in the tray icon's menu. Off by default. |
| Notify when a queue has finished, when a job fails | The two job messages (see **Queue finished and job failed**). A queue under a minute gives no message unless a job failed. Both on by default. |
| Notify when a server is ready, crashes or is restarted, stops, or when WSL RAM runs low | Which tray messages about the servers to show. Of these, only the crash message is on by default. The crash setting also covers the restart messages, "is not answering" and "is not running any more" (a server that keeps running); the stopped setting also covers the warning before an idle stop. They need the notification area. |
| Phone alerts: **Set up…** | The channels and what each one tells you about (see **Phone alerts**). Saved in that dialog, also if you then cancel Preferences. Off by default. |
| Warn when a drive has less free than | In GB (default 20, 0 = off). For the drives a server writes to: output, input, temp, user and the ComfyUI folder. See **Drive and folder check**. |
| Warn when WSL RAM available is below | A percentage of WSL's RAM, or of Windows RAM for a Windows configuration (default 10). It drives the red state of the RAM readout, the warning before a start, the refusal of an automatic restart, and the RAM message. |
| Start a new file after, Keep the last | Size of one log file in MB (default 20) and how many files are kept for each configuration (default 10). |
| Keep the PC awake while a queue is running | Windows does not go to sleep by itself while a server renders or has jobs waiting. The screen can still turn off, and it works only while the launcher runs. After 2 hours without an answer from a server that was rendering, that server no longer keeps the PC awake. Applies at once. On by default. |
| Let programs on this PC control the launcher, Port, Token | The HTTP [control service](#control-service). Off by default; port 8799. |
| Start the launcher when I sign in to Windows | Adds a shortcut to your Startup folder that opens the launcher in the tray. Off by default. |
| Then start the checked configurations | At sign-in, starts the ticked configurations once WSL answers. One that would have needed a question, or whose drive is not mounted, is not started. Off by default. |

<details>
<summary>Start with Windows, in detail</summary>

- The box is ticked only when the shortcut starts this copy of the launcher. If the Startup folder has a shortcut for
  another copy, the box is unticked with a note, and ticking it replaces that shortcut. Unticking removes only a shortcut
  of this copy.
- A launcher started with `--config` manages its own shortcut.
- The launcher waits for WSL only when a ticked configuration runs in WSL: up to 2 minutes, and every distro the ticked
  configurations use must answer.
- If WSL does not answer, the WSL configurations are not started (Windows ones still are) and a tray message says so.
- The checks are the same as for [`rcl`](#starts-nobody-is-watching): low RAM, two servers on one GPU, a port in use, an
  option error, or a drive that is not mounted. A refusal is
  shown in a tray message (whatever the notification settings, once the tray icon is there) and in that configuration's log.
- The drive and folder check's warnings do not stop a start: a missing folder or little free disk space is only written
  in the configuration's log.

</details>

## Phone alerts

**Preferences** > **Phone alerts** > **Set up…**. Add a channel, choose where it sends, tick what it tells you about
and press **Send a test**. The test sends what is in the dialog now, saved or not. You can have up to 8 channels and
switch each off without removing it.

| Send to | How to set it up |
| --- | --- |
| ntfy | Install the ntfy app on your phone, subscribe to a topic, and enter the address with that topic, for example `https://ntfy.sh/<your topic>`. **On ntfy.sh the topic name works like a password:** anyone who knows it can read your messages and send you their own, so make it long and hard to guess. For your own ntfy server with access control, also enter an access token. |
| Discord webhook | In Discord, open the channel's settings, **Integrations**, **Webhooks**, make a webhook and copy its URL. |
| JSON webhook | Any address that accepts a POST. The body is `{"title": ..., "text": ..., "event": {"kind": ..., "server": ..., ...}}`. |
| Your own command | A program and its arguments; put quotes around a path with spaces. The message is in the variables `RULZ_ALERT_EVENT`, `_SERVER`, `_TITLE`, `_MESSAGE`, `_JOBS`, `_FAILED`, `_SECONDS`, `_NODE_TYPE`, `_ERROR_TYPE`, `_EXIT_CODE` and `_TRIES`, and `{event}`, `{server}`, `{title}` and `{message}` in the arguments are replaced. cmd, `.bat` and `.cmd` files, PowerShell, sh, bash and wsl would read a placeholder as code, so they take the variables only; for cmd and batch files the values also lose the characters cmd acts on. A script needs its program in front, for example `powershell -NoProfile -ExecutionPolicy RemoteSigned -File C:\Tools\alert.ps1` (Windows does not run scripts by default; this is enough for a script you wrote yourself). The command runs without a window. What it starts may finish too; after 30 seconds whatever is left is ended. |

An address starts with `https://`. Plain `http://` is accepted only for this PC (`localhost`) and private network
addresses such as `192.168.1.5`.

**What is sent:** the server's name, the number of jobs and failures, how long a queue took, the type of the node and of
the error, the exit code and the number of restart tries. **Never sent:** prompts, file paths, addresses or the text of
an error.

Addresses, tokens and commands are kept in `config.alerts.json` next to the config file, readable only by your Windows
user, and never in `config.json` or a log. If that file is damaged, the dialog says so and keeps a copy when you save
over it.

<details>
<summary>When alerts are sent</summary>

- The messages do not depend on the Windows notification settings or on whether the window is open. A server you stop
  yourself sends nothing.
- Job messages follow the same rules as **Queue finished and job failed**.
- Each channel is sent to on its own, so a slow or dead one holds no other up, and each hears what it is ticked for.
- A message is tried again only when it certainly did not arrive (no connection, or the answer 429 or 503). When that
  is not known, the log says it "may not have been sent".
- "Not answering" is sent at most once in 15 minutes for each server, and at most 10 messages go out in 10 minutes
  (a server that is given up on gets 3 more). The next message says how many were held back.
- A message that cannot be sent is noted in that server's log, once in 10 minutes for the same reason.
- Alerts are sent only while the launcher runs. One about something that happened just before you close it may be
  lost: closing waits about 2 seconds for a message being sent and drops the others.
- A public `https` address goes through the Windows proxy settings; this PC and private addresses are reached
  directly. Redirects are not followed.

</details>

## Remote control

### rcl

`rcl.exe` sits next to `RulZ ComfyUI Launcher.exe` (from source: `python rcl_main.py ...`). It talks to the running
launcher through a local pipe that only your Windows user can open. Names are matched without regard to case; the id
works too, and an id is always found first, even when another configuration is named like it.

```
rcl --status                       prints every configuration and its state as JSON
rcl --start "Name" [--wait 120]    starts one; with --wait, waits up to that many seconds until it is running
rcl --stop "Name"                  stops one
rcl --stop-all                     stops every configuration
rcl --config <file> ...            talks to the launcher that was started with --config <file>
```

When no launcher is running:

- `--start` and `--status` start one in the tray.
- `--stop` and `--stop-all` do not. They end with 0 when nothing runs, and with 5 when the closed launcher left a server
  running that may still be up ([Servers that keep running](#servers-that-keep-running)): start the launcher, then stop it again.

`--stop` and `POST /stop` also reach a running server whose configuration was deleted ("(configuration deleted)" in the
status), by its name or id. `--start` does not.

A stop from `rcl` or the control service is carried out at once: it never asks, also when the server is rendering, and it
drops a stop or restart that waits for the queue.

| Exit code | Meaning |
| --- | --- |
| 0 | Done (with `--wait`: the configuration is running). |
| 2 | Wrong arguments, or a name that matches several configurations (use the id). |
| 3 | No configuration has that name. |
| 4 | The start was refused; the reasons are printed. A configuration that is still stopping is refused too: start it again when it has stopped. |
| 5 | The launcher cannot be reached (for a stop: only when it left a server running), is closing, is waiting for an answer in its window (a "Start anyway?" question is open), or is too old for rcl. |
| 6 | `--wait`: the configuration failed or stopped. |
| 7 | `--wait`: still not running when the time was up. |
| 130 | You pressed Ctrl+C. A start that was already sent goes on in the launcher. |

<details>
<summary>Fields of the status list (<code>rcl --status</code> and <code>GET /status</code>)</summary>

| Field | Content |
| --- | --- |
| `name`, `id` | The configuration's name and its fixed id. |
| `state` | `stopped`, `queued`, `starting`, `running`, `stopping` or `failed`. |
| `port`, `url` | Its port and the address of the server. |
| `status` | The text of the list, such as `Idle · 14.2 GB`, or `null` when there is no reading. |
| `responding` | `true`, `false` (Not responding) or `null` (not running, or not known yet). |
| `checked` | Whether it is ticked for **Start checked**. |

</details>

### Starts nobody is watching

A start by `rcl`, the control service or at sign-in never opens a question box. **Anything a normal start would have
warned or asked about refuses it instead:** low RAM, two servers on one GPU, a port that something else uses, an option
conflict, a folder on a drive that is not mounted. A missing folder or little free disk space does not: it is written
in the log.

<details>
<summary>Where the reasons are shown</summary>

- `rcl` prints them, the control service returns them, and a start at sign-in writes them in the log of the
  configuration.
- The log also says who started the server ("Started by rcl.").
- When several start one after the other (at sign-in), each is checked again right before it really starts. One refused
  then gets "Not started: ..." in its log.

</details>

### Control service

An HTTP service for scripts and programs on this PC. Switch it on in **Preferences**.

- It is **off by default** and listens on `127.0.0.1` only, never on another address.
- The port is 8799 unless you change it. If it is taken, no other port is tried; Preferences, the status bar and a tray
  message say so.
- **Every request needs the token:** the header `Authorization: Bearer <token>`. **Copy** in Preferences copies it.
- **Make a new one** replaces the token at once, also in the running service and also if you then press Cancel. The old
  token stops working.
- **Browsers cannot use it.** Use a script or curl, and write `127.0.0.1` rather than `localhost`.

| Request | Does |
| --- | --- |
| `GET /status` | The configurations and their state (the same list as `rcl --status`). |
| `POST /start` with `{"name": "..."}` | Starts one, with the "nobody is watching" checks above. |
| `POST /stop` with `{"name": "..."}` | Stops one. |
| `POST /stop-all` | Stops every configuration. |

```
curl.exe -H "Authorization: Bearer <token>" http://127.0.0.1:8799/status
```

<details>
<summary>Where the token is kept</summary>

- In `<config name>.control-token` next to the config file (for the default config:
  `%APPDATA%\RulZ ComfyUI Launcher\config.control-token`), never in `config.json` or a log.
- Only your Windows user can read that file. The launcher sets that every time the service starts. When it cannot, the
  service stays off, and Preferences and a tray message say why.
- Ticking the box shows a new token at once, but the file is written only when you press OK. If it cannot be written
  then, the service stays off, the box is unticked again and the reason is shown; no other token is made in its place.

</details>

<details>
<summary>Status codes</summary>

| Code | Meaning |
| --- | --- |
| 200 | Done. |
| 400 | Wrong request: bad JSON, an unknown field, or a name that matches several configurations. |
| 401 | The token is missing or wrong. Many wrong tokens in a minute are answered slowly. |
| 403 | The Host header is not `127.0.0.1:<port>` or `localhost:<port>`, or the request has an `Origin` header (web pages send one). |
| 404 | Unknown address, or no configuration with that name. |
| 405 | Wrong method for that address. |
| 408 | The request did not arrive in time. |
| 409 | The start was refused (the reasons are in the reply), or the configuration is still stopping. |
| 411, 413, 431 | Length problems. A client that keeps sending far past the limit may see the connection reset instead. |
| 503 | The launcher is closing, or it is waiting for an answer in its window. |

No CORS header is ever sent, so a web page you have open cannot drive your servers.

</details>

## Start-up report

ComfyUI ends loading its custom nodes with a table of import times. The launcher reads it from the server's output
and keeps the report until the configuration's next start, also after the server has stopped.

- When nodes failed, a line under the server's name says how many. **Start-up report**, beside the tabs, is there
  also when nothing failed.
- The report lists the failed nodes with the first line of ComfyUI's reason, the 10 slowest, what is new since the
  last start, and the number of nodes with their total import time. **Copy** puts it on the clipboard.
- "New since the last start" compares names with the last table that was read to its end. There is no such list the
  first time.
- There is no report when ComfyUI prints no table (custom nodes switched off, or none), and none for a server that
  kept running and is found again when the launcher starts.
- When ComfyUI restarts itself inside a run (ComfyUI-Manager's Restart), the report stays the one of the start.

## Drive and folder check

Before a start or a restart, the launcher looks at the ComfyUI folder and at the base, output, input, temp, user,
models and custom nodes folders, following ComfyUI's own options (see **Open folder**, plus `--temp-directory` and
`--user-directory`). Extra model folders from `extra_model_paths.yaml` are not looked at.

- **A drive that is not mounted** (`/mnt/f` in WSL without drive F:, or a Windows drive that does not exist) refuses
  the start, however it was asked for. A configuration whose bash commands mount something (`mount`, `mount.cifs`,
  `sshfs`, `rclone mount`, also through `sudo`, `wsl.exe` or `bash -c`) only gets a warning. The launcher cannot see
  that a script file mounts a drive: write the mount command itself in the bash commands then.
- **A missing folder** and **little free space** are warnings. A start by hand asks **Start anyway?** (or **Restart
  anyway?**). Starts at sign-in, by `rcl`, the control service, from the queue, crash restarts and a restart that
  waited for the queue write them in the server's log and go on. Folders that ComfyUI makes itself are not missing:
  the temp folder always, the output folder and the default input and user folders while the folder above them exists.
- Custom nodes and models folders are only checked for their drive and existence.
- No answer within a few seconds means no finding, never a refusal.

## Open folder

**Open folder** follows ComfyUI's own rules. `--output-directory`, `--input-directory` and `--models-directory` name
their folder; without them it is inside `--base-directory`, and without that inside the ComfyUI folder. Custom nodes
follow `--base-directory` only. Ticked options and **Extra arguments** both count, and the last one wins. A relative
path starts at the ComfyUI folder. A running server's folders are those of the settings it was started with.

For a configuration in WSL, WSL finds the folder and translates it for Windows (`wslpath -w`), so `~`, mounted
drives and links work. Only a drive path or a share (`\\wsl.localhost\`, or a network share mounted in WSL) is
opened. Nothing is created: a folder that does not exist is named in the status bar. Extra model folders from
`extra_model_paths.yaml` are not opened.

## How GPU selection works

Cards are identified by their UUID, so "GPU 1" is the card `nvidia-smi` calls GPU 1. With **Selected GPUs** or
**Least used**, the log of each start says which card each number is, for example `GPU 1 (PCI bus order): NVIDIA GeForce RTX 4060 Ti`.

**Least used** does not fix a card in the configuration: each start picks the allowed card with the most free memory that
the launcher's other servers do not use. The log says which card and why.

<details>
<summary>Why the numbers can differ from the ones you would type</summary>

- The launcher reads the UUIDs from the Windows `nvidia-smi`. When a server starts, the launch script looks them up in
  WSL's own `nvidia-smi`, sets `CUDA_DEVICE_ORDER=PCI_BUS_ID`, and passes the matching numbers to `--cuda-device`. For a
  Windows configuration the UUIDs are looked up in the Windows `nvidia-smi`.
- CUDA's default numbering ("fastest card first") is not the numbering `nvidia-smi` shows, so a hand-typed
  `--cuda-device 1` can mean a different card than "GPU 1" in `nvidia-smi`.
- The numbers in the **Command** box are `nvidia-smi` numbers. They can differ from the number you would type by hand for
  the same card.

</details>

<details>
<summary>How Least used picks a card</summary>

- It uses the live memory readings, the same as the status bar.
- A server that has just started has not loaded its models yet, so its card still looks free. The cards used by the
  servers this launcher already runs, and the cards picked earlier in the same **Start checked**, therefore count as
  taken, and several servers started together spread over the cards.
- A taken card is only picked when every allowed card is taken. Then the usual "same GPU" warning appears.
- If no card can be picked (no readings, or none of the allowed cards is present), the start is refused with the reason.
- The **Command** box shows "(picked at start)". A crash restart keeps the card the server was started with.

</details>

## How instances are run

- **Closing the launcher stops its servers,** except the ones that [keep running](#servers-that-keep-running). It asks
  first while something runs: stop everything, or keep the launcher in the notification area.
- **If the launcher crashes** or is ended from Task Manager, its servers end with it. Nothing is left running without an
  owner.
- **A ComfyUI started somewhere else** (for example from a terminal) is never touched. If it uses a configuration's port,
  the launcher shows "Port in use (not started here)" and refuses to start a second server on that port.

<details>
<summary>Processes and signals</summary>

- Each WSL instance is one `wsl.exe` process with ComfyUI attached to it. They live and end together: Windows ends the
  `wsl.exe` processes with the launcher, and WSL then ends the ComfyUI servers.
- In WSL, Stop sends SIGINT (Ctrl+C) to ComfyUI and everything it started. After the waiting time from Preferences it
  sends SIGTERM, then SIGKILL.

</details>

### Stopping when the queue is done

- **When it asks.** Stop, Restart and Stop all ask when a server is rendering or has jobs waiting. A server that was
  rendering and does not answer now counts as rendering. When the last reading was idle, the launcher takes one quick
  look (about a second at most) before it stops the server.

  A server that is still starting is stopped at once, and Force stop never asks. While a question about a server is
  open, nothing that waits for its queue is carried out, and neither is an idle stop.
- **When the queue counts as done.** After at least two readings in a row with an empty queue, at least 15 seconds
  apart, and one more look right before. A new job, or a reading without an answer, starts the wait again.

<details>
<summary>Waiting, in detail</summary>

- **Restart when the queue is done** uses the settings of the moment you clicked, not later edits; the header says from
  what time they are. Click Restart again to use newer ones. The checks of a restart are made again when it is due. If
  one fails (a changed port is looked at again), or there is a warning you have not accepted, the old server keeps
  running; the log, the status bar and a tray message say why.
- **Stop all, When the queue is done** stops the servers that are not rendering, drops the starts that have not
  begun, and lets the others finish.
- **What drops it.** **Cancel**, a Stop or Restart now, a stop from `rcl` or the control service, closing the launcher,
  and signing out of Windows. If the server crashes, a waiting stop also prevents the crash restart. A waiting restart
  is dropped, and a crash restart uses the old settings.
- Waiting needs the launcher. The question on closing it names the servers that would lose their job, and the waiting
  stops and restarts that would be dropped.

</details>

### Restarting with the queue

- **The choice.** When Restart asks, **Now, and queue the jobs again** saves the waiting jobs in a file, takes them off
  the server, restarts it and queues them again in the same order. The box says how many jobs that is and which ones a
  restart always loses. A tick box adds the running job, which then starts from the beginning; it is off by default.
- **Progress** is shown on the configuration's row and in the header. **Cancel** gives the server its jobs back, and
  it keeps running. If anything is not certain (the server answers too slowly, a new job cannot be saved, a check of
  the restart fails), the server is not restarted, its jobs are put back, and the log and the status bar say why.
  Close the launcher before the jobs are saved, and its question says which ones would be lost.

<details>
<summary>Saved jobs, in detail</summary>

- **After the restart** the jobs are queued by themselves once, when the new server has printed that it is ready. After
  a failed start, a crash, a Stop, or when the launcher was closed, they are not: the header then says "3 saved jobs",
  with **Queue again**, **Discard** and **Details**. Jobs of a deleted configuration are offered for the selected one.
- **Never twice by itself.** A job that may have been rendered or queued already is only queued again after a question
  that says so.
- **Not saved:** jobs from RulZ Render and merges from RulZ Model Merger (start them again there), jobs with paid
  ComfyUI API nodes (their sign-in cannot be saved), and jobs with a node or value the server does not describe
  clearly. At most 1000 jobs or 64 MB in one restart, and 20 restarts with jobs left.
- **What can still be lost or need you:**
  - A job that arrives while the server is stopping cannot be saved. The log says that one may have arrived. Now and
    then it says so although none did.
  - When ComfyUI hides its log (`--verbose WARNING` or higher), such a job is not noticed, the running job is
    always left to you, and you press **Queue again** yourself.
  - The running job is also left to you when the last lines of the server's output did not arrive.
  - A value that looks exactly like a link between two nodes cannot be told apart from one.
  - An output that the new server refuses is left out; the message says so.
  - If a program sends a job again under the same id while the jobs are taken off, the restart is refused. If that
    copy also finishes in that moment, the job is rendered twice.
- **Only from the window.** `rcl`, the control service, a crash restart and a restart that waits for the queue never save
  jobs. A stop from there keeps what is saved already.
- **The file** holds the full workflows. It lies next to `config.json`, only your Windows user can read it, and it is
  deleted when its last job is dealt with. A damaged one is kept under another name.

</details>

### Switching to another server

- **The menu.** Right click a configuration in the list (or press the menu key or Shift+F10), or open its submenu in
  the tray menu: **Start**, **Stop**, **Restart**, **Open in browser** and **Switch to this server**. They do what the
  buttons do, for the configuration you picked. The ticks do not change.
- **In the way** are the running, starting, stopping, queued and waiting-to-restart servers that share a GPU or the
  port. A server on all GPUs shares with every GPU server; a CPU server only shares its port. When nothing is in the
  way, Switch just starts the server.

<details>
<summary>Switching, in detail</summary>

- **Checks first.** The new configuration is checked before anything is stopped, as if the others were gone. A drive
  that is not mounted refuses the switch. Warnings are asked about then. The low RAM warning is left out, because the
  old servers still hold their memory; it is written in the log at the start.
- **Rendering servers** get one question for all of them: **Switch now**, **When the queue is done** or **Cancel**.
  Servers that are not rendering are stopped last, so they stay usable while you wait. One that starts to render
  meanwhile is waited for too.
- **Waiting** is shown on the configuration's row, in the header and in the tray menu, with **Cancel**.
- **The start** uses the settings of the moment you clicked. Drives and folders are read once more right before it.
- **What ends it.** **Cancel**, Stop, Force stop, Restart or Stop all on a server involved, the same from `rcl` or the
  control service, a new server in the way, a stopped one started again, deleting the configuration, and closing the
  launcher or signing out. **Stop when the queue is done** on a server in the way does not end it.
- **If it fails,** nothing is started. A server that does not stop within its waiting time plus 30 seconds is not
  forced; use **Force stop** and switch again. Servers already stopped stay stopped. The log and, while the window is
  hidden, a tray message say why.
- **One switch at a time.** Switch is not offered for **Least used GPU**, because the card is only picked at the start.

</details>

## ComfyUI on Windows

A configuration with **Runs in** set to **Windows** starts ComfyUI directly on Windows, with no `wsl.exe`. Two kinds of
install work: a folder with a virtual environment, and the official portable build.

> **Not tried yet** against a real ComfyUI on Windows with a GPU.

With **Python** empty, the launcher looks for these, in this order, and a **Found:** line under the field shows the
result:

1. `venv\Scripts\python.exe` in the ComfyUI folder
2. `.venv\Scripts\python.exe` in the ComfyUI folder
3. the portable build's `..\python_embeded\python.exe`, run with `-s` like the official `.bat` file

A path you type is used as given, absolute or relative to the folder.

| | On Windows |
| --- | --- |
| Works as for WSL | GPU choice, options read from that install, environment variables, log, status, crash restart, stop when idle, remote control, start with Windows |
| Hidden | The bash commands box, **Import from ~/.bashrc**, **WSL distro**, **Linux user** |
| Greyed out | **Keep running when the launcher closes** (its saved setting is kept): a Windows server always stops when the launcher closes or crashes |

<details>
<summary>Stop, restart from inside ComfyUI, and RAM</summary>

- **Stop** sends Ctrl+C to the server. After the waiting time from Preferences, the launcher ends it and every process it
  started, including the real Python behind a venv's `python.exe`.
- **When ComfyUI restarts itself** (for example **Restart** in ComfyUI-Manager), the launcher follows the new process: the
  log says "ComfyUI restarted itself", the server stays **Running**, and Stop still works.
- **RAM:** the status bar shows WSL RAM while any WSL server runs, and otherwise Windows RAM, labelled "RAM". When every
  configuration runs on Windows, it shows nothing until a server has run. The low-RAM
  warning and refusal before a start use Windows RAM for a Windows configuration.

</details>

## Servers that keep running

A configuration in WSL can keep its server running when the launcher closes or crashes; the launcher finds it again the
next time it opens with the same config file. Tick **Keep running when the launcher closes**. It is off by default and
applies from the next start.

- **WSL only.** For ComfyUI on Windows the box is greyed out ("Only for ComfyUI in WSL."), its saved setting is kept,
  and the server always stops with the launcher.
- **While the launcher is closed nothing looks after the server:** no crash restart, no idle stop, no notifications and no
  phone alerts. Its log in WSL keeps growing; it is moved to `comfyui.log.1` at each start.
- **Closing** the window says how many servers keep running. **Exit** leaves them on, **Stop all and exit** stops them.
  A stop or restart that waits for a server's queue is dropped then, and the question says so.
- **These stop them too:** **Stop all**, `rcl --stop-all`, `POST /stop-all`, and signing out of or shutting down Windows.
- **Not tested:** a distro in which no other WSL session is open. WSL may stop such a distro a while after the launcher
  has closed; the next launcher then reports the server as gone.

<details>
<summary>How such a server is started</summary>

- Its `wsl.exe` runs outside the launcher's job object, so it survives the launcher closing, crashing or being ended
  from Task Manager.
- Its output goes to a log file inside WSL:
  `~/.cache/rulz-comfy-launcher/<config hash>-<configuration id>/comfyui.log`. The hash is of the config file's full
  path, so two config files never share a folder. Only you can read the folder.
- A second `wsl.exe`, which ends with the launcher, follows that file. The log view, log files and the ready message
  therefore work as for any server.
- The first thing the server's script does, before the port check and the configuration's own commands, is write its
  process number, start time and WSL's boot id to a `pid` file in that folder. The server can be found and stopped from
  its first moment.
- If that `pid` file cannot be written, the start fails (exit code 97, with a line in the log) and ComfyUI is not
  started.
- The launcher lists such servers in `<config name>.detached.json` next to the config file. The entry is written before
  the server starts and completed with the run folder before its `wsl.exe` is started. If that cannot be saved, the
  server is not started. The entry is removed once the server is known to have ended.

</details>

<details>
<summary>What happens when the launcher opens again</summary>

Each listed server is **Checking** until the launcher knows whether it still runs. From the first moment it counts as
busy for starts, GPU and port checks, `rcl` and the control service. Nothing else is read from WSL for it meanwhile (no
RAM reading, no status, no log file).

| The check finds | Result |
| --- | --- |
| The same process (process number, start time and WSL's boot id all match) | It shows as **Running (detached)** again, with the last lines of its log, its status, Stop, crash restart and idle stop. With **Save the log of each run to a file** on, those last lines also start the new log file. |
| Its distro is not running (asking does not start WSL), or its process is gone | The entry is dropped. Its log says `'<name>' was not running any more when the launcher started.` and one tray message says the same. |
| WSL's list of running distros cannot be read, or holds a name that is not a registered distro | The server is checked anyway. That may start its distro. |

**Its configuration was deleted meanwhile:** it has no line in the list, but `rcl --status` and `GET /status` show it as
`<name> (configuration deleted)`, the tray tip as `<name> (detached, configuration deleted)`, and a tray message says so.
**Stop all** stops it, as does `rcl --stop` (or `POST /stop`) with its name or id. It is never stopped by itself.

</details>

<details>
<summary>Stopping, in detail</summary>

- **Stop** pressed while the run folder is still being prepared (before anything is started) waits, as "Stopping", until
  that step has ended, so a new start cannot overlap it.
- **Stop** or **Force stop** pressed while the server is "Checking" is carried out once the check says it runs. Force
  stop also sends SIGKILL at once (the process is checked first, as for every signal). If the launcher closes before
  that, the server keeps its entry and its log says so.
- Such a server may be rendering while it is "Checking", so Stop, Restart and Stop all look at its queue first and
  ask when it is busy. Stop and Restart can only wait for the queue once the check is done; with Stop all it can wait
  at once.
- **Now, and queue the jobs again** (when **Restart** asks) is offered once the check is done. Jobs that an earlier launcher
  saved and did not queue again are shown in the header.
- If a stop finds the process still there after every step, the launcher sends SIGKILL again and checks again later,
  each time a little later. Force stop stays possible.
- After **Exit**, the servers left running get no crash restart or idle stop from that moment on, also while the others
  are still stopping. Exit still waits for one you asked to stop.
- If such a server ends while the launcher runs and its exit code cannot be known (it was re-attached and Windows could
  not give the old `wsl.exe` back), the log and a tray message say so. It is not restarted, because nothing shows that
  it crashed.
- Its `wsl.exe` ending does not count as the server ending: the launcher checks the process first. When `wsl.exe` itself
  failed (exit code -1), that is not a crash either, so nothing is restarted.

</details>

## Files

| Path | Content |
| --- | --- |
| `%APPDATA%\RulZ ComfyUI Launcher\config.json` | Configurations and preferences, including the theme. A damaged file is kept as `config.unreadable-<time>.json`. |
| `%APPDATA%\RulZ ComfyUI Launcher\config.startreports.json` | The custom node names of each configuration's last start (named after the config file). |
| `%APPDATA%\RulZ ComfyUI Launcher\catalogs.json` | The option lists read from your ComfyUI installs. |
| `%APPDATA%\RulZ ComfyUI Launcher\error.log` | Details of unexpected errors, if any happened. Also what a quiet start (`--minimized`, `--autostart`) could not show in a box. |
| `%APPDATA%\RulZ ComfyUI Launcher\config.alerts.json` | The phone alert channels (named after the config file); readable only by your Windows user. |
| `%APPDATA%\RulZ ComfyUI Launcher\config.control-token` | The token of the control service (named after the config file, so a `--config` launcher has its own). Made when the service is first switched on; readable only by your Windows user. |
| Inside WSL, `~/.cache/rulz-comfy-launcher/` | One folder for each server that keeps running: its start script, `pid` file and `comfyui.log`. |
| Startup folder (`shell:startup`), `RulZ ComfyUI Launcher.lnk` | The sign-in shortcut from Preferences. A launcher with `--config` uses a name with a short code after it. |
| `%APPDATA%\RulZ ComfyUI Launcher\config.detached.json` | The servers that keep running when the launcher closes (named after the config file). Readable only by your Windows user. A damaged file is renamed to `config.detached.unreadable-<time>.json` and reported. |
| `%APPDATA%\RulZ ComfyUI Launcher\config.rescue-*.jobs` | Jobs saved by **Now, and queue the jobs again** that are not dealt with yet. Readable only by your Windows user. |
| `%APPDATA%\RulZ ComfyUI Launcher\logs\` | Log files of the configurations that have **Save the log of each run to a file** on, one folder for each. It sits next to the config file, so a launcher started with `--config` has its own. |

> **If `config.json` cannot be read at start** because another program holds it or its drive is not there, it is left as
> it is. The launcher shows a default configuration and saves nothing over the file. Close the launcher and start it again
> once the file can be read.

The other files are treated the same way: each is read again for about a second, and one that stays locked is never
replaced. The launcher says what is off until the next start: the servers that keep running, phone alerts (a tray message
says so), the control service or the saved jobs.

## Code layout

<details>
<summary>What each file does</summary>

| File | Role |
| --- | --- |
| `main.pyw`, `rulz_comfy_launcher/app.py` | The start: command line, one launcher per config file, the error log. |
| `rulz_comfy_launcher/model.py` | Configurations, preferences, the config file. |
| `rulz_comfy_launcher/options.py`, `builtin_catalog.json` | The option catalog and its categories, and the list used until your own ComfyUI has been read. |
| `rulz_comfy_launcher/command.py` | Command line building, checks, the bash launch script. |
| `rulz_comfy_launcher/instance.py` | Running instances: start, stop, restart, the start queue. |
| `rulz_comfy_launcher/detached.py`, `detachedrun.py`, `winproc.py` | Servers that keep running when the launcher closes: the instance, the re-attach check, the record file and scripts, and the Windows process lookup. |
| `rulz_comfy_launcher/winlaunch.py`, `wininstance.py`, `winmem.py` | ComfyUI on Windows: finding the folder and Python, the running instance, the Windows RAM reader. |
| `rulz_comfy_launcher/ctrlc.py` | The helper that sends Ctrl+C to a server on Windows. |
| `rulz_comfy_launcher/privatefile.py`, `sysexe.py`, `configdir.py` | Files only your Windows user can read, full paths of Windows programs, the default config folder. |
| `rulz_comfy_launcher/wsl.py`, `gpus.py`, `winjob.py` | `wsl.exe` helpers, GPU monitor, Windows job object. |
| `rulz_comfy_launcher/textstream.py` | Terminal-style handling of process output. |
| `rulz_comfy_launcher/notify.py`, `wslmem.py`, `logfile.py` | Tray messages, the WSL RAM reader, log files. |
| `rulz_comfy_launcher/comfyapi.py`, `idle.py` | Reads a running server's queue and GPU memory over its HTTP API and notices a server that stops answering; the idle-time logic. |
| `rulz_comfy_launcher/jobs.py` | The finished jobs: reading ComfyUI's two answer formats, what is new, when a queue has finished, how often a failure is told. |
| `rulz_comfy_launcher/afterqueue.py`, `awake.py` | Which servers are rendering, what waits for their queue and when the queue counts as done; keeping the PC awake. |
| `rulz_comfy_launcher/startreport.py`, `folders.py` | Reads the custom node table and keeps the names of the last one; where ComfyUI's folders are. |
| `rulz_comfy_launcher/startcheck.py`, `ui/drive_check.py` | The drive and folder check: the reading in WSL or Windows and what it means; its place in the window. |
| `rulz_comfy_launcher/control.py`, `ipc.py`, `pipename.py`, `rcl.py` | The one command handler behind `rcl` and the control service, the local pipe between the launcher and `rcl`, the pipe name rule, and the `rcl` program (`rcl_main.py` starts it). |
| `rulz_comfy_launcher/alerts.py`, `ui/alerts_ui.py` | Phone alerts: the channels, the private file and the sending; what the window's events send and the dialog. |
| `rulz_comfy_launcher/httpcontrol.py` | The HTTP control service on `127.0.0.1` and its token file. |
| `rulz_comfy_launcher/switcher.py`, `ui/switch.py`, `ui/server_menu.py` | **Switch to this server**: what is in the way and the order of the steps; its place in the window; the menus of a configuration. |
| `rulz_comfy_launcher/rescue.py`, `rescuehttp.py`, `ui/queue_rescue.py` | **Now, and queue the jobs again**: the file of saved jobs and the order of the steps; the requests to the server; its place in the window. |
| `rulz_comfy_launcher/startup.py` | The Startup shortcut (make, remove, read) and the wait for WSL at sign-in. |
| `rulz_comfy_launcher/ui/` | The window. `ui/theme.py` holds the RulZ colours for the dark and light theme (logo red `#ED000D`), `ui/render_guard.py` protects running renders, `ui/stop_dialogs.py` has its questions, `ui/report_ui.py` shows the start-up report, `ui/folder_menu.py` is the **Open folder** menu. |
| `rulz_comfy_launcher/assets/` | The RulZ logo and app icon (see [LOGO-NOTICE.md](LOGO-NOTICE.md)). |
| `rulz_comfy_launcher/scripts/introspect_args.py` | Runs in ComfyUI's own Python (in WSL or on Windows) and lists its options. |
| `tests/` | Unit tests: `python -m pytest -q`. |
| `tools/smoke_test.py` | Starts and stops a fake server inside WSL to check the process handling: `python tools/smoke_test.py`. |

</details>

## Limits

- Only configurations in WSL with **Keep running when the launcher closes** survive the launcher. A server on
  Windows always stops with it.
- ComfyUI on Windows has not been tried yet against a real install with a GPU.
- All WSL distros share one set of network ports, so two instances cannot use the same
  port even in different distros.
- The launcher warns about low WSL RAM but cannot stop WSL from running out. Two instances that
  each load large models can use more memory than WSL has (`memory=` in `.wslconfig`), which
  stops the whole WSL machine and every server in it.
- A crash restart brings the server back, not the work it was doing.
