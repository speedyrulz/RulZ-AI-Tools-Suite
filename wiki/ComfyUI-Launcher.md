# RulZ ComfyUI Launcher

Starts and stops ComfyUI servers, whether ComfyUI is installed inside WSL or directly on Windows. Save a configuration for
each way you run ComfyUI (GPUs, port, options, environment), then start one or several with a click and watch their logs
in one window.

![The settings of a configuration](https://raw.githubusercontent.com/speedyrulz/RulZ-AI-Tools-Suite/main/catalog/comfyui-launcher/screenshots/01-settings.png)

## What it does

- **Configurations:** create, duplicate, reorder and delete them. Tick the ones that belong together and start them all
  with **Start checked**.
- **Switch to this server:** from the right-click menu or the tray, stop the servers that share a GPU or the port and
  start this one. It asks before a render is stopped. New in 2.7.0.
- **WSL or Windows:** each configuration has a **Runs in** choice: ComfyUI inside a WSL distro, or ComfyUI installed
  on Windows (a folder with a `venv` or `.venv`, or the portable build). New in 2.1.0.
- **GPUs by name:** pick one or more cards, all cards, CPU only, or the least used card at start. Memory use, load
  and temperature are shown live.
- **ComfyUI options:** every command line option of your own ComfyUI, with its help text, searchable.
- **Environment:** variables and bash commands that run before ComfyUI starts, with an import from `~/.bashrc`
  (the bash commands and the import are for ComfyUI in WSL only).
- **Browser:** opens ComfyUI when the server is ready, or the **RulZFlow page** instead if you tick that option.
- **Checks before starting:** a port used twice, a port another program already uses, options that exclude each other,
  missing values and two configurations on the same GPU (a warning you can accept).

<details>
<summary>More: stopping and restarting, notifications, phone alerts, logs and more</summary>

- **Clean stop:** **Stop** sends Ctrl+C to ComfyUI and forces it only after the waiting time in **Preferences**.
  **Force stop**, shown while it is stopping, skips the wait, and a server stopped before ComfyUI has started ends at once.
- **Asks before a render is stopped:** **Stop**, **Restart** and **Stop all** ask first when a server is rendering, and
  can wait until its queue is done. New in 2.3.0.
- **Restarts without losing the queue:** **Restart** can save the waiting jobs and queue them again on the restarted
  server. New in 2.9.0.
- **Keeps the PC awake** while a queue is running (can be switched off in **Preferences**). New in 2.3.0.
- **Start-up report:** "2 custom nodes failed to load" under the server's name, with the reasons, the slowest nodes
  and what is new. New in 2.5.0.
- **Open folder:** the Output, Input, Models or Custom nodes folder of a configuration, opened in Explorer. New in
  2.5.0.
- **Drive and folder check:** a start is refused when a folder is on a drive that is not mounted; a missing folder or
  little free space gives a warning. New in 2.6.0.
- **Crash restart:** a configuration can restart by itself after a crash, a set number of times.
- **Notifications:** Windows messages when a server is ready, crashes, is restarted or stops, and when WSL runs low on RAM.
- **Queue finished and job failed:** a message when a queue of a minute or more is done, and at once when a job
  fails; each finished job gets a line in the log. Jobs from RulZ Render count too, so both apps may show a message.
  New in 2.4.0.
- **Phone alerts:** a message through ntfy, Discord, a webhook or your own command when a server crashes, is not
  restarted, stops answering, a job fails or a queue has finished. Off by default. New in 2.8.0.
- **RAM:** how much RAM WSL has left (Windows RAM while only Windows servers run), next to the GPU readings, and a
  warning before a start when it is low.
- **Server status:** each running server shows its queue and the VRAM it holds, and **Not responding** when it
  stops answering.
- **Start with Windows:** opens the launcher in the tray at sign-in and, if you want, starts the checked
  configurations once WSL answers.
- **Remote control:** the `rcl` command and an optional HTTP control service on this PC only; see
  [Remote control](ComfyUI-Launcher-Remote-Control).
- **Keep running when the launcher closes:** a configuration's server can outlive the launcher; the next
  launcher finds it again. See [Servers that keep running](ComfyUI-Launcher-Keep-Running).
- **Stop when idle:** a configuration can stop its server after its queue has been empty for a set time.
- **Logs:** one per server, shown the way a terminal shows them, with search (Ctrl+F), error lines in red,
  **Save log...** and, if you want, a file for every run.
- **Dark or light:** black and red, or white and red, like the other RulZ apps.

</details>

## Start here

| If you want to… | Read |
| --- | --- |
| Install it and start your first server | [Getting Started](ComfyUI-Launcher-Getting-Started) |
| Know what a setting does, or open the RulZFlow page | [Configurations](ComfyUI-Launcher-Configurations) |
| Keep a server running after the launcher closes | [Servers that keep running](ComfyUI-Launcher-Keep-Running) |
| Start or stop servers from a script | [Remote control](ComfyUI-Launcher-Remote-Control) |
| Use ComfyUI from your phone | [ComfyUI Remote for Android](ComfyUI-Android-Remote) |
| Find your settings, or fix a problem | [Settings and Troubleshooting](ComfyUI-Launcher-Settings-and-Troubleshooting) |

## Requirements

- Windows 10 or 11 and a ComfyUI that is already installed: inside a WSL 2 distro, or on Windows itself (a folder
  with a `venv` or `.venv`, or the portable build). WSL 2 is only needed for configurations that run in WSL. The
  launcher installs neither.
- The NVIDIA driver on Windows (for `nvidia-smi`) if you want to pick GPUs.

## Links

- Source code: <https://github.com/speedyrulz/RulZ-AI-Tools-Suite/tree/main/apps/RulZ-ComfyUI-Launcher>
- Full technical README: [README](https://github.com/speedyrulz/RulZ-AI-Tools-Suite/blob/main/apps/RulZ-ComfyUI-Launcher/README.md#readme)
- Report a bug or request a feature: [Issues](https://github.com/speedyrulz/RulZ-AI-Tools-Suite/issues)
- License: MIT. The RulZ name and logo are excluded from it (see [LOGO-NOTICE](https://github.com/speedyrulz/RulZ-AI-Tools-Suite/blob/main/apps/RulZ-ComfyUI-Launcher/LOGO-NOTICE.md)).

## What's new

### 2.9.6

With three or more cards the bar at the bottom shortens names and bars instead of cutting off the temperatures; five or
more cards in a narrow window can still be cut. The bar shows **RAM** instead of "WSL RAM: no reading" when none of your
configurations runs in WSL. The empty row in **ComfyUI install** is gone.

### 2.9.5

Tab goes to the GPU choice that is ticked, and the arrow keys move between the choices. With several cards the same goes
for the **Primary** buttons.

### 2.9.4

**Fixes from an audit of the screens.** The restart and idle number boxes show their values again. Tab moves through the
window in the order you see it, the configuration list, option groups and GPU rows included. The Settings and Log tabs have
a clear focus ring, and more fields and buttons have names for screen readers. Text on selected rows and red buttons is
easier to read. Running instances are now called servers.

### 2.9.3

**Speed fix from an audit.** The drive check before a start does less work when you have several configurations.

### 2.9.2

**Fixes from an audit of the screens.** Tab leaves the table of environment variables, and tick boxes, arrows and settings
fields have names for screen readers.

<details>
<summary>Versions 2.9.0 to 2.9.1</summary>

### 2.9.1

**Fixes from an audit.**

- When a virus scanner or a backup holds one of the launcher's files for a moment at start, the launcher reads it again. Before, it could lose track of servers that keep running, switch phone alerts off without a word, or make a new control token, so saved scripts stopped working.
- If phone alerts are off because their settings could not be read, a tray message says so.
- The launcher no longer uses a little more memory every day while a server runs.

### 2.9.0

**Restart and keep the queue.**

- When **Restart** asks, **Now, and queue the jobs again** saves the waiting jobs, restarts the server and queues them again in the same order; a tick box adds the running job.
- If the restart fails or the launcher is closed, the header offers the saved jobs with **Queue again** and **Discard**.
- Jobs from RulZ Render, merges from RulZ Model Merger and paid API jobs cannot be saved; the box counts them first.

</details>

### Earlier versions

<details>
<summary>1.0.0 to 2.8.0</summary>

| Version | Highlights |
| --- | --- |
| **2.8.0** | **Phone alerts.** **Preferences** > **Phone alerts** > **Set up…** sends a message through ntfy, a Discord webhook, a JSON webhook or your own command when a server crashes, is not restarted again or stops answering, when a job fails and when a queue has finished, each with its own tick box, and a **Send a test** button. Only the server's name, counts, times, the node and error type and the exit code are sent. Off by default. |
| **2.7.0** | **Switch to this server.** Right click a configuration (or use its submenu in the tray) to stop the servers that share a GPU or the port with it and start it. A rendering server is asked about first: now, **When the queue is done**, or **Cancel**. The same menus have **Start**, **Stop**, **Restart** and **Open in browser**. |
| **2.6.0** | **Drive and folder check** before every start and restart. When a folder is on a drive that is not mounted (for example `/mnt/f` without drive F:), the start is refused and the message says what to do. A missing folder, or less free space than set in **Preferences** (20 GB, 0 is off), is a warning: a start by hand asks first, the others write it in the server's log. |
| **2.5.0** | **Custom node start-up report.** When custom nodes fail to load, a line under the server's name says how many. **Start-up report** beside the tabs shows the failed ones with their reasons, the 10 slowest, what is new since the last start and the total import time, with **Copy**. Lines about failed nodes are red in the log. **Open folder** beside the tabs opens the Output, Input, Models or Custom nodes folder, following `--base-directory` and the folder options; for ComfyUI in WSL, WSL finds the folder. |
| **2.4.0** | **Queue finished** and **job failed** messages. When a server's queue is done, a message says how it went, for example "Queue finished: 6 jobs, 1 failed, 2 h 10 min"; queues under a minute give none unless a job failed. A failed job is told at once, with the node and a short reason, at most one message a minute for each server. Both can be switched off in **Preferences** (on by default). The log gets a line for each finished job. Jobs from RulZ Render count too, so both apps may show a message. |
| **2.3.0** | **Asks before a render is stopped.** **Stop**, **Restart** and **Stop all** ask first when a server is rendering: now, **When the queue is done**, or **Cancel**. **Stop when the queue is done** is also in the small menu next to **Stop**. What waits is shown in the list and the header, with a **Cancel** button. A waiting restart uses the settings of the moment you clicked, and if it cannot be done, the old server keeps running. The question on closing the launcher names the servers that would lose their job. **Keep the PC awake while a queue is running** (**Preferences**, on by default): Windows does not go to sleep by itself during a render. `rcl` and the control service still stop at once, without asking. The notice about changed settings and the server's status now stand under the header, so the buttons fit in a small window. |
| **2.2.7** | Fixes from an audit. **Your configurations are safe when `config.json` cannot be read for a moment** (a backup or virus scanner holds it, a network drive is not back yet). The launcher tries again for a second, then leaves the file alone. Before, it could start empty and save over the file. **A double click on Stop** no longer forces the server to stop, and one on **Start** in the list no longer stops it again. **Preferences** scrolls, so **OK** and **Cancel** stay on screen on small or scaled displays. **`~/` in the extra arguments and option values** is your home folder in WSL. Before, ComfyUI made a folder named `~`. **Windows configurations:** quotes around a path pasted with "Copy as path" are dropped from option values too. **Graphics cards:** when `nvidia-smi` stops working, old readings are no longer shown as live. An `nvidia-smi.exe` in the folder the launcher is started from is no longer used. **Servers that keep running:** a failure of WSL itself no longer counts as a ComfyUI crash, so it is not restarted. **Smaller fixes:** **Re-read from ComfyUI** no longer stays greyed out when you change the folder while it reads, the list of WSL distros is asked for again if it failed, a server that sends odd or endless answers no longer blocks its status, and Ctrl+C ends `rcl` cleanly (exit code 130). Names that look like HTML are shown as typed. **From source:** needs only `PySide6-Essentials` now, and says so in a box when it is missing. |
| **2.2.6** | Small fixes. **Import from ~/.bashrc** keeps replaced variables where they are (rows that use them still come after). A start that fails on an option a new ComfyUI no longer has says so in the log, reads the option list again and is not crash-restarted. `rcl --stop` and `POST /stop` also stop a running server whose configuration was deleted. Windows configurations show a Windows example path, and a few texts no longer mention only WSL. |
| **2.2.5** | Less memory. With a very long log (**Log lines kept per instance** at 200,000), searching or saving it no longer needs 60 to 190 MB extra for a moment. Commands from **rcl** and the control service no longer leave a little memory behind each time. |
| **2.2.4** | A server that keeps running is shown as stopped about a second sooner after it ended, and the check on it starts no new process in WSL while it waits. |
| **2.2.3** | Faster. The window opens a little sooner, and option sections and other configurations open faster. The **log** no longer freezes on a large burst of output or on one enormous line without spaces (while a word of more than 50,000 characters is in the log, wrapped lines may break inside words), and searching a long log for something that is not in it is many times faster. Checking a server with hundreds of waiting jobs no longer makes the window stutter every few seconds. Windows servers start sooner, **Preferences** opens faster from the second time on when **Start with Windows** is set, and `rcl --wait` notices a change sooner. |
| **2.2.2** | Faster and lighter, nothing works differently. Switching between dark and light, the first letter typed in the option search, and switching between configurations of two installs with the same option list take a third of the time or less. **Memory that was never given back** now is: a little with every reading of Windows' RAM (about 120 MB a day while only Windows servers ran), with every opening of **Preferences**, with every remote control request and with every deleted configuration. `rcl` starts faster, and the check on a server that keeps running no longer starts new processes in WSL every second just to look at it. |
| **2.2.1** | Fixes from an audit. **Servers that keep running**: when the log reader stops and starts again, no lines are skipped or repeated, and the last lines (why it crashed) are shown when the server ended meanwhile; a ticked configuration whose old server turns out to be gone is now started at sign-in; `rcl --stop` and `--stop-all` no longer say "nothing runs" (exit code 0) when the closed launcher left a server running, but say so and end with 5. **Listen on** keeps every address when you type a space after a comma, and `::` alone opens `http://[::1]`. **Stop when idle** gives its one minute warning after the PC slept too. A graphics card that disappears leaves the list, so **Least used GPU** does not pick it. Log lines after a broken colour or title code are no longer lost. Also: pages open again after a cancelled Windows sign-out, an environment value still being typed is saved when you close the window, the window comes back maximized, a CPU server shows no GPU memory, status reads skip the system proxy, and a `config.json` saved with a BOM is read. |
| **2.2.0** | Testing without interrupting you: when a coding agent such as Claude starts the app to test it, it sets `RULZ_BACKGROUND=1`, and the window then opens minimized on the taskbar without taking the keyboard focus. Started the usual way, nothing changes. |
| **2.1.0** | **Runs in** (per configuration): **Windows** runs a ComfyUI installed on Windows, as a folder with a `venv` or `.venv` or as the portable build; **Python** can stay empty and is found. Old configurations stay in WSL. The bash commands, **Import from ~/.bashrc**, **WSL distro** and **Linux user** are hidden for Windows, and **Keep running when the launcher closes** is greyed out (a Windows server always stops with the launcher). The RAM bar and the low-RAM checks use Windows RAM for Windows configurations, and start at sign-in waits for WSL only when a ticked configuration runs in WSL. Not tried yet against a real Windows ComfyUI with a GPU. |
| **2.0.0** | **Keep running when the launcher closes** (per configuration, off by default): the server survives the launcher closing or crashing, and the next launcher re-attaches to it (status, log, Stop, crash restart and idle stop work again) after checking that it is really the same process; a server that is gone is reported in its log and the tray. Closing asks as before and says how many servers keep running (**Exit** leaves them, **Stop all and exit** stops them). While the launcher is closed nothing looks after them. See [Servers that keep running](ComfyUI-Launcher-Keep-Running). |
| **1.6.0** | **Start with Windows** (Preferences, off by default): a shortcut in your Startup folder opens the launcher in the tray at sign-in; **Then start the checked configurations** waits until their WSL distros answer, then starts them. **Remote control**: `rcl.exe` next to the launcher (`--status`, `--start NAME [--wait N]`, `--stop NAME`, `--stop-all`) and an optional HTTP control service on 127.0.0.1 with a token only your Windows user can read. A start nobody watches (remote, sign-in, crash restart) never opens a question: anything a normal start would warn about refuses it, with the reasons in the log. See [Remote control](ComfyUI-Launcher-Remote-Control). |
| **1.5.0** | **Server status**: the list shows each running server's queue and VRAM ("1 running · 5 waiting · 14.2 GB"), and the header the VRAM per card. **Not responding** (amber, with a log line and a tray message) when a server that answered before misses 3 answers in a row; it is never stopped for that. **Stop when idle for ... minutes** (per configuration, off by default): a normal stop after the queue has been empty that long, with a warning one minute before; time without answers never counts as idle. **Least used GPU**: a fourth GPU choice that picks, at start, the allowed card with the most free memory that the launcher's other servers do not use; **Start checked** spreads a batch over different cards. |
| **1.4.0** | **Restart if it crashes** (per configuration, off by default): at most 3 restarts in 10 minutes unless you change it, never after a **Stop**, a clean exit or a failed start check, and with the settings the server was started with. Several crashes at once restart one after the other, and a restart is skipped when something would normally ask you first (low RAM, two servers on one GPU). **Notifications** for ready, crash and restart, stopped and low WSL RAM, each switchable in **Preferences**. A **WSL RAM** bar next to the GPU readings while a server runs, and a warning in **Start anyway?** when RAM is low. The log gets search (Ctrl+F), error lines in red, **Save log...**, and **Save the log of each run to a file** with **Open log folder**. |
| **1.3.0** | The option list builds only the sections you open, so switching configurations is several times faster. While the window is in the tray, GPU readings pause and ports are checked less often. Signing out of Windows or shutting down saves the configuration and stops the servers cleanly instead of being held up by the tray or a question. Deleting a configuration no longer redraws the whole list. |
| **1.2.0** | Fixes and speed-ups from an audit. A config file that cannot be read is never saved over: if it cannot be set aside either, changes are not saved until it can. A config file of the wrong shape no longer stops the launcher from starting. Typing in the ComfyUI folder, Python, user or distro field no longer rebuilds the option list on every key (it follows 0.6 s after you stop typing), switching configurations builds it once, and **Move up/down** is faster. Selecting several GPUs on an older ComfyUI that takes only one is refused before the start, with an explanation. A newly typed port is checked at once. Repeated errors no longer open a pile of error boxes. |
| **1.1.1** | The buttons of the question shown when you close the launcher with instances still running (**Keep running in the tray**, **Stop all and exit**) are no longer cut off; every dialog's buttons are now as wide as their labels. |
| **1.1.0** | First version in the RulZ AI Tools Suite. A configuration can open the **RulZFlow page** instead of ComfyUI's own. Dark and light look, with the same colours, buttons and keyboard focus outline as the launcher, and its own icon. The current **Open the browser when the server is ready** setting is used when a server becomes ready, also if you changed it after pressing Start. Only one button per view is red: **Start**, or **Open in browser** while the server runs. |
| **1.0.0** | Before the suite: configurations, GPU selection, options from your own ComfyUI, environment, logs and close to tray. |

</details>
