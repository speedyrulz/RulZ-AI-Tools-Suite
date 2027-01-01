# Settings and Troubleshooting

## Preferences

- **Theme:** Dark or Light. The button at the bottom left and Ctrl+Shift+L switch it too.
- **Pause between simultaneous starts:** 3 s by default.
- **Wait for a clean stop:** how long a server gets after Ctrl+C before it is forced; 10 s by default.
- **Log lines kept per server:** 5000 by default (200 to 200000).
- **Closing the window keeps the launcher in the tray:** the close button hides the window, and **Exit** in the tray
  menu quits. While the window is in the tray, the GPU readings pause and ports are checked less often; both pick up
  again when you open the window.
- **Keep the PC awake while a queue is running** (on by default): Windows does not go to sleep by itself while a server
  renders or has jobs waiting. The screen can still turn off. It works only while the launcher runs, and a server that
  was rendering but has not answered for 2 hours no longer counts.

<details>
<summary>Notifications and warnings</summary>

- **Notifications:** when a server is ready, crashes or is restarted (on by default), stops, or when WSL RAM runs low.
  The crash setting also covers "is not answering" and "is not running any more" (a server that keeps running); the
  stopped setting also covers the warning before an idle stop. They need a notification area.
- **Notify when a queue has finished** and **Notify when a job fails** (both on by default): "Queue finished: 6 jobs,
  1 failed, 2 h 10 min" when a queue is empty for at least 15 seconds, and a message with the node and the reason when
  a job fails (at most one a minute for each server). A queue under a minute gives no message unless a job failed.
  Cancelled jobs do not count. Jobs from RulZ Render count too, so both apps may show a message.
- **Phone alerts** (off by default): **Set up…** opens the channels, see [Phone alerts](#phone-alerts).
- **Warn when a drive has less free than** (20 GB by default, 0 is off): for the drives a server writes to.
- **Warn when WSL RAM available is below** a percentage (10% by default): used for the RAM bar, the warning before a
  start, and to skip a crash restart. For a Windows configuration it is the share of Windows RAM.

</details>

<details>
<summary>Starting with Windows, the control service and log files</summary>

- **Start the launcher when I sign in to Windows** and **Then start the checked configurations**: a shortcut
  in your Startup folder (one per config file) that opens the launcher in the tray; with the second box, it also starts
  the ticked configurations.
  - It waits for WSL first (up to 2 minutes), only when a ticked configuration runs in WSL. If WSL does not answer, the
    WSL configurations are not started; Windows ones still are.
  - One that would have needed a question (low RAM, two servers on one GPU, a port in use), or whose drive is not
    mounted, is not started; a tray message and its log say why. A missing folder or little free disk space is only
    written in its log.
- **Control service:** an HTTP service on 127.0.0.1 for scripts, off by default, with its port (8799) and token; see
  [Remote control](ComfyUI-Launcher-Remote-Control).
- **Log files:** start a new file after a size (20 MB) and keep the last files of each configuration (10).

</details>

## Phone alerts

**Preferences** > **Phone alerts** > **Set up…**: add a channel, choose where it sends, tick what it tells you about,
press **Send a test**, then **Save**. New in 2.8.0.

- **ntfy:** install the ntfy app on your phone, subscribe to a topic and enter the address with that topic, for example
  `https://ntfy.sh/<your topic>`. **On ntfy.sh the topic name works like a password:** anyone who knows it can read
  your messages, so make it long and hard to guess. An access token is only needed for a protected topic.
- **Discord webhook:** in Discord, open the channel's settings, **Integrations**, **Webhooks**, make a webhook and copy
  its URL.
- **JSON webhook:** an address that accepts a POST with `title`, `text` and `event`.
- **Your own command:** a program with its arguments, for example
  `powershell -NoProfile -ExecutionPolicy RemoteSigned -File C:\Tools\alert.ps1`. It reads the
  message from the variable `RULZ_ALERT_MESSAGE` (also `_EVENT`, `_SERVER`, `_TITLE`, `_JOBS`, `_FAILED`, `_SECONDS`,
  `_NODE_TYPE`, `_ERROR_TYPE`, `_EXIT_CODE`, `_TRIES`). Programs that do not read their arguments as code can also
  take `{message}`, `{server}`, `{title}` and `{event}`. What it starts may finish too; after 30 seconds whatever is
  left is ended.

**Sent:** the server's name, counts, how long a queue took, the node and error type, the exit code and the number of
restart tries. **Not sent:** prompts, file paths, addresses or error texts. A server you stop yourself sends nothing.

Each channel is sent to on its own. A message is tried again only when it certainly did not arrive; when that is not
known, the server's log says it "may not have been sent".

Alerts are sent only while the launcher runs, and one from just before you close it may be lost. At most 10 go out in
10 minutes (3 more for a server that is given up on), and "not answering" once in 15 minutes for each server.

## Where things are kept

| Path | Content |
| --- | --- |
| `%APPDATA%\RulZ ComfyUI Launcher\config.json` | Configurations and preferences. A damaged file is kept as `config.unreadable-<number>.json` |
| `%APPDATA%\RulZ ComfyUI Launcher\config.startreports.json` | The custom node names of each configuration's last start, for "new since the last start" |
| `%APPDATA%\RulZ ComfyUI Launcher\catalogs.json` | The option lists read from your ComfyUI installs |
| `%APPDATA%\RulZ ComfyUI Launcher\error.log` | Details of unexpected errors, if any happened |
| `%APPDATA%\RulZ ComfyUI Launcher\config.alerts.json` | The phone alert channels, readable only by your Windows user |
| `%APPDATA%\RulZ ComfyUI Launcher\config.control-token` | The control service's token, readable only by your Windows user (made when you switch the service on) |
| Your Startup folder, `RulZ ComfyUI Launcher.lnk` | The shortcut of **Start the launcher when I sign in to Windows** (another config file gets its own, with a code in the name) |
| `%APPDATA%\RulZ ComfyUI Launcher\config.detached.json` | The servers that keep running when the launcher closes (one entry each; removed when a server ends) |
| Inside WSL, `~/.cache/rulz-comfy-launcher/` | One folder per server that keeps running: its start script, process file and `comfyui.log` (readable only by you) |
| `%APPDATA%\RulZ ComfyUI Launcher\logs\<name> (<id>)\` | Log files of a configuration with **Save the log of each run to a file** on. Only the launcher's own files are cleaned up there. |

## Good to know

- **Exiting the launcher stops the servers it started,** except the ones that
  [keep running](ComfyUI-Launcher-Keep-Running). It asks first while something runs:
  - **Stop all and exit**
  - **Exit** (only when a server keeps running): leaves that one on
  - **Keep running in the tray** (when Windows offers a system tray)
  - **Cancel**
- If the launcher crashes or is ended from Task Manager, its other servers end with it.
- When you sign out of Windows or shut down, the launcher saves its configuration, sends Ctrl+C to all its servers (a
  forced stop after a few seconds) and closes without asking.
- **Stop** sends Ctrl+C to ComfyUI. After the waiting time from **Preferences** it sends a stronger stop, and the button
  reads **Force stop** while it waits.
- **Stop**, **Restart** and **Stop all** ask first when a server is rendering or has jobs waiting. **When the queue is
  done** waits until the queue has been empty for at least 15 seconds. The list and the header show that it waits, with
  **Cancel**. **Stop when the queue is done** in the small menu next to **Stop** does the same without a question.
- **Now, and queue the jobs again**, when **Restart** asks, saves the waiting jobs and queues them again. **Switch to this
  server** stops the servers that share a GPU or the port and then starts the one you chose.

<details>
<summary>Restarting without losing the queue, and switching servers</summary>

- A restart that waits for the queue uses the settings of the moment you clicked, not later edits; click **Restart**
  again to use newer ones. If a check fails when it is due, the old server keeps running, and the log and a tray message
  say why.
- **Now, and queue the jobs again**, when **Restart** asks, saves the waiting jobs, takes them off the server, restarts it
  and queues them again in the same order. The box lists what a restart always loses: jobs from RulZ Render, merges from
  RulZ Model Merger, jobs with paid ComfyUI API nodes, and jobs with a node or value the server does not describe
  clearly. The running job is only added when you tick it, and starts from the beginning.
- While the jobs are saved, **Cancel** puts them back and the server keeps running. The same happens when something is not
  certain, for example when the server answers too slowly; the log and the status bar say why. Close the launcher before
  the jobs are saved, and its question says which ones would be lost.
- Saved jobs are queued by themselves once, when the restarted server is ready. After a failed start, a crash, a **Stop** or
  an exit, the header shows them instead ("3 saved jobs") with **Queue again**, **Discard** and **Details**. A job that may
  have been rendered already is only queued again after a question that says so.
- A job that arrives while the server is stopping cannot be saved; the log says that one may have arrived. When ComfyUI
  hides its log (`--verbose WARNING` or higher), it is not noticed, the running job is always left to you, and you press
  **Queue again** yourself.
- One restart saves at most 1000 jobs or 64 MB. The jobs are in a file next to `config.json` that only your Windows user
  can read, until the last one is dealt with.
- **Switch to this server** (right click a configuration, or its submenu in the tray) stops the servers that share a GPU
  or the port and then starts it. It checks the new configuration first, and asks once when some of them are rendering.
  While it waits, the configuration's row, the header and the tray menu show it, with a way to cancel. If a server does
  not stop, nothing is started and you are told which one. It is not offered for **Least used GPU**.

</details>

- Waiting for a queue needs the launcher: exiting it or signing out of Windows drops what waits. If a server crashes
  while a stop waits, it is not restarted.
- ComfyUI on Windows (**Runs in**: **Windows**) has not been tried yet against a real install with a GPU. A Windows
  server always stops when the launcher closes or crashes.
- All WSL distros share one set of network ports, so two servers cannot use the same port, even in different distros.
- The launcher shows WSL's free RAM while a server runs and warns before a start when it is low, but it cannot stop
  servers from using more than WSL has, which stops the whole WSL machine. Set `memory=` in `.wslconfig` to give WSL more.

<details>
<summary>Status checks, servers started elsewhere and GPU numbers</summary>

- Crash restarts are counted while the launcher runs; exiting it resets the count.
- The launcher asks each running server for its status every 5 seconds (every 15 while the window is in the
  tray). **Not responding** often only means ComfyUI is busy loading a large model; the server is not stopped.
- A ComfyUI started somewhere else is never touched. The launcher shows **Port in use (not started here)** and does not
  start a second server on that port. **Open in browser** still works for it.
- GPU numbers in the **Command** box are `nvidia-smi` numbers. They can differ from the number you would type by hand,
  because CUDA sorts cards differently by default.

</details>

## Problems

| Problem | What to do |
| --- | --- |
| The normal page opens instead of RulZFlow | Read the status bar. "Not installed" means the extension is missing or ComfyUI was not restarted after installing it; "missing page files" means the extension's built page is not there. |
| RulZFlow opens but the page does not load | The server did not answer within 3 seconds. Check the **Log** tab, then use **Open in browser** again. |
| The log says ComfyUI does not know an option | It may have been removed by an update. Untick it under **ComfyUI options** (or remove it from **Extra arguments**) and start again. The launcher reads the option list again by itself, and does not crash-restart this failure. |
| No GPUs are listed | Install the NVIDIA driver on Windows, so that `nvidia-smi` works. If they were listed before, `nvidia-smi` has stopped answering: the driver may have crashed. |
| **Cannot start**: "Drive F: is not mounted in WSL" | Connect the drive. Then run `wsl --shutdown` in Windows (it stops everything in WSL) and start again. For a USB or network drive, run `sudo mkdir -p /mnt/f && sudo mount -t drvfs F: /mnt/f` in WSL. A configuration that mounts the drive in its bash commands only gets a warning; the launcher cannot see a mount inside a script file, so write the mount command itself there. |
| **Cannot start**: "Drive F: does not exist" | A Windows configuration uses a folder on a drive that is not there. Connect it, or change the folder. |
| "The ... folder ... does not exist" or "is not a folder" | Check the path in the message and your folder options for a typing mistake, or make the folder. The server can still be started. |
| "Only ... is free on ..." | Free some space on that drive, or lower the limit in **Preferences**. The server can still be started. |
| A drive is missing but nothing was said | The check gives up after a few seconds, for example while WSL is still starting, and then says nothing. |
| Custom nodes failed to load | Click the line under the server's name, or **Start-up report** beside the tabs: it shows ComfyUI's reason for each. The full error is in the **Log** tab, in red. |
| There is no **Start-up report** button | ComfyUI printed no table of custom nodes (they are switched off, or there are none), the server has not reached that point yet, or it kept running while the launcher was closed. |
| **Open folder** says the folder does not exist | It is not created for you. ComfyUI makes the output folder when it saves its first file. Check the path in the message and your folder options. |
| A server fails at start | The **Log** tab has ComfyUI's own message. Check the folder and the Python path. |
| A Windows configuration says Python was not found | Look at the **Found:** line under **Python**. With the field empty, the launcher looks for `venv\Scripts\python.exe` and `.venv\Scripts\python.exe` in the ComfyUI folder, then `..\python_embeded\python.exe`. Check that **ComfyUI folder** is the one that holds `main.py` (for the portable build, the `ComfyUI` folder inside `ComfyUI_windows_portable`), or type the path of the Python. |
| **Stop** does not end a Windows server | The launcher sends Ctrl+C, and after the waiting time in **Preferences** it ends the server and every process it started. If it still shows as running, press **Force stop**, or end the Python process in Task Manager. |
| **Cannot start** says a port is already in use | A program that was not started from this launcher, probably another ComfyUI, holds the port. Stop that one, or pick another port. |
| **Start anyway?** lists warnings | Read them. They are things the launcher can start with but you may not want, such as two servers on one GPU. |
| "The config file could not be read. It was left as it is" | Another program holds the file, or its drive is not there. Your configurations are safe but not shown, and nothing is saved over the file. Close the launcher and start it again. |
| "The config file could not be read. It was kept as ..." | The file is damaged. The launcher keeps it as `config.unreadable-<number>.json` next to the new one and starts with a fresh configuration. If it cannot keep the file, changes are not saved until it can. |
| "A config file that was not there when the launcher started is there now" | The drive or folder of the config file came back late. Close the launcher and start it again to use that file. |
| "The launcher could not be loaded" (from source) | PySide6 is missing in the Python that started it. Run the command the box shows. |
| A server shows **Not responding** | Check its **Log** tab. A large model load can take a while; if it stays like that, **Stop** it. |
| A server does not stop although its queue is done | The queue must be empty for at least 15 seconds, and every new job or missed answer starts that again. While the window is in the tray the launcher looks every 15 seconds, so it takes a little longer. To stop it now, press **Stop**. |
| **Now, and queue the jobs again** is greyed out | The box says why: no job is waiting, none of them can be saved, the server does not answer now, or too many saved jobs are left from earlier restarts. |
| The header says "saved jobs" | They were saved at a restart and not queued again. Start the server and press **Queue again**, or **Discard** them. **Details** says why. |
| A few outputs are missing after a restart with the queue | The new server refused them, for example because a model or node is gone. The message after queueing says so. Fix it and queue that workflow again from the browser. |
| There is no **Queue finished** message | The queue ran for less than a minute without a failed job, its only job failed and that message was already shown, every job was cancelled, or the server ended first. Jobs that had finished before the launcher first looked are not counted. |
| The PC still goes to sleep during a render | Check **Keep the PC awake while a queue is running** in **Preferences**. It does not stop you, a closed laptop lid or a low battery from putting the PC to sleep. |
| Nothing started at sign-in | Read the tray message and the configuration's **Log** tab. "WSL did not answer" means a distro did not answer within 2 minutes (only the WSL configurations are then left out); otherwise the log says which check refused it. |
| `rcl` exits with 5 | The launcher could not be reached, is closing, or has a question open in its window. Answer it, or check that `rcl.exe` is from the same version. |
| A server that should keep running shows as gone | Its log and a tray message say "was not running any more when the launcher started". It ended while the launcher was closed (a crash, `wsl --shutdown`, a restart of Windows, or WSL stopping a distro nobody else used). Its own log is `comfyui.log` (and `comfyui.log.1`) in its folder under `~/.cache/rulz-comfy-launcher/` inside WSL. |
| "(configuration deleted)" in the status | A server that keeps running belongs to a configuration that is no longer in the list. **Stop all** stops it, as does `rcl --stop` with its name or id. |
| The control service stays off | Preferences shows why: the port is taken, the saved token could not be read because another program holds the file (it is never replaced; start the launcher again), or the token file could not be made readable only by you. Pick another port, or move the config to a folder of your own. |
| "The phone alert settings could not be read, so phone alerts are off" | Another program (a virus scanner, a backup) held the file at start. Start the launcher again. If it comes back, the file is damaged: set the channels up again in **Preferences**. |
| "The list of servers that keep running ... could not be read" | Another program held the file at start, so those servers are not looked after now. The list was left as it is: close the launcher and start it again. |
| Updating says the app is running | Exit it from its tray icon first. |
