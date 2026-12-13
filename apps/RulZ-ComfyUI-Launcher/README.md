# RulZ ComfyUI Launcher

A Windows app that starts and stops ComfyUI servers running inside WSL. Each saved
configuration has its own port, GPUs, ComfyUI options and environment, and several
configurations can run at the same time. Part of the RulZ AI Tools family.

**[Download](https://github.com/speedyrulz/RulZ-AI-Tools-Suite/releases)** (or install it from the [RulZ AI Tools Suite](https://github.com/speedyrulz/RulZ-AI-Tools-Suite) launcher, under **ComfyUI**) · **[Wiki: guides, FAQ and troubleshooting](https://github.com/speedyrulz/RulZ-AI-Tools-Suite/wiki/ComfyUI-Launcher)**

| Dark (default) | Light |
| --- | --- |
| ![Settings of a configuration in dark mode](docs/screenshots/01-settings-dark.png) | ![The same in light mode](docs/screenshots/02-settings-light.png) |

![The log of a configuration](docs/screenshots/03-log.png)

<sub>Screenshots show made-up configurations, graphics cards and log text.</sub>

## What it does

- **Configurations.** Create, duplicate, reorder and delete configurations. Changes are
  saved as you make them. Tick the ones that belong together and start them all with
  **Start checked**, or start and stop each one on its own.
- **GPU selection.** Pick one or more GPUs by name, all GPUs, CPU only, or **Least used GPU**,
  which picks the allowed card with the most free memory each time the server starts. With
  several GPUs you choose which one is the primary card (`cuda:0` inside ComfyUI). Live memory
  use, load and temperature of every card are shown.
- **ComfyUI options.** Every command line option of your ComfyUI is listed with its help
  text, grouped by topic and searchable. Options that exclude each other (for example
  `--highvram` and `--lowvram`) switch each other off. The list is read from your own
  ComfyUI install, so it stays correct after an update.
- **Environment.** Set environment variables and bash commands that run before ComfyUI
  starts. **Import from ~/.bashrc** finds the variables your terminal sets (CUDA paths
  and the like) and adds them, because a server started from the launcher does not read
  `~/.bashrc`.
- **Log per instance,** shown the way a terminal shows it (progress bars update in place).
  Error lines are drawn in red. Search the log with **Ctrl+F** (Enter and Shift+Enter move to
  the next and previous match), **Save log...** writes what it shows to a text file, and a
  configuration can also write each run to a log file on its own (see below).
- **Restart if it crashes.** A configuration can start its server again by itself when the
  server ends with an error, up to a number of times within a time window you set. It never
  restarts after a Stop you pressed, after a clean exit, or when a start check failed (folder,
  Python, port, GPU). A restart uses the settings the server was started with, and it is
  refused (with the reason in the log) when a normal start would have asked a question: a
  conflict on a port or GPU, an option error, or low WSL RAM.
- **Server status.** While a server runs, the list shows what it is doing, for example
  "2 running · 5 waiting · 14.2 GB", read from the server's own queue every 5 seconds (every
  15 seconds while the window is hidden in the tray). The header of the selected server adds, for
  each card, how much memory this server holds and how much of the card is free. These are
  different numbers: the first is what this server's PyTorch has reserved, the second is the
  whole card.
- **Not responding.** If a server that has answered before stops answering for three reads in a
  row, its state becomes "Not responding" (yellow, not red) and the log says so. It may only be
  busy loading a large model, so the launcher never stops it for this.
- **Stop when idle.** A configuration can stop its server by itself when its queue has been empty
  for the number of minutes you set. One minute before, the log and the status bar warn you.
  It uses the normal stop (Ctrl+C first), and never stops a server that does not answer or whose
  state cannot be read. Off by default.
- **Notifications.** Messages in the notification area when a server is ready, crashes or is
  restarted, stops, or when WSL RAM runs low. Each kind can be switched on or off in
  Preferences; they need the notification area.
- **WSL RAM.** The status bar shows how much RAM WSL has available while a server is active,
  and turns red with the word "low" under the limit set in Preferences. Before a start, the
  launcher also warns when WSL is low on RAM.
- **Log files.** With **Save the log of each run to a file** ticked, each run of a configuration
  is written to a file in the `logs` folder, split by size, with the newest files kept.
  **Open log folder** on the Log tab opens it.
- **Checks before starting:** a port used twice, a port that another program already
  uses, options that conflict, missing values, and two configurations on the same GPU
  (a warning you can accept).
- **Clean stop.** Stop sends Ctrl+C to ComfyUI. If it has not stopped after the waiting
  time, the launcher forces it.
- **RulZFlow page.** A configuration can open the RulZFlow page of its server instead of
  ComfyUI's own page. This needs the RulZFlow extension on that ComfyUI; see the settings table.
- **Dark and light theme.** Black and red by default, or white and red, like the other RulZ
  apps. Switch with the button at the bottom left (or Ctrl+Shift+L, or in Preferences); it takes
  effect at once and is remembered.

## Requirements

- Windows 10 or 11 with WSL 2 and a distro that has ComfyUI installed.
- NVIDIA driver on Windows (for `nvidia-smi`) if you want GPU selection.
- To run from source: Python 3.10 or newer and `python -m pip install -r requirements.txt`.

## Running it

- Installed from the RulZ AI Tools Suite launcher (under **ComfyUI**), or download
  `RulZ-ComfyUI-Launcher-v<version>-win64.zip` from the suite's Releases page, unzip it anywhere
  and double-click `RulZ ComfyUI Launcher.exe`. Keep the folder together.
- Built yourself: `dist\RulZ ComfyUI Launcher\RulZ ComfyUI Launcher.exe` (see below).
- From source: double-click `Launch.cmd`, or run `pythonw main.pyw`.

`--config <file>` uses another config file, which gives you a second, separate launcher.

## Building the .exe

```powershell
.\build.ps1 -Test
```

The script makes its own `.venv`, installs the requirements and PyInstaller into it, and builds
the folder `dist\RulZ ComfyUI Launcher`. With `-Test` it runs the tests first (always on in
GitHub Actions, where a failing test stops the release). To run the tests on their own:
`python -m pip install -r requirements-dev.txt`, then `python -m pytest -q tests`.

## Settings of a configuration

| Field | Meaning |
| --- | --- |
| WSL distro | The distro ComfyUI lives in. "Default distro" is what plain `wsl` opens. |
| ComfyUI folder | Linux path of the folder that holds `main.py`, for example `~/ComfyUI`. |
| Python | The interpreter that runs `main.py`: a path inside the ComfyUI folder (`venv/bin/python`), a full path, or a command name. If an `activate` script sits next to it, the virtual environment is activated first. |
| Port, Listen on | `--port` and `--listen`. |
| Linux user | Leave empty for the distro's default user. |
| GPUs | Selected GPUs (`--cuda-device`), all GPUs (nothing is passed), CPU only (`--cpu`), or the least used GPU: the allowed card with the most free memory, picked at each start (tick cards to limit the choice, none to allow every card). |
| ComfyUI options | Tick an option to pass it. Options with a value have a field next to them. |
| Environment | `NAME` and value pairs, applied from top to bottom. `$NAME` and `${NAME}` are replaced by bash, so `$CUDA_HOME/bin:$PATH` works. Everything else is literal; write `\$` for a dollar sign. |
| Commands to run first | Bash lines run in the ComfyUI folder after the environment is set. |
| Extra arguments | Added at the end of the command, as you would type them in a terminal. |
| Restart if it crashes | Starts the server again when it ends with an error: at most the number of restarts you set within the minutes you set. Off by default. |
| Stop when idle for | Stops the server with a normal stop (Ctrl+C) after its queue has been empty for this many minutes (1 to 1440; ticking it starts at 30). Never stops a server that does not answer or whose state is unknown. The value the server was started with is used, so an edit applies from the next start. Off by default. |
| Save the log of each run to a file | Writes each run's output to `logs\<configuration name>\` next to `config.json`. Off by default. |
| Open the RulZFlow page instead of ComfyUI's | Opens `<server address>/rulzflow/` instead of ComfyUI's own page, both when the server is ready and from **Open in browser**. Takes effect at once, without a restart. If the server has no RulZFlow extension, ComfyUI's normal page opens and the status bar says why. |

The **Command** box always shows what will run.

## Preferences

| Setting | Meaning |
| --- | --- |
| Notify when a server is ready, crashes or is restarted, stops, or when WSL RAM runs low | Which tray messages to show. Only the crash message is on by default. |
| Warn when WSL RAM available is below | A percentage of WSL's RAM (default 10). It drives the red state of the RAM readout, the warning before a start, the refusal of an automatic restart, and the RAM message. |
| Log files: start a new file after, keep the last | Size of one log file in MB (default 20) and how many files are kept for each configuration (default 10). |
| Pause between simultaneous starts | Also the pause between automatic restarts of several servers that crashed together. |

## How GPU selection works

The launcher identifies cards by their UUID, read from the Windows `nvidia-smi`. When an
instance starts, the launch script looks the UUIDs up in WSL's own `nvidia-smi`, sets
`CUDA_DEVICE_ORDER=PCI_BUS_ID`, and passes the matching numbers to `--cuda-device`.

This matters because CUDA's default numbering ("fastest card first") is not the numbering
`nvidia-smi` shows, so a hand-typed `--cuda-device 1` can mean a different card than
"GPU 1" in `nvidia-smi`. Picking by name removes that guesswork. The log of every start
says which card each number is, for example `GPU 1 (PCI bus order): NVIDIA GeForce RTX 4060 Ti`.

The numbers in the **Command** box are therefore `nvidia-smi` numbers. They can differ
from the number you would type by hand for the same card.

**Least used GPU.** This choice does not fix a card in the configuration. Each time you start the
server, the launcher reads the live memory of the cards (the same readings as the status bar),
picks the allowed card with the most free memory, and writes which card and why into the log.
A server that has just started has not loaded its models yet, so its card still looks free. For
that reason the cards used by the servers this launcher already runs, and the cards picked earlier
in the same **Start checked**, count as taken; a taken card is only picked when every allowed card
is taken, and then the usual "same GPU" warning appears. Several servers started together therefore
spread over the cards. If no card can be picked (no readings, or none of the allowed cards is
present), the start is refused with the reason. The **Command** box shows "(picked at start)".
A crash restart keeps the card the server was started with.

## How instances are run

- Each instance is one `wsl.exe` process with ComfyUI attached to it. They live and end
  together, so instances belong to the launcher: **closing the launcher stops them.**
  Closing the window while something runs asks whether to stop everything or keep the
  launcher running in the notification area. To always keep it there instead, tick
  **Closing the window keeps the launcher in the tray** in Preferences (or **Close to tray**
  in the tray icon's menu); then the close button only hides the window, and **Exit** in the
  tray menu quits.
- If the launcher crashes or is ended from Task Manager, Windows ends the `wsl.exe`
  processes and WSL ends the ComfyUI servers. Nothing is left running without an owner.
- Stop sends SIGINT (Ctrl+C) to ComfyUI and everything it started. After the waiting time
  from Preferences it sends SIGTERM, then SIGKILL.
- A ComfyUI that was started somewhere else (for example from a terminal) is never touched.
  If it uses a configuration's port, the launcher shows "Port in use (not started here)"
  and refuses to start a second server on that port.

## Files

| Path | Content |
| --- | --- |
| `%APPDATA%\RulZ ComfyUI Launcher\config.json` | Configurations and preferences, including the theme. |
| `%APPDATA%\RulZ ComfyUI Launcher\catalogs.json` | The option lists read from your ComfyUI installs. |
| `%APPDATA%\RulZ ComfyUI Launcher\error.log` | Details of unexpected errors, if any happened. |
| `%APPDATA%\RulZ ComfyUI Launcher\logs\` | Log files of the configurations that have **Save the log of each run to a file** on, one folder for each. It sits next to the config file, so a launcher started with `--config` has its own. |

## Code layout

| File | Role |
| --- | --- |
| `rulz_comfy_launcher/model.py` | Configurations, preferences, the config file. |
| `rulz_comfy_launcher/options.py` | The option catalog and its categories. |
| `rulz_comfy_launcher/command.py` | Command line building, checks, the bash launch script. |
| `rulz_comfy_launcher/instance.py` | Running instances: start, stop, restart, the start queue. |
| `rulz_comfy_launcher/wsl.py`, `gpus.py`, `winjob.py` | `wsl.exe` helpers, GPU monitor, Windows job object. |
| `rulz_comfy_launcher/textstream.py` | Terminal-style handling of process output. |
| `rulz_comfy_launcher/notify.py`, `wslmem.py`, `logfile.py` | Tray messages, the WSL RAM reader, log files. |
| `rulz_comfy_launcher/comfyapi.py`, `idle.py` | Reads a running server's queue and GPU memory over its HTTP API and notices a server that stops answering; the idle-time logic. |
| `rulz_comfy_launcher/ui/` | The window. `ui/theme.py` holds the RulZ colours for the dark and light theme (logo red `#ED000D`). |
| `rulz_comfy_launcher/assets/` | The RulZ logo and app icon (see [LOGO-NOTICE.md](LOGO-NOTICE.md)). |
| `rulz_comfy_launcher/scripts/introspect_args.py` | Runs inside WSL and lists ComfyUI's options. |
| `tests/` | Unit tests: `python -m pytest -q tests`. |
| `tools/smoke_test.py` | Starts and stops a fake server inside WSL to check the process handling: `python tools/smoke_test.py`. |

## Limits

- Instances do not survive the launcher: there is no "detach and re-attach later".
- All WSL distros share one set of network ports, so two instances cannot use the same
  port even in different distros.
- The launcher warns about low WSL RAM but cannot stop WSL from running out. Two instances that
  each load large models can use more memory than WSL has (`memory=` in `.wslconfig`), which
  stops the whole WSL machine and every server in it.
- A crash restart brings the server back, not the work it was doing.
