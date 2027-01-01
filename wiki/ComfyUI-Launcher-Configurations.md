# Configurations

Changes are saved as you make them. If you change a setting that needs a restart while the server runs, the launcher
says so under the name.

> **Listen on** decides who can reach ComfyUI. `127.0.0.1` is this PC only. `0.0.0.0` opens it to every device on your
> network, and ComfyUI itself has no login.

| Field | Meaning |
| --- | --- |
| Name | The name of this configuration in the list on the left. |
| Runs in | **WSL** (ComfyUI inside a WSL distro) or **Windows** (ComfyUI installed on Windows). Configurations made before 2.1.0 run in WSL. See [Windows or WSL](#windows-or-wsl). |
| WSL distro | The distro ComfyUI lives in. "Default distro" is what plain `wsl` opens. WSL only. |
| ComfyUI folder | WSL: the Linux path of the folder that holds `main.py`, for example `~/ComfyUI`. Windows: a Windows path such as `C:\ComfyUI` (**Browse** picks it); for the portable build, the `ComfyUI` folder inside `ComfyUI_windows_portable`. |
| Python | WSL: a path inside the ComfyUI folder (`venv/bin/python`), a full path, or a command name. An `activate` script next to it is run first. Windows: leave it empty to find it (see below), or type a path, absolute or relative to the folder, which is used as given. |
| Port | `--port`. Default 8188. |
| Listen on | `--listen`. Default `127.0.0.1`. Separate several addresses with commas. |
| Linux user | Leave empty for the distro's default user. WSL only. |
| Open the browser when the server is ready | Opens the page once the server accepts connections. |
| Open the RulZFlow page instead of ComfyUI's | See below. |
| Restart if it crashes | Off by default. Starts the server again when it ends by itself with an error, at most the number of times you set within the minutes you set (3 in 10 by default). See [When a server restarts](#when-a-server-restarts). |
| Keep running when the launcher closes | Off by default, WSL only. The next launcher finds the server again. See [Servers that keep running](ComfyUI-Launcher-Keep-Running). |
| Save the log of each run to a file | Off by default. Writes each run's log to its own file; see [Settings and Troubleshooting](ComfyUI-Launcher-Settings-and-Troubleshooting). |
| GPUs | **Selected GPUs** (`--cuda-device`), **All GPUs** (nothing is passed), **CPU only** (`--cpu`) or **Least used** (see below). With several cards, choose the **Primary** one. |
| Stop when idle for | Off by default. Stops the server with a normal stop (Ctrl+C) after its queue has been empty for this many minutes (1 to 1440), with a warning one minute before (not when it is set to 1). Time without an answer never counts as idle. A change applies from the next start. |
| ComfyUI options | Tick an option to pass it. On Windows, quotes around a pasted path are dropped. Options that exclude each other (for example `--highvram` and `--lowvram`) switch each other off. You can search the list and show only the ticked ones. **Re-read from ComfyUI** asks your install which options it has: use it after updating ComfyUI. |
| Environment | Names and values, applied from top to bottom. In WSL, `$NAME` and `${NAME}` are replaced by bash; write `\$` for a literal dollar sign. On Windows every value is literal: `%NAME%` and `$NAME` are not replaced. **Import from ~/.bashrc** adds the variables your terminal sets (CUDA paths and the like), because a server started from the launcher does not read `~/.bashrc`. A variable that is already in the table gets the new value where it is; only new ones are added at the end. |
| Commands to run first | Bash lines run in the ComfyUI folder after the environment is set. WSL only. |
| Extra arguments | Added at the end of the command, split into words as in a terminal. In WSL a word that starts with `~/` is your home folder, here and in option values. Other shell features (`$NAME`, `*`) are passed as text. |

The **Command** box shows what will run (inside WSL, or on Windows), with a **Copy** button.

## Open folder

**Open folder**, beside the tabs, opens the **Output**, **Input**, **Models** or **Custom nodes** folder of the
selected configuration, running or not. It follows ComfyUI's rules: `--output-directory`, `--input-directory` and
`--models-directory` first, then `--base-directory`, then the ComfyUI folder. Custom nodes follow `--base-directory`
only. **Extra arguments** count too, and the last one wins. A running server's folders are those it was started with.

## When a server restarts

With **Restart if it crashes**, a restart uses the settings the server was started with. It never happens after:

- a **Stop** you pressed,
- a clean exit,
- a start check that failed (folder, Python, port, GPU),
- a start that failed on an option ComfyUI does not know (the log names it).

It is skipped when something would normally ask you first: low RAM, two servers on one GPU, or a warning from the
checks. The drive and folder check is different: a drive that is not mounted refuses the restart, while a missing folder
or little free disk space is only written in the log.

## Windows or WSL

**Runs in** says where ComfyUI is installed. **WSL** is what the launcher did before 2.1.0, and old configurations
stay on it. **Windows** starts a ComfyUI installed on Windows itself, with no `wsl.exe`.

- **Finding Python.** With **Python** empty, the launcher looks for `venv\Scripts\python.exe`, then
  `.venv\Scripts\python.exe` in the ComfyUI folder, then the portable build's `..\python_embeded\python.exe`, which
  it runs with `-s`, like the official `.bat` file. A **Found: ...** line under the field shows what it found.
- **Same as WSL:** GPU choice (by name, all, CPU or least used; cards are matched by their UUID through the Windows
  `nvidia-smi`), options read from that install, environment variables, log, status, crash restart, stop when idle,
  remote control and start with Windows.
- **Not for Windows:** the bash commands box, **Import from ~/.bashrc**, **WSL distro** and **Linux user** (all
  hidden), and **Keep running when the launcher closes** (greyed out).
- **Stop** sends Ctrl+C to the server. After the waiting time in **Preferences**, the launcher ends it and every
  process it started, including the real Python behind a venv's `python.exe`.
- When ComfyUI restarts itself (for example **Restart** in ComfyUI-Manager), the launcher follows the new process:
  the log says "ComfyUI restarted itself", the server stays **Running**, and Stop still works.
- The RAM bar and the low-RAM warning before a start use Windows RAM for a Windows configuration. When every
  configuration runs on Windows, the RAM bar appears once a server has run.

## Least used GPU

With **Least used**, the cards you tick are the ones it may choose from (none ticked: any card).

When the server starts, the launcher picks the one with the most free memory that its other servers are not using, and
the log says which card and why.

If every allowed card is in use, it takes the one with the most free memory anyway. With **Start checked**, the
configurations of one batch get different cards where possible. A crash restart keeps the card of the first start;
**Restart** picks again.

## GPU numbers

You pick cards by name, and the launcher remembers each card's UUID, not its number. When a server starts, it looks the
cards up (in WSL, or with the Windows `nvidia-smi` for a Windows configuration) and passes the matching numbers to
`--cuda-device`.

"GPU 1" is therefore the card `nvidia-smi` calls GPU 1. With **Selected GPUs**, the log of each start says which card
each number is.

## Checks before starting

Before **Start**, the launcher checks the configuration.

| Stops the start (**Cannot start**) | Asks first (**Start anyway?**) |
| --- | --- |
| An empty name or folder, or an empty Python (WSL only) | Two configurations on the same GPU |
| A Windows folder that is not a full path | Low RAM: WSL's, or Windows' for a Windows configuration (the level is in **Preferences**) |
| A port outside 1 to 65535 | A ticked option your ComfyUI does not list |
| A port that another configuration, running or about to start, or another program uses | `--port`, `--listen`, `--cuda-device` or `--cpu` typed in the extra arguments, which can override or duplicate what the launcher sets |
| Spaces in the **Listen on** address | |
| **Selected GPUs** with no card ticked, or with several on a ComfyUI that takes only one | |
| Options that exclude each other, or an option with a missing or wrong value | |
| An unclosed quote in the extra arguments | |
| A bad environment variable name | |
| **Least used** when none of the ticked cards is there, or there are no GPU readings | |
| A folder on a drive that is not mounted (only a warning when the bash commands mount something) | A missing folder, or little free disk space (the limit is in **Preferences**) |

## The RulZFlow page

With **Open the RulZFlow page instead of ComfyUI's** ticked, the launcher opens `<server address>/rulzflow/`:

- both when the server becomes ready and from **Open in browser**;
- for this configuration only: another one can open the normal page;
- at once, also for a server that is already running. No restart is needed.

It needs the RulZFlow extension on that ComfyUI. The launcher asks the server first. If RulZFlow is not installed
there, or its page files are missing, the normal ComfyUI page opens and the status bar says why. The normal page is
always at the server's plain address.

## Starting several

Tick the configurations and click **Start checked**. The pause between two starts is in **Preferences**.
