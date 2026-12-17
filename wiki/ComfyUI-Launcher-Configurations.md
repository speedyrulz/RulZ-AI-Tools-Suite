# Configurations

Changes are saved as you make them. If you change a setting that needs a restart while the server runs, the launcher
says so under the name.

| Field | Meaning |
| --- | --- |
| Name | The name of this configuration in the list on the left. |
| WSL distro | The distro ComfyUI lives in. "Default distro" is what plain `wsl` opens. |
| ComfyUI folder | The Linux path of the folder that holds `main.py`, for example `~/ComfyUI`. |
| Python | A path inside the ComfyUI folder (`venv/bin/python`), a full path, or a command name. An `activate` script next to it is run first. |
| Port, Listen on | `--port` and `--listen`. |
| Linux user | Leave empty for the distro's default user. |
| Open the browser when the server is ready | Opens the page once the server accepts connections. |
| Open the RulZFlow page instead of ComfyUI's | See below. |
| Restart if it crashes | Off by default. Starts the server again when it ends by itself with an error, at most the number of times you set within the minutes you set (3 in 10 by default). Never after a **Stop** you pressed, a clean exit, or a start check that failed (folder, Python, port, GPU). The restart uses the settings the server was started with, and is skipped when something would normally ask you first: low WSL RAM, two servers on one GPU, or a warning from the checks. |
| Keep running when the launcher closes | Off by default. The server keeps running after the launcher closes or crashes, and the next launcher finds it again. While the launcher is closed there is no crash restart, idle stop or notification. See [Servers that keep running](ComfyUI-Launcher-Keep-Running). |
| Save the log of each run to a file | Off by default. Writes each run's log to its own file; see [Settings and Troubleshooting](ComfyUI-Launcher-Settings-and-Troubleshooting). |
| GPUs | **Selected GPUs** (`--cuda-device`), **All GPUs** (nothing is passed), **CPU only** (`--cpu`) or **Least used** (see below). With several cards, choose the **Primary** one. |
| Stop when idle for | Off by default. Stops the server with a normal stop (Ctrl+C) after its queue has been empty for this many minutes (1 to 1440), with a warning one minute before. Time when the server does not answer, or before its first answer, never counts as idle. A change applies from the next start. |
| ComfyUI options | Tick an option to pass it. Options with a value have a field next to them. Options that exclude each other (for example `--highvram` and `--lowvram`) switch each other off. You can search the list and show only the ticked ones. **Re-read from ComfyUI** asks your install which options it has: use it after updating ComfyUI. |
| Environment | Names and values, applied from top to bottom. `$NAME` and `${NAME}` are replaced by bash; write `\$` for a literal dollar sign. **Import from ~/.bashrc** adds the variables your terminal sets (CUDA paths and the like), because a server started from the launcher does not read `~/.bashrc`. |
| Commands to run first | Bash lines run in the ComfyUI folder after the environment is set. |
| Extra arguments | Added at the end of the command. |

The **Command** box shows what will run inside WSL, with a **Copy** button.

## Least used GPU

With **Least used**, the cards you tick are the ones it may choose from (none ticked: any card). When the server
starts, the launcher picks the one with the most free memory that its other servers are not using, and the log
says which card and why. If every allowed card is in use, it takes the one with the most free memory anyway. With
**Start checked**, the configurations of one batch get different cards where possible. A crash restart keeps the
card of the first start; **Restart** picks again.

## GPU numbers

Cards are picked by name, not by number. When a server starts, the launcher looks the cards up in WSL and passes the
matching numbers to `--cuda-device`, so "GPU 1" is the card `nvidia-smi` calls GPU 1. With **Selected GPUs**, the log of each start says
which card each number is.

## Checks before starting

Before **Start**, the launcher checks the configuration. Some problems stop the start: an empty name, folder or Python
path, a port outside 1 to 65535, **Selected GPUs** with no card ticked, options that exclude each other, a ticked option with a missing or wrong value, an unclosed
quote in the extra arguments, a bad environment variable name, a port used by two configurations, or a port another
program already uses (the message is **Cannot start**). Other problems only ask first (**Start anyway?**): two configurations on the same GPU, WSL RAM below the level set in **Preferences**, a ticked option your ComfyUI does not list, or
`--port`, `--listen`, `--cuda-device` or `--cpu` typed in the extra arguments, which can override or duplicate what the launcher sets.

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
