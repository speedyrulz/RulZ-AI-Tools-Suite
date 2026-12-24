# Servers that keep running

A configuration in WSL can keep its server running when the launcher closes or crashes; the launcher finds it again the
next time it opens with the same config file. Tick **Keep running when the launcher closes**. It is off by default and
applies from the next start. New in 2.0.0.

- **WSL only.** For ComfyUI on Windows the box is greyed out ("Only for ComfyUI in WSL."), its saved setting is kept,
  and the server always stops with the launcher.
- **While the launcher is closed nothing looks after the server:** no crash restart, no idle stop, no notifications,
  no phone alerts. Its
  log in WSL keeps growing; it is moved to `comfyui.log.1` at each start.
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
