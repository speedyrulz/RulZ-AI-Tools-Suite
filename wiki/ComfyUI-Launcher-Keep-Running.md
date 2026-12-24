# Servers that keep running

Since 2.0.0 a configuration can keep its server running when the launcher closes or crashes, and the launcher picks it up again the next time it opens. The option is **Keep running when the launcher closes** in the configuration's settings; it is off by default, and a configuration without it behaves as before (its server stops with the launcher). It is only for ComfyUI in WSL: for a configuration that runs on Windows the box is greyed out ("Only for ComfyUI in WSL."), its saved setting is kept, and a Windows server always stops when the launcher closes or crashes.

With **Keep running when the launcher closes** ticked, a configuration's server is started
differently:

- Its `wsl.exe` runs on its own, outside the launcher's job object, so it survives the launcher
  closing, being ended from Task Manager or crashing. Its output goes to a log file inside WSL,
  `~/.cache/rulz-comfy-launcher/<config hash>-<configuration id>/comfyui.log` (the hash is of the
  config file's full path, so two config files never share a folder; the folder is readable only
  by you). A second, short-lived `wsl.exe` that belongs to the launcher follows that file, so the
  log view, log files and the ready message work as for any server.
- The first thing the server's script does, before the port check and the configuration's own
  commands, is write its process number, start time and WSL's boot id to a `pid` file in that
  folder, so the server can be found and stopped from its first moment. If that file cannot be
  written, the start fails (exit code 97, with a line in the log) and ComfyUI is not started.
- The launcher lists such servers in `<config name>.detached.json` next to the config file. The
  entry is written before the server starts, completed with the run folder before its `wsl.exe` is
  started (if that cannot be saved, the server is not started), and removed once the server is
  known to have ended.
- When the launcher opens again, each listed server is "Checking" until the launcher knows whether
  it still runs: it counts as busy for starts, GPU and port checks, `rcl` and the control service
  from the first moment. Nothing else is read from WSL for it meanwhile (no RAM reading, no status,
  no log file). If its distro is not running (asking does not start WSL), or its process is gone
  (the process number, its start time and WSL's boot id must all match), the entry is dropped, its
  log says "'<name>' was not running any more when the launcher started." and one tray message
  says the same. When WSL's list of running distros cannot be read, or holds a name that is not one
  of the registered distros, the server is checked anyway (that may start its distro). Otherwise it shows as **Running (detached)** again, with the last
  lines of its log, its status, Stop, crash restart and idle stop. With **Save the log of each run to a
  file** on, those last lines also start the new log file.
- Stop pressed while the run folder is still being prepared (before anything is started) waits,
  as "Stopping", until that step has ended, so a new start cannot overlap it.
- Stop or Force stop pressed while it is "Checking" is carried out once the check says it runs;
  Force stop also sends SIGKILL at once (the process is checked first, as for every signal). If
  the launcher closes before that, the server keeps its entry and its log says so.
- Such a server may be rendering while it is "Checking", so Stop, Restart and Stop all look at its queue first and
  ask when it is busy. Stop and Restart can only wait for the queue once the check is done; with Stop all it can wait
  at once.
- **Now, and queue the jobs again** (when **Restart** asks) is offered once the check is done. Jobs that an earlier launcher
  saved and did not queue again are shown in the header.
- A server whose configuration was deleted while the launcher was closed has no line in the list,
  but it is shown in `rcl --status`, `GET /status` and the tray tip as "<name> (configuration
  deleted)", a tray message says so, and **Stop all** stops it, as does `rcl --stop` (or `POST /stop`)
  with its name or id. It is never stopped by itself.
- While the launcher is closed nothing looks after the server: no crash restart, no idle stop,
  no notifications. The log file in WSL keeps growing meanwhile; it is moved to `comfyui.log.1`
  at each start.
- If such a server ends while the launcher runs and its exit code cannot be known (it was
  re-attached and Windows could not give the old `wsl.exe` back), the log says so and a tray
  message reports it; it is not restarted, because nothing shows that it crashed. Its `wsl.exe`
  ending alone does not count as the server ending: the launcher checks the process first.
- If a stop finds the process still there after every step, the launcher sends SIGKILL again and
  checks again later, each time a little later; Force stop stays possible.
- Closing the window asks as before and says how many servers keep running. **Exit** leaves them
  running (from that moment on: no crash restart or idle stop while the others stop) and still
  waits for one you asked to stop; **Stop all and exit** stops them too. A stop or restart that waits for
  a server's queue is dropped then, and the question says so. **Stop all**, `rcl --stop-all` and
  `POST /stop-all` stop them as well, and so does signing out or shutting down Windows (Windows
  would end them anyway).
- Not tested: a distro in which no other WSL session is open. WSL may stop such a distro after a
  while once the launcher has closed; the next launcher then reports the server as gone.
