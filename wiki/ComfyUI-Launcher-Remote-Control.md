# Remote control

Start, stop and check configurations from scripts and other programs on this PC (since 1.6.0). There are two ways: the `rcl` command, and an optional HTTP control service.

## rcl

`rcl.exe` sits next to `RulZ ComfyUI Launcher.exe` (from source: `python rcl_main.py ...`). It talks to
the running launcher through a local pipe that only your Windows user can open. Names are matched
without regard to case; the id works too.

```
rcl --status                       prints every configuration and its state as JSON
rcl --start "Name" [--wait 120]    starts one; with --wait, waits until it is running
rcl --stop "Name"                  stops one
rcl --stop-all                     stops every configuration
rcl --config <file> ...            talks to the launcher that was started with --config <file>
```

`--start` and `--status` start a launcher in the tray when none is running; `--stop` and `--stop-all`
do not: they end with 0 when nothing runs, and with 5 when the closed launcher left a server running that may still
be up ([Servers that keep running](ComfyUI-Launcher-Keep-Running)); start the launcher, then stop it again. `--stop` and `POST /stop` also reach a running server whose
configuration was deleted ("(configuration deleted)" in the status), by its name or id; `--start` does not.
A stop from `rcl` or the control service is carried out at once: it never asks, also when the server is rendering, and it
drops a stop or restart that waits for the queue. It never saves the waiting jobs; jobs that a restart in the window has
saved already are kept and offered there. Exit codes:

| Code | Meaning |
| --- | --- |
| 0 | Done (with `--wait`: the configuration is running). |
| 2 | Wrong arguments, or a name that matches several configurations (use the id). |
| 3 | No configuration has that name. |
| 4 | The start was refused; the reasons are printed. A configuration that is still stopping is refused too: start it again when it has stopped. |
| 5 | The launcher cannot be reached, is closing, is waiting for an answer in its window (a "Start anyway?" question is open), or is too old for rcl. |
| 6 | `--wait`: the configuration failed or stopped. |
| 7 | `--wait`: still not running when the time was up. |

A start nobody is watching (rcl, the control service, the start at sign-in) never opens a question
box. Anything a normal start would have warned or asked about refuses the start instead: low WSL RAM,
two servers on one GPU, a port that something else uses, an option conflict, a folder on a drive that is not
mounted. A missing folder or little free disk space does not: it is written in the log and the server starts. The reasons are printed
(rcl), returned (control service) or written in the log of the configuration, and the log says who
started the server ("Started by rcl."). When several start one after the other (at sign-in), each is
checked again right before it really starts; one refused then gets "Not started: ..." in its log. A
configuration given as an id is always found by its id, even when another one is named like it.

## Control service

An HTTP service for scripts and programs on this PC. It is **off by default**; switch it on in
Preferences. It listens on `127.0.0.1` only (never on another address, and it does not try another
port when the port is taken; Preferences, the status bar and a tray message say so).

- **Token.** Every request needs the header `Authorization: Bearer <token>`. The token is made when
  the service is first switched on and is kept in `<config name>.control-token` next to the config
  file (for the default config: `%APPDATA%\RulZ ComfyUI Launcher\config.control-token`), never in
  `config.json` or a log. Only your Windows user can read that file: the launcher sets that every time
  the service starts, and when it cannot, the service stays off and Preferences and a tray message say
  why. Ticking the box shows a new token at once, but the file is written only when you press OK. If
  it cannot be written then, the service stays off, the box is unticked again and the reason is shown;
  no other token is made in its place.
  **Copy** copies the token the running service uses; **Make a new one** replaces it at once, also in
  the running service and also if you then press Cancel, and the old token stops working.
- **Routes.**

| Request | Does |
| --- | --- |
| `GET /status` | The configurations and their state (the same list as `rcl --status`). |
| `POST /start` with `{"name": "..."}` | Starts one, with the "nobody is watching" checks above. |
| `POST /stop` with `{"name": "..."}` | Stops one. |
| `POST /stop-all` | Stops every configuration. |

- **Status codes.** 200 done. 400 wrong request (bad JSON, unknown field, a name that matches several
  configurations). 401 token missing or wrong (many wrong tokens in a minute are answered slowly).
  403 the Host header is not `127.0.0.1:<port>` or `localhost:<port>`, or the request has an `Origin`
  header. 404 unknown address or no configuration with that name. 405 wrong method for that address.
  408 the request did not arrive in time. 409 the start was refused (the reasons are in the reply), or
  the configuration is still stopping. 411, 413, 431 length problems (a client that keeps sending far
  past the limit may see the connection reset instead). 503 the launcher is closing, or it is waiting
  for an answer in its window.
- **Browsers cannot use it.** Web pages are refused (any `Origin` header gets 403) and no CORS header
  is ever sent, so a page you have open cannot drive your servers. Use a script or curl, and write
  `127.0.0.1` rather than `localhost`.

```
curl.exe -H "Authorization: Bearer <token>" http://127.0.0.1:8799/status
```
