# Remote control

Start, stop and check configurations from scripts and other programs on this PC. There are two ways: the
[`rcl` command](#rcl), and an optional [HTTP control service](#control-service). New in 1.6.0.

## rcl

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
  running that may still be up ([Servers that keep running](ComfyUI-Launcher-Keep-Running)): start the launcher, then stop it again.

`--stop` and `POST /stop` also reach a running server whose configuration was deleted ("(configuration deleted)" in the
status), by its name or id. `--start` does not.

A stop from `rcl` or the control service is carried out at once: it never asks, also when the server is rendering, and it
drops a stop or restart that waits for the queue. It never saves the waiting jobs; jobs that a restart in the window has
saved already are kept and offered there.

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

## Starts nobody is watching

A start by `rcl`, the control service or at sign-in never opens a question box. **Anything a normal start would have
warned or asked about refuses it instead:** low RAM, two servers on one GPU, a port that something else uses, an option
conflict, a folder on a drive that is not mounted. A missing folder or little free disk space does not: it is written
in the log and the server starts.

<details>
<summary>Where the reasons are shown</summary>

- `rcl` prints them, the control service returns them, and a start at sign-in writes them in the log of the
  configuration.
- The log also says who started the server ("Started by rcl.").
- When several start one after the other (at sign-in), each is checked again right before it really starts. One refused
  then gets "Not started: ..." in its log.

</details>

## Control service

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
