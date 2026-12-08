# New UI contract (phase 1, releases 1 and 2)

The new React front end (`web/`) and the Python server talk only through what this file names. It is the contract
between the two halves of the UI rewrite (plan: phase 1 "Foundations"). Change it here first, then on both sides.

Release 1 of phase 1 ships the frame (top bar, five places, run pill, theme), the job-state move, the run address,
the API, the live connection and the safety checks. Release 2 adds the settings schema, the server-owned settings
draft and the shared Model rules; their contract is at the end ("Release 2"). The draft's link to the classic form
(from-classic, to-classic) and Start from the draft come in phase 3.

## Where things live

| Part | Path |
| --- | --- |
| Front end source | `web/` (React 19.2, Tailwind 4.1, Vite 7.1, lucide-react 0.544, TypeScript 5.9, vitest 4.1) |
| Built front end (committed) | `web/dist/` (`index.html`, `assets/*.js`, `assets/*.css`, `BUILD_STAMP`) |
| Server side of the new UI | `rulztrainer/app/` (never imports `webui`) |
| Mounting | `rulztrainer.app.api.mount(app, hooks)`, called once from webui.py's `__main__` block, never at import |

## Pages

- `GET /app` redirects to `/app/`.
- `GET /app/` and `GET /app/{place}` for `train`, `runs`, `compare`, `datasets`, `gpus` (and any other path under `/app/`
  that is not a file in `web/dist/`) return `web/dist/index.html`, with `Cache-Control: no-store`. The server replaces
  the placeholder `__RULZ_TOKEN__` in `<meta name="rulz-token" content="__RULZ_TOKEN__">` with a fresh per-page token.
- `GET /app/assets/{file}` serves `web/dist/assets/` with `Cache-Control: no-cache` (file names are stable, so the
  browser revalidates by ETag). Only files inside `web/dist/` are served.
- When `web/dist/index.html` is missing, `/app/` answers 503 with a one-line plain-text message.
- The classic UI stays at `/` and keeps its `/rz-*` routes. Nothing in this contract changes them.

## Token

- One token per page load, made with `secrets.token_urlsafe(32)`, kept in memory only. A server restart forgets every
  token. Tokens expire 24 h after their last use; at most 512 are kept (the oldest goes first).
- Every non-GET request under `/api/v1/` carries it as the header `X-RulZ-Token`. Missing or unknown: 401
  `{"error": "token", "message": "..."}`.
- The WebSocket sends it in its first message (below).
- The browser reads it from the meta tag. On a 401 or a WebSocket close code 4401 it reloads the page to get a new
  token, at most once per 30 s (the time of the last reload is kept in `sessionStorage["rulz.reloadAt"]`). When that
  guard refuses (a reload in the last 30 s, or session storage is blocked, so a loop could not be stopped), it does not
  reload: it stops the live connection and shows a banner "Lost the connection. Reload the page." with a Reload button.
- **What the token is for, and what it is not.** Reads (GET) need no token. The token and the Host and Origin checks
  stop other web sites open in the same browser, and DNS-rebinding pages, from changing anything or reading through the
  live socket; plain cross-site reads are already blocked by the browser (no CORS headers are sent). They do not stop a
  device that can reach the server itself: `GET /app/` hands any such device a token, just as the classic UI at `/`
  lets it do everything with no token at all. Who can reach the server is decided where it listens: `--host 127.0.0.1`
  (the default) for this PC only, Tailscale serve for your own devices, and the local-only rules below for what only
  this PC may do. Starting with `--host 0.0.0.0` opens both UIs to the whole network.

## Host and Origin checks (only `/app` and `/api/v1`)

- **Host allow-list** (on a PC, not in vast.ai instance mode): `localhost`, `127.0.0.1`, `[::1]`, any IP literal, this
  machine's name (and `<name>.local`), the Tailscale name of this machine when Tailscale serve is on, and names in the
  environment variable `RULZ_ALLOWED_HOSTS` (comma-separated). The port is ignored. Anything else: 403 plain text. This
  stops DNS rebinding.
- **vast.ai instance mode** (`VAST_INSTANCE` set): no Host list. The token and the portal's own login are the guard.
- **WebSocket Origin**: the `Origin` header's host and port must equal the request's `Host` (or `X-Forwarded-Host`
  when the request came through a proxy). Otherwise the server closes with code 4403 before reading anything.
- The classic UI's routes get none of these checks.

## Local-only actions

- A route that only a browser on this PC may use declares the `local_only` dependency from `rulztrainer.app.security`.
  It uses `is_local_viewer(request)` (moved from webui.py, which re-exports it): the client is 127.0.0.1 or ::1 and the
  request carries none of the proxy headers (`tailscale-user-login`, `x-forwarded-for`, `x-real-ip`, `forwarded`,
  `x-forwarded-host`, `x-forwarded-proto`, `cf-connecting-ip`, `via`). Refused: 403
  `{"error": "local_only", "message": "Only from a browser on this PC."}`.
- The set is exactly today's, no wider: vast.ai rent, start, destroy and add-ssh-key; renting from the send dialog; the
  "destroy after the run" choice (falls back to stop); notification setup; the when-the-queue-ends action; native folder
  dialogs. Release 1 adds none of these routes; each later route that does registers in `security.LOCAL_ONLY_ROUTES`,
  and a test checks every registered route refuses a proxied request.

## JSON API

All responses are JSON with `Cache-Control: no-store`. Handlers that read job state or files are plain `def` (they run
in the worker pool, not on the event loop).

### `GET /api/v1/state`

What the top bar needs. Every field is always present (null when unknown).

```json
{
  "version": "4.72.0",
  "local": true,
  "instance": null,
  "run": {
    "id": "local:abc123",
    "job": "elena_v3",
    "state": "running",
    "stage": "training",
    "step": 1200,
    "total": 3000,
    "frac": 0.4,
    "eta_seconds": 2650,
    "setup": false,
    "setup_frac": null,
    "activity": {"text": "training 21 min · 41% CPU · status 2 s ago", "line": "step 1200 loss 0.081", "stale": false}
  },
  "queue": {"waiting": 2, "paused": false},
  "autostop": {"armed": false, "seconds_left": null},
  "machine": {"free_gb": 412.3, "level": "ok", "rows": [{"label": "runs", "free": 412.3, "total": 1863.0, "path": "C:/..."}]},
  "credit": null
}
```

- `run.state`: `running`, `finished`, `failed`, `stopped` or `idle` (the same rules as the classic run strip: a
  running process is `running`; else status.json's `error` is `failed`, `done` is `finished`, any other status is
  `stopped`; no status is `idle`). `run.job` is "" when idle. `run.id` is the job's run address (below), null when idle.
- `run.setup` is true before step 1 while the stage is not training; `setup_frac` is that stage's own progress or null
  (unknown: the bar moves without a number).
- `run.activity`: the classic strip's live line while a job runs (`run_activity`), else null.
- `instance`: `{"id": <vast.ai instance id>}` on a vast.ai instance, else null.
- `machine`: the least free drive of the runs folder and the models folder (`machine.disks`), `level` `ok`, `warning`
  or `critical`.
- `credit`: `{"dollars": 12.34, "hours_left": 40.5}` when this PC has a vast.ai account and something is billed, else
  null. On an instance always null.

### Run address

A run id names one run, wherever it is: `local:<token>` (a job folder on this PC), `history:<id>` (a Previous Runs
record), `fleet:<key>` (a run on a vast.ai instance). The browser treats it as opaque text. It is URL-safe, stable
across restarts, and never holds a file path.

| Id | What it is | Resolves when |
| --- | --- | --- |
| `local:<token>` | `<token>` is the first 24 hex digits of the SHA-256 of the job folder's resolved path, after `os.path.normcase` (so on Windows one folder has one token whatever the case). No name or path can be read back from it. | The folder is the current job's folder (`JOB.job_dir`), or the `job_dir` of a local Previous Runs record. Any other token: 404. |
| `history:<id>` | `<id>` is the record's `id` in the Previous Runs folder (`rulztrainer/history.py`: `<job>-<YYYYmmdd-HHMMSS>`, or `vast-<key>` for a record brought back from an instance). | A record with that id is listed. Its files: the job folder while that folder still holds this run (webui's `history_job_dir`: an instance run only once downloaded). A record with no such folder (an instance run not downloaded, or a folder a later run of the same job reused) has a summary and no files. |
| `fleet:<key>` | `<key>` is the Fleet's run key (`scripts/vast/rulz_fleet.py` `run_key`: `<instance>-<run id>`). | This PC has a Fleet (not on an instance) and `Fleet.load_run(key)` returns a record whose own `key` is `<key>`. Summary only: its files answer 404 in release 1 (the relay is phase 6). |

- The part after the colon must match `[A-Za-z0-9._-]{1,255}` (the characters history ids and fleet keys are made
  of), must not be only dots, and must not start with a Windows device name (`CON`, `NUL`, `COM1`, ... before its first
  dot). Anything else is not an id: 404 `run`, and nothing is looked up.
- The Previous Runs list is read again only when its folder changes (`history.signature`), so resolving ids is cheap.
- `GET /api/v1/runs/{id}`: `{"id", "kind": "local"|"history"|"fleet", "job", "state", "step", "total", "where"}`;
  404 `{"error": "run"}` when unknown. `state` follows the `run.state` rules above (a history or fleet record's own
  state mapped onto them); `total` is null when unknown; `where` is `"this PC"` or `"vast.ai <instance id>"`.
- `GET /api/v1/runs/{id}/files/{relative path}`: a file of the run. Never `?path=`. Refused with 404 `run` before
  touching the disk: an empty path or part, `.`, `..`, a leading `/` or `\`, any `\`, `:` (drive letters, NTFS
  streams), NUL or other control characters, a part ending in a dot or space, a Windows device name, more than 1024
  characters. The path must then exist, be a file, and resolve (all links followed) inside the run's resolved folder;
  a symlink or junction that leads out is 404. A fleet run is always 404 in release 1.
- Run files are sent with `Cache-Control: no-store`, `X-Content-Type-Options: nosniff` and
  `Content-Security-Policy: sandbox`, an ETag (a matching `If-None-Match` gets 304). Images, video, audio, `.json`
  and text files (`.log`, `.txt`, `.jsonl`, `.yaml`, `.yml`, `.csv` as `text/plain`) are shown inline; every other
  type (HTML, SVG, safetensors ...) is sent as an attachment (`application/octet-stream`).
- The resolver (`rulztrainer/app/runs.py`) gives the API objects with operations (`summary`, `status`, `log_tail`,
  `list_files`, `open_file`), never folder paths, so a remote resolver can answer the same calls in phase 6.

### Errors

`{"error": "<code>", "message": "<one sentence>"}` with the HTTP status. Codes: `token` 401, `host` 403, `local_only`
403, `run` 404, `bad_request` 400; and for the draft (release 2): `rev` 409, `too_large` 413, `draft` 500 (a change
that could not be applied) and 503 (no draft in this server).

## Live connection: `GET /api/v1/live` (WebSocket)

1. The browser opens the socket and sends `{"type": "hello", "token": "<token>"}` within 10 s. Wrong or late: close
   4401. The server answers `{"type": "hello", "version": "4.72.0"}`.
2. After the server's hello the browser sends `{"type": "subscribe", "topics": ["current", "machine"]}`. It may send
   `subscribe` again to replace the set. Unknown topics are ignored.
3. Right after a subscribe the server sends each subscribed topic's current value, then only changes:
   `{"type": "event", "topic": "current", "data": {...}}`.
4. The server sends `{"type": "ping"}` every 25 s; the browser needs no answer. The browser reconnects after a close
   with backoff (1 s, 2 s, 4 s ... 15 s at most) and sends `hello` and `subscribe` again; a hello resets the backoff.
5. Two closes end the connection for good, with no reconnect: 4401 (unknown token: the guarded reload of the Token
   section, else the banner) and 4403 (Origin refused: a reload cannot fix it, so the banner).

In the browser: the pill and the chip say "reconnecting" (and dim) only after a live connection dropped, not while
the first one is still being made. When the first `GET /api/v1/state` failed, each later hello fetches it again.

Topics in release 1:

| Topic | `data` | Checked |
| --- | --- | --- |
| `current` | `{"run": ..., "queue": ..., "autostop": ...}`, the same objects as in `/api/v1/state` | every 1 s, sent when it changed |
| `machine` | `{"machine": ..., "credit": ...}` | every 10 s, sent when it changed |

Nothing is read for a topic nobody subscribed to. Phase 2 adds `run.status`, `run.log` and `run.images` for one run id,
and `queue`; phase 6 adds `fleet`, `task` and `vast.credit`.

## The frame (front end, release 1)

- Top bar, 48 px: the R mark (`mark.png` dark, `mark-light.png` light) and AI TRAINER; the five places Train, Runs,
  Compare, Datasets, GPUs; a search box (Ctrl+K focuses it; it says search comes in a later release); the run pill;
  the machine chip (free disk, plus the credit when `credit` is not null); help, theme and settings icon buttons.
- **Run pill:** a dot by state (pulsing green while running, amber failed, neutral otherwise), the job name, the step
  `1,200 / 3,000`, a thin progress bar (moving stripes while `setup` with no `setup_frac`), the time left, and
  `2 queued` when the queue has runs. Idle: "No run yet". Clicking it opens Runs.
- **Places:** each place page says in one line what it will hold and which release brings it, with a link to the
  classic UI part that does it today. Runs also shows the current run's line from the pill.
- **Narrower windows** (700 to 1,700 px): the bar gives up parts in steps so every control stays on screen, with no
  sideways scrolling: the search box becomes an icon that opens on focus (below 1,500 px), the chip drops the credit
  and the pill the time left (below 1,240 px), the pill drops the job name and the bar (keeping the state word of a
  run that is not running) and AI TRAINER goes (below 1,100 px), the places become icons with a tooltip, their names kept for screen readers (below 1,000 px), and
  the help button goes (below 800 px).
- **Phone** (below 700 px): the five places move to a bottom bar; search, the machine chip and help are hidden; the
  pill shrinks to the dot, the state word when the run is not running, the step (cut short with an ellipsis when it
  does not fit; the job name when there is no step) and the time left. The pill's link has an `aria-label` with the
  whole line (Runs, state, job, step, time left, queued, reconnecting).
- **Theme:** dark by default; reads and writes `localStorage["rulz.theme"]` (`"light"` or `"dark"`), the classic UI's
  key, so the look carries over. The toggle is the sun/moon icon button.
- **Back to the classic UI:** a link in the settings menu and on every empty place page, to `/`.
- Colours, type, spacing and radii only from the design guide's tokens (CSS custom properties); no raw colour values
  in `web/src`.

## Built files

- `web/dist/` is committed and marked `-text` in `apps/RulzTrainer/.gitattributes`.
- File names are stable (no content hashes): `assets/index.js`, `assets/vendor.js`, `assets/index.css`, so a UI change
  touches the small files only.
- `web/dist/BUILD_STAMP` holds `sha256:<hex>` over `web/src/**`, `web/index.html`, `web/package.json`,
  `web/package-lock.json`, `web/vite.config.ts`, `web/tsconfig*.json`, `web/.env` and `web/.env.*` (Vite builds them
  in, when there are any) and `web/public/**` (when it exists), each file's path (relative to `web/`, forward slashes)
  and content with CRLF turned into LF, in sorted path order. Names match case-sensitively. Inside `src/` and `public/`
  only regular files count (links found there are skipped); the named files and the two folders themselves are read
  as they are. A pytest recomputes it and fails
  when it differs, so a source change without a rebuild cannot merge. The same hash code is in Python
  (`rulztrainer/app/buildstamp.py`) and in `web/scripts/stamp.mjs`.
- Alarm when `web/dist/` is over 3 MB uncompressed (a pytest).

## Release 2: the settings list and the draft

### `GET /api/v1/schema` (built)

The settings list the Train page is built from: one entry per `TrainConfig` field. A GET needs no token; the Host check
applies. The body is built once per process (`rulztrainer/app/schema.py`) from `rulztrainer/app/settings_schema.json`
(edited by hand; `scripts/import_settings_catalogue.py` made it once from the phase 0 catalogue).

- `ETag`: a strong tag over the body (`"<32 hex>"`); `Cache-Control: no-cache`. A matching `If-None-Match` (also `W/`
  forms, a list, or `*`) gets 304 with the same ETag and no body.
- Body: `{"version": 1, "sections": [...], "families": [...], "levels": [...], "settings": [...]}`.
  - `sections`: `{"name", "order"}` in order: 1 Goal and model, 2 Dataset, 3 Training, 4 Adapter, 5 Likeness,
    6 Previews and saving, 7 Experiment, 8 Where to run, then 9 "Tool (not a setting)" and 10 "Summary panel" (the
    latter two hold fields the page shows in tools or the summary, not on the settings sheet).
  - `families`: `{"name", "label", "video"}` for every model family (`rulztrainer.archs.ARCH_NAMES`, in that order).
  - `levels`: `["guided", "all", "experimental", "config"]` (the catalogue's four levels; the front end decides which
    it shows).
  - `settings`, sorted by `section_order` then `order`; each:

| Field | Meaning |
| --- | --- |
| `key` | the `TrainConfig` field name |
| `type` | `str`, `int`, `float`, `bool`, `list`, `list[str]`, `list[int]`, `list[float]`, `list[dict]` or `bool \| str` |
| `default` | read from `TrainConfig()` when the list is built (not stored), as JSON |
| `level` | one of `levels` |
| `section`, `section_order` | the sheet section (names and numbers as in `sections`) |
| `subgroup`, `order` | the group inside the section; `order` is unique inside the section |
| `label`, `hint` | the text (`label` is the classic page's; empty for a setting that page has no control for) |
| `classic_section`, `classic_advanced_only`, `in_wizard` | where the classic page shows it, and whether it is behind Advanced / in the Wizard |
| `family_note`, `notes` | the catalogue's human notes (kept as text; a test checks `family_note` against capabilities) |
| `restricted` | `{family: {...}}`, computed from `rulztrainer/capabilities.py` (below); `{}` when no family restricts it |
| `form_keys` | the draft's keys (the classic form's controls) that edit the setting, in the page's order; `[]` when the page has no control for it (a loaded config's value is kept) |
| `form_key` | the one control that holds the setting: the one of its own name, else the only one; `null` when there is none or several hold it together |

- `restricted[family]` is `{"kind", "reason", "default", "only"?, "forbid"?, "when"?}`:
  - `kind` `"refused"`: the family refuses some value of the setting whatever else is set; `only` lists the values it
    accepts, or `forbid` the values it refuses; `default` is the value the page puts back.
  - `kind` `"ignored"`: the run never reads the setting for that family; any value passes (the page greys it out).
  - `kind` `"limited"`: the rule holds only while another setting has one of some values: `when` is `{"field",
    "values"}` (a Keel optimizer, for the face gain). Outside that, any value passes.
  - `reason` is the classic page's text ("Not available for Krea 2: ..."). Families with no entry have no restriction.
  - A family that is not a video model also holds the frame settings at 1 (`only: [1]`).
- No options list (the choices of a control come with the draft: `fields[key].options`).
- Every new `TrainConfig` field gets an entry in `settings_schema.json`: `tests/test_settings_schema.py` fails without
  one and says what to add.
- **`form_keys` and `form_key`** come from `rulztrainer/app/settings_form_keys.json`, which
  `tests/golden/form_keys.py --write` computes and nobody edits: on a headless classic form with no Model rule wired, a
  config with one field changed is loaded (`Form.from_config`) and the controls that change are the candidates; each is
  put back alone and kept only when that moves the field in `Form.to_config()`. A field the default model does not
  settle is tried on other models (a video model for the frame settings, SDXL, Z-Image, the Wan 2.2 experts, MiniMax
  H3); a few need another setting first (`sweep_split` with `sweep_async` on, `race_pick` with `race_follow`,
  `nvfp4_backward_cache` with the FP4 backward, `turbo_lora_2` on the Wan 2.2 experts). A hand-written exceptions table
  (with reasons) takes what neither direction settles; it is empty today. The schema test recomputes the map and fails
  when the file is stale. One control may hold several settings (`datasets`: `datasets` and `dataset_dir`); one
  setting may need several controls (`lora_targets`: the `target_*` boxes; `sample_width` and `sample_height`:
  `sample_aspect` and `sample_mp`; `turbo_lora`: `turbo_mode` and `turbo_lora`; `model_path`: `model_preset` and
  `model_path`, the latter read only while the model is "Custom path / repo id").

### The settings draft (built)

One draft per server, held by the server, so a phone and a desktop edit one set of settings. It is the classic Train
form without a page (`webui.headless_form`, through `Hooks.form_factory`) with the classic form's Model rules
(`rulztrainer/app/rules.py`): a change sent here runs every rule the classic form runs on that change, **as on a
classic form whose wizard was never set up**. The draft is the form with the wizard untouched: once a person has set
up the classic wizard (which `.webui_form.json` keeps across restarts), the classic page also puts the wizard goal's
recipe over a model switch; the draft does not. Its engine keeps the **Advanced state off** (Alpha follows Rank): the
Advanced state is not a draft value (one draft, many viewers, each with their own view level), it is never saved, and
phase 3 decides how a viewer's level reaches the engine. The draft is made on the first request that needs it.

#### `GET /api/v1/draft`

No token; the Host check applies. `Cache-Control: no-store`.

```json
{"version": 1, "rev": 3,
 "values": {"model_preset": "Krea-2-Raw", "lora_rank": 32.0, "datasets": [{"path": "D:/datasets/subject", "resolutions": [1.0], "repeats": 1}], "...": "..."},
 "fields": {"optimizer": {"enabled": true, "options": [["adamw", "adamw"], ["prodigyplus", "prodigyplus"]]},
            "block_swap": {"enabled": false, "note": "Not available for SDXL: ..."}, "...": {}},
 "config": {"seed": 42, "...": "..."},
 "issues": [{"message": "No dataset: pick at least one (datasets), or set dataset_dir"}],
 "notices": [], "errors": []}
```

- `values`: every control of the classic form (Form.w and Form.extras: 440 keys, the control spec
  `rulztrainer/app/form_controls.json`) by key, as the form holds it (`Form.snapshot()`): what the classic form holds,
  including what `to_config` refuses (an emptied number box is `null`). The composite controls as their stand-ins keep
  them: `datasets` the ticked rows (`{"path", "resolutions", "repeats", "trigger"?, "class"?, "kind"?, "weight"?,
  "samples"?, "control_dir"?, "probe_face_prompt"?, "probe_body_prompt"?}`), `race_configs` and `merge_loras` their
  row lists. A number that is not finite comes as text. `device` and `text_encoder_device` hold the control spec's
  neutral values (`cpu`, `auto`) until phase 3 fills them from this machine; `config` shows the same.
- `fields`: every key of `values`: `enabled` (false: greyed out on the classic page right now); `options` for a select
  or radio only, as `[value, label]` pairs (the model's refused choices already taken out); `note` where the engine
  holds a reason text for the key: the picked model's "Not available for <model>: ..." under a setting it does not
  take, and the greying rules' texts (Scale LR to alpha = rank; the weight noise controls; the schedule, warm-up and
  final share). The other reasons come in phase 3: the prodigyplus locks (`learning_rate`, `lora_ema`,
  `max_grad_norm`: the classic page's note under Optimizer), `sweep_split` (greyed out while `sweep_async` is off),
  the controls the classic page hides for a model (visibility), and the Identity preset's status note (kept by the
  classic page, not saved with the draft).
- `config`: `Form.to_config().to_dict()`, or `null` when `to_config` refuses the form.
- `issues`: `[{"field"?, "key"?, "message"}]`, what the classic page would refuse now. When `to_config` refuses the
  form (what classic Save and Start refuse with "A setting is invalid: ..."), that is the one issue and `config` is
  null. Otherwise the run's own check, `TrainConfig.validate()` on a copy (which includes a race's checks, the part
  of it classic Start runs before starting; the wizard's review and the job run all of it): its first refusal, with
  `field` and `key` (the `form_key`) when a model's table (`capabilities.py`) raised it. Not in `issues`: what classic
  Start checks on this machine at that moment (`webui._start_training`: a job or LoRA test already running, Hugging
  Face access, the Merge LoRAs files, the dataset, model and Turbo LoRA files existing, the job name taken by the
  queue): that comes with the Start route (phase 3). `validate()` resolves the dataset paths, so an
  issue can depend on the machine. Issues describe the draft's state and are computed on every answer. Working them
  out never fails an answer: whatever goes wrong while checking (a saved value the check cannot take, say a file name
  with a NUL character in a draft file from before the PATCH check) is itself the issue.
- `notices`: the notices the classic page would show (`ui.notify`: `{"type", "message"}`) raised while answering
  this request; `errors`: a Model rule handler that raised while answering it (`"<Type>: <message>"`, as NiceGUI
  logs it; the other handlers still ran), and a draft file that could not be written. Both belong to the one request:
  a GET never leaves them for the next PATCH.

#### `PATCH /api/v1/draft`

Needs the token. Body `{"rev": <the rev the change was made on>, "set": {<key>: <value>, ...}}`, at most 256 KB (more:
413 `too_large`).

- **400 `bad_request`**, nothing applied and the rev unchanged: a body that is not that object (another member, `rev`
  not a whole number of 0 or more, `set` not an object, not JSON, `NaN` or `Infinity`, a number too large for a float
  such as `1e309`, nested too deep to parse), or a key that is not a control of the draft or that PATCH does not
  take. `keys` lists the keys refused. A `Content-Length` that is not ASCII digits is left to the read's own 256 KB
  cap.
- **409 `rev`** when `rev` is not the draft's: `{"error": "rev", "message", "draft": <the draft as GET answers it>}`.
  Nothing is applied; the browser applies its change to that draft again.
- **The order**: the model first (`model_preset`, then `model_path`, which acts under "Custom path / repo id"), then
  `model_source` (the page offers single files only for a model that takes them, so the source is checked on the
  model this PATCH picks), then `turbo_mode`, then `optimizer` (their rules follow the model), then the rest in the
  page's order (the control spec's order). Each value is set as a person's change (`.value = `), so every rule
  wired to it runs; deferred work then settles.
- **`skipped`**: `[{"key", "reason"}]`, values a person could not give on the page at that moment, checked as each key
  comes (after the keys before it have applied): a greyed-out control (`greyed out`), a choice not among its options,
  a number box given anything but a finite number a float can hold or `null` (`null`: an emptied box, which is set;
  a JSON integer of 400 digits is `not a number`), a switch or checkbox given anything but `true` / `false`, a text
  box given anything but text, or text with a C0 control character other than tab, line feed and carriage return
  (code points 0 to 31: NUL above all, which no path or name can hold; a box of several lines takes the other three,
  and the control spec does not tell the kinds of box apart, so a one-line box takes them too) or a lone surrogate
  (a JSON escape of U+D800 to U+DFFF: UTF-8 cannot hold it, so no answer or file could), a `datasets` value that is not a list of objects with
  a `path` the picker can hold (also a row whose text holds such a control character, or whose number is not finite
  or too large, as given or as the picker reads it: `"weight": "inf"`), and single files (`model_source`) for a
  model that reads Hugging Face only (the page hides that radio). The other keys still apply. A skipped value is this request's answer, never an
  issue. Number boxes take numbers as the browser sends them (as floats: `32` is kept as `32.0`). Any other control
  the classic page hides for the picked model is still taken in release 2 (phase 3 brings the page's visibility
  rules to the draft).
- **`overridden`**: keys of `set` that no longer hold the value asked for once the whole PATCH has applied (a later
  key's rule changed them: `optimizer` adamw with `finetune` on, whose rule sets adafactor). A `datasets` value is
  compared as the picker keeps it: the picker keeps its rows in the order it first saw them and the spelling of a
  path it has seen (the classic list cannot be reordered), so a PATCH that asks for another order or spelling of the
  same folders is applied as the picker holds it and listed in `overridden`.
- **The answer**: 200 with the draft as GET answers it (its `notices` and `errors` are this PATCH's), plus `skipped`
  and `overridden`. The rev goes up by one only when the draft changed (the saved state before and after); a PATCH
  that changes nothing keeps the rev and writes no file.
- **500 `draft`**: a change that raised although it was checked first: the draft goes back to its state before this
  PATCH, at the same rev ("the draft is as it was"). A state that cannot be put back either gives a fresh draft (the
  defaults) at a new rev, saved at once so a restart does not bring back an older file, and the message says the
  draft was reset. If that save fails too, the message says so: until a change is saved, a restart can bring back
  the older saved draft.
- **The keys PATCH takes**: every control of the form (Form.w and Form.extras) except `device` and
  `text_encoder_device` (this machine's GPUs: phase 3 fills them), `race_configs` and `merge_loras` (row lists the
  classic page's own row editors check row by row, which the key sweep that proved the draft's form matches the page
  left out; phase 3 brings their editors). No key served or taken is a secret: no control or `TrainConfig` field holds
  a token, key or password (a test checks the names; `tokenizer_path`, `max_token_length` and
  `target_token_refiner` match the pattern and are none).

#### Persistence

- The draft is kept in `.webui_draft.json` beside `.webui_form.json` (`Hooks.draft_file`; git-ignored), written whole
  (a temporary file, then a replace) after every PATCH that changed it: `{"version": 1, "rev", "form": <values>,
  "preset_snapshot": <the settings from before the Identity preset, or null>, "prodigyplus_held": <the values of
  learning_rate, lora_ema and max_grad_norm from before prodigyplus locked them, {} while it is not the optimizer>}`.
  The Advanced state is never in it.
- On the first request after a start the server reads it back: a new form, `restore(form)`, then the engine's page
  state: the settings from before the Identity preset (switching it off still brings them back) and the values
  prodigyplus holds (restore puts the locked values back before the optimizer, whose rule would then hold those:
  leaving prodigyplus gives the user's values back), with the Advanced state off. A file written before
  `prodigyplus_held` (4.74.0 before its fix) loads as before. The classic page keeps the same in `.webui_form.json`,
  and since 4.74.1 also the loaded config (`base`: `Form.base_state()`, put back with `Form.restore_base()` before the
  form), which the settings without a field come from (`to_config`); Reset puts back none. Since 4.74.2 it also keeps
  whether the wizard's Save as path is one the user typed (`save_path_typed`, `last_save_path` from the engine's
  `page_state`; a state without them, the draft's included, is judged from the path and the job name: the job's own
  `configs/<job>.yaml` is the wizard's, any other path the user's). The draft has no Load yet,
  so it has no loaded config to keep: Load comes to the draft in phase 3, and with it `base` in its file.
  The rev goes on from the saved one.
- A fresh draft is not a restored one in one way: a fresh classic page never applies the default model's own limits
  (MOSS-Image's rules: known classic bug 1, kept for the owner's decision), and a fresh draft does as the page does;
  `restore()` applies the restored model's limits (`apply_family_support`), so a restart does. Until that is
  decided, a draft's `fields` can differ before and after its first restart without any change of the user's (on
  the default model: nine settings only video, SDXL or Z-Image models take come back greyed out, with their notes;
  the values and the config stay the same). A file that cannot be read or used is moved to `.webui_draft.json.bad`, a line in the server's
  log says so, and a fresh draft starts at rev 0 (a page still holding a rev of the old draft could match it by
  chance; phase 3 adds a draft id to the rev check).
- One lock around every read and change: two PATCHes on one rev, one wins and the other gets 409. The issues check
  (`validate()`, which resolves the dataset paths) runs inside it, so a slow or missing drive slows every request to
  the draft (not the classic page); phase 3, with viewers that ask often, moves it out of the lock.

#### Still to come (phase 3)

`POST /api/v1/draft/from-classic` and `POST /api/v1/draft/to-classic` (the classic form's `.webui_form.json` is a
snapshot in the same keys), loading a config into the draft, Start from the draft, and the reasons and keys listed
above as phase 3's.
