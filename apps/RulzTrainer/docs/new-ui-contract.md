# New UI contract (phase 1, releases 1 and 2; phase 2)

The new React front end (`web/`) and the Python server talk only through what this file names. It is the contract
between the two halves of the UI rewrite (plan: phase 1 "Foundations"). Change it here first, then on both sides.

Release 1 of phase 1 ships the frame (top bar, five places, run pill, theme; a left rail since 4.130.0), the job-state
move, the run address, the API, the live connection and the safety checks. Release 2 adds the settings schema, the
server-owned settings draft and the shared Model rules; their contract is at the end ("Release 2").

The draft's link to the classic form (from-classic, to-classic) and Start from the draft come in phase 3. Phase 2
(4.75.0) adds the Runs list, the run page, the queue and the first Settings page: their routes and live topics are at
the end ("Phase 2: Runs").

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
- The classic UI is at `/classic` (at `/` before 5.0.0) and keeps its `/rz-*` routes. Since 5.0.0 `GET /` redirects
  (307) to `/app/`, or to `/classic` when the new UI is not built. The only checks on them are the Host check and the
  cross-site check below.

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
- **What the token is for, and what it is not.** Reads (GET) need no token.
  - The token and the Host and Origin checks stop other web sites open in the same browser, and DNS-rebinding pages,
    from changing anything or reading through the live socket; plain cross-site reads are already blocked by the
    browser (no CORS headers are sent).
  - They do not stop a device that can reach the server itself: `GET /app/` hands any such device a token, just as the
    classic UI at `/classic` lets it do everything with no token at all.
  - Who can reach the server is decided where it listens: `--host 127.0.0.1` (the default) for this PC only, Tailscale
    serve for your own devices, and the local-only rules below for what only this PC may do. Starting with
    `--host 0.0.0.0` opens both UIs to the whole network.

## Host and Origin checks

- **Host allow-list** (on a PC, not in vast.ai instance mode): `localhost`, `127.0.0.1`, `[::1]`, any IP literal, this
  machine's name (and `<name>.local`), the Tailscale name of this machine when Tailscale serve is on, and names in the
  environment variable `RULZ_ALLOWED_HOSTS` (comma-separated). The port is ignored. Anything else: 403. This
  stops DNS rebinding.
- **vast.ai instance mode** (`VAST_INSTANCE` set): no Host list. The token and the portal's own login are the guard.
- **WebSocket Origin**: the `Origin` header's host and port must equal the request's `Host` (or `X-Forwarded-Host`
  when the request came through a proxy). Otherwise the server closes with code 4403 before reading anything.
- **The classic UI's routes** (`/`, `/classic`, NiceGUI's own, `/rz-*`, `/_rulz/*`) get the same Host allow-list, on
  HTTP and on the WebSocket (`security.ClassicGuard`): 403 plain text that names `RULZ_ALLOWED_HOSTS`, or close code
  4403. They get no token and no Origin check.
- **Cross-site requests to `/rz-*`**: 403 when the browser says `Sec-Fetch-Site: cross-site` (another web site's page
  asks for the file). A request without that header passes.

## Local-only actions

- A route that only a browser on this PC may use declares the `local_only` dependency from `rulztrainer.app.security`.
  - It uses `is_local_viewer(request)` (moved from webui.py, which re-exports it): the client is 127.0.0.1 or ::1 and
    the request carries none of the proxy headers (`tailscale-user-login`, `x-forwarded-for`, `x-real-ip`,
    `forwarded`, `x-forwarded-host`, `x-forwarded-proto`, `cf-connecting-ip`, `via`). Refused: 403
    `{"error": "local_only", "message": "Only from a browser on this PC."}`.
- The set is exactly today's, no wider: vast.ai rent, start, destroy and add-ssh-key; renting from the send dialog;
  the "destroy after the run" choice (falls back to stop); notification setup; the when-the-queue-ends action; native
  folder dialogs; saving and removing the Civitai token (phase 3, release 2: the classic page refuses both from a page
  opened on another machine).
  - Release 1 adds none of these routes; each later route that does registers in `security.LOCAL_ONLY_ROUTES`, and a
    test checks every registered route refuses a proxied request.

## JSON API

All responses are JSON with `Cache-Control: no-store`. Handlers that read job state or files are plain `def` (they run
in the worker pool, not on the event loop).

### `GET /api/v1/state`

What the frame needs (the rail's running card and disk line). Every field is always present (null when unknown). One more,
`"salad": true`, is there only while SaladCloud is switched on (`docs/saladcloud-plan.md`).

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
    "elapsed_seconds": 1290,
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
- `run.elapsed_seconds` (since 4.138.0): how long this launch has been training, null when no run is going and
  before its training steps begin. Counted from `train_started`, a time the trainer writes to status.json when its
  training steps begin (after the setup; a Continue counts from when it continued); for a status without it, the
  trainer's own `elapsed` (written at each step). A `train_started` more than a minute ahead of the clock is not used.
- `run.setup` is true before step 1 while the stage is not training; `setup_frac` is that stage's own progress or null
  (unknown: the bar moves without a number).
- `run.activity`: the classic strip's live line while a job runs (`run_activity`), else null.
- `instance`: `{"id": <vast.ai instance id>}` on a vast.ai instance, else null.
- `machine`: the least free drive of the runs folder and the models folder (`machine.disks`), `level` `ok`, `warning`
  or `critical`.
- `credit`: `{"dollars": 12.34, "hours_left": 40.5}` when this PC has a vast.ai account and something is billed, else
  null. On an instance always null.
- `queue`: null while the queue's file cannot be read (another program holds it, or it is damaged).

### Run address

A run id names one run, wherever it is: `local:<token>` (a job folder on this PC), `history:<id>` (a Previous Runs
record), `fleet:<key>` (a run on a vast.ai instance). The browser treats it as opaque text. It is URL-safe, stable
across restarts, and never holds a file path.

| Id | What it is | Resolves when |
| --- | --- | --- |
| `local:<token>` | `<token>` is the first 24 hex digits of the SHA-256 of the job folder's resolved path, after `os.path.normcase` (so on Windows one folder has one token whatever the case). No name or path can be read back from it. | The folder is the current job's folder (`JOB.job_dir`), or the `job_dir` of a local Previous Runs record. Any other token: 404. |
| `history:<id>` | `<id>` is the record's `id` in the Previous Runs folder (`rulztrainer/history.py`: `<job>-<YYYYmmdd-HHMMSS>`, or `vast-<key>` for a record brought back from an instance). | A record with that id is listed. Its files: the job folder while that folder still holds this run (webui's `history_job_dir`: an instance run only once downloaded). A record with no such folder (an instance run not downloaded, or a folder a later run of the same job reused) has a summary and no files. |
| `fleet:<key>` | `<key>` is the Fleet's run key (`scripts/vast/rulz_fleet.py` `run_key`: `<instance>-<run id>`). | This PC has a Fleet (not on an instance) and `Fleet.load_run(key)` returns a record whose own `key` is `<key>`. Summary only: its files answer 404 in release 1 (the relay is phase 6). A key that begins with `salad_` is a run on SaladCloud and belongs to its own Fleet ("SaladCloud's runs" in `new-ui-contract-p6-relay.md`). |

- The part after the colon must match `[A-Za-z0-9._-]{1,255}` (the characters history ids and fleet keys are made
  of), must not be only dots, and must not start with a Windows device name (`CON`, `NUL`, `COM1`, ... before its first
  dot). Anything else is not an id: 404 `run`, and nothing is looked up.
- The Previous Runs list is read again only when its folder changes (`history.signature`), so resolving ids is cheap.
- `GET /api/v1/runs/{id}`: `{"id", "kind": "local"|"history"|"fleet", "job", "state", "step", "total", "where"}`;
  404 `{"error": "run"}` when unknown. `state` follows the `run.state` rules above (a history or fleet record's own
  state mapped onto them); `total` is null when unknown; `where` is `"this PC"` or `"vast.ai <instance id>"`.
- `GET /api/v1/runs/{id}/files/{relative path}`: a file of the run.
  - Never `?path=`.
  - Refused with 404 `run` before touching the disk: an empty path or part, `.`, `..`, a leading `/` or `\`, any `\`,
    `:` (drive letters, NTFS streams), NUL or other control characters, a part ending in a dot or space, a Windows
    device name, more than 1024 characters.
  - The path must then exist, be a file, and resolve (all links followed) inside the run's resolved folder; a symlink
    or junction that leads out is 404. A fleet run is always 404 in release 1.
- Run files are sent with `X-Content-Type-Options: nosniff`, `Content-Security-Policy: sandbox` and an ETag (a matching
  `If-None-Match` gets 304). `Cache-Control`: `private, no-cache` for images, video and audio, the kept ones and a
  test's pictures too (the browser keeps them and asks each time whether they changed), `no-store` for every other
  file, for a Blind compare's pictures and for a run on an instance. Images, video, audio, `.json`
  and text files (`.log`, `.txt`, `.jsonl`, `.yaml`, `.yml`, `.csv` as `text/plain`) are shown inline; every other
  type (HTML, SVG, safetensors ...) is sent as an attachment (`application/octet-stream`).
- `?w=640` on a picture of `/runs/{id}/files/...` or `/tests/{where}/{id}/img/...`: its small copy for a grid, a JPEG
  that fits 640 px (`Hooks.grid_picture`: webui's `sample_thumb`, kept in the job's or the test's
  `.rulz_cache/thumbs`, on a vast.ai instance in `output/_crops/thumbs`). 640 is the only size. The file itself is
  sent for any other number, and when there is no copy: a picture that is not larger, is transparent, moves or cannot
  be read, any other type, and a run on an instance. The page asks for it on the Overview, in Pictures, Compare and a test's
  results while a tile is no larger than about 800 device pixels (`web/src/TileImg.tsx`); the viewer takes the file.
- The resolver (`rulztrainer/app/runs.py`) gives the API objects with operations (`summary`, `status`, `log_tail`,
  `list_files`, `open_file`), never folder paths, so a remote resolver can answer the same calls in phase 6.

### Errors

`{"error": "<code>", "message": "<one sentence>"}` with the HTTP status. Codes: `token` 401, `host` 403, `local_only`
403, `run` 404, `bad_request` 400; and for the draft (release 2): `rev` 409, `too_large` 413, `draft` 500 (a change
that could not be applied) and 503 (no draft in this server).

In the page, a request that gets no answer throws `OfflineError` (`api.ts`: "RulZ AI Trainer does not answer. Check that
it is running; this page reconnects by itself."). It is not an `ApiError`: an `ApiError` means the server answered, and a
press without an answer keeps its start key. A page that shows an error's text takes the message of any `Error`.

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

## The frame (front end, release 1; a left rail since 4.130.0)

- **Left rail** (`Rail.tsx`), 256 px wide, the full height of the window, with the page beside it.
  - From the top: the R mark (`mark.png` dark, `mark-light.png` light) and AI TRAINER; the five places Train, Runs,
    Compare, Datasets, GPUs, one 52 px row each with its icon and name (the current one filled, bold, with a red bar
    at its left edge); the running card; this machine's meters; the search box (Ctrl+K opens the search); then Help,
    theme and the settings gear.
  - The running card and the meters scroll between the places and the search box when the window is short; the free
    disk space stays in sight at their foot.
- **Running card:** what the run pill was, as a link to Runs. A 60 px ring with the percentage in it (a turning arc
  while `setup` with no `setup_frac`), a dot and the state word (green and pulsing while running, amber failed,
  neutral otherwise), the job name, the step `1,200 / 3,000` (the stage name while setting up) and the time left.
  - Idle: "No run yet", with no ring. `2 queued` shows as a badge on the Runs place when the queue has runs. While the
    connection is down the card is dimmed and says "reconnecting".
  - Its `aria-label` is the whole line (Runs, state, job, step, percent, time left, queued, reconnecting).
- **Meters:** one block per GPU (short name, load, VRAM with a little bar as wide as the VRAM in use), the PC's memory
  with its bar, and the free disk space (plus a Credit line when `credit` is not null).
  - They read the live `gpus` topic and `machine`; nothing is drawn before the first reading. A low disk says so with
    a warning icon and the amber or red text colour, and in its `aria-label`. On a vast.ai instance a drive icon
    beside Help opens Settings (Downloaded models).
- **Places:** each place page says in one line what it will hold and which release brings it, with a link to the
  classic UI part that does it today. Runs also shows the current run's line from the card.
- **Narrower windows** (700 to 1,239 px): the rail is 72 px of icons.
  - The places keep their names for screen readers and as tooltips, and the queue is a small count on the Runs icon;
    the running card is its ring alone (a run that is not running keeps its state word under it); the meters are their
    little bars and the disk is an icon, amber or red when space is low; search, help, theme and settings are icon
    buttons in a column.
  - The gear's menu opens to the right of the rail (upward from the rail's foot at full width).
- **The page beside the rail:** the page is the window less the rail, so every page rule that names a window width
  names the width at which the *page* is as wide as intended (for a page width T: `T + 72` px below 1,240 px,
  `T + 256` px from there up).
  - Overlays that cover the page (`.rz-panel`, the Train summary sheet, the dataset sheet, the GPUs filters) start at
    `--frame-top` and `--frame-left`, which `styles.css` sets for each width: 0 and the rail's width on a desktop
    window, the top bar's height and 0 on a phone.
- **Phone** (below 700 px): the rail is a 48 px top bar with the R mark, the run pill, and the search, help topics,
  theme and settings buttons; the five places are a bottom bar; the GPUs and memory wrap in a strip under the top bar
  (`GpuBarView`); the search box, the disk and help's word are hidden.
  - The pill is the running card without its ring: the dot, the state word when the run is not running, the step (cut
    short with an ellipsis when it does not fit; the job name when there is no step) and the time left. Page and card
    titles use the next size down there.
- **Theme:** dark by default; reads and writes `localStorage["rulz.theme"]` (`"light"` or `"dark"`), the classic UI's
  key, so the look carries over. The toggle is the sun/moon icon button.
- **Both themes, since the light pass (4.143.0):** these are rules of the app's own sheets, and `lightPass.test.ts`
  does the sums from the guide's tokens for dark and light.
  - A field (`.rz-input`, `.rz-select`, a caption box, a search box) is outlined with `--border-strong`, 3:1 against a
    panel, a raised panel and the page (`--border` is a dividing line, 1.3 to 1.5:1); the search box on the rail mixes
    15% of the text colour in, because the rail is darker than a panel in light.
  - `::placeholder` is `--faint` at full opacity (the browser's grey is 3.5:1 on a light panel). A greyed primary
    button is `--accent-disabled-bg` under `--accent-disabled-fg`, not the button at 45% (other greyed buttons stay at
    45%).
  - A greyed menu entry dims its name and icon with `color-mix`, and the note under it, which says why it is off, is
    `--muted` at full strength. A setting that does not apply now (`.tf--off`) is at 60%, which keeps its label at
    4.5:1.
  - A link turns to `--accent-text` while the pointer is on it and it has the hover fill. In dark the primary button
    darkens under the pointer (86% accent over the page colour): the guide's `--accent-hover` is brighter there, and
    white on it is 3.8:1.
- **Keyboard and screen reader, since 4.144.0** (`a11yPass.test.ts` reads these from the source):
  - *The focus ring* is `outline: var(--rz-ring, 2px) solid var(--accent)` in every sheet of the app, never a
    literal 2 px. `--rz-ring` is 2 px at 100% and is set with the page size, by `applyZoom` and by `index.html`
    before the first paint (`ringWidth` in `zoom.ts`): a browser draws an outline in whole screen pixels and rounds
    down, so a 2 px ring was one pixel thick at every page size under 100.
  - *Skip to the page* (`.rz-skip`) is the first element of the app, drawn only while it has the focus; it puts the
    focus on `<main id="rz-main" tabIndex={-1}>`. The Tab order is then the rail (brand, the five places, the
    running card, search, help, theme, settings), then the page; on a phone the top bar, the page, then the places
    in the bottom bar, as they are drawn. A page change keeps the focus where it was.
  - *Reduce motion* (`prefers-reduced-motion: reduce`): one rule in `styles.css` takes every animation and
    transition away, the guide's included; the only scroll made in script (Guided's path of steps) asks first.
  - *A box that scrolls by itself* (a wide table, a long summary) is drawn by `ScrollBox` in `ui.tsx`: a Tab stop
    with the role `region` and a name while it holds more than fits, and no stop while everything fits. The
    search's list box is the exception: its field's arrow keys move through it.
  - A dialog is a `section`, not an `aside`; a list of radios keeps its `ul` and the `radiogroup` is around it; a
    list box holds options only; a `dl` holds `dt` and `dd` only; no column head is empty; what is printed on a
    picture's button (a score, "video") is in its name; a page has one `h1` at every width and a card's heading
    comes one level under it.
- **A percent says 100 only when the whole is reached** (`wholePercent` in `format.ts`, 4.143.0): the rail's ring
  (and its spoken name), the run page's band, the Runs list and an instance's card read 99% at step 399 of 400.
  It is a run's own percent only: a send, a dataset job, a scoring and a setup stage round as before.
- **Open the classic UI:** a link in the settings menu and on every empty place page, to `/classic` (before 5.0.0
  **Back to the classic UI**, to `/`).
- Colours, type, spacing and radii only from the design guide's tokens (CSS custom properties); no raw colour values
  in `web/src` outside `web/src/guide/`.
  - That folder is the guide's copy (`SOURCE.md` there says how it is made): `tokens.json` is the guide's file byte
    for byte, `tokens.css` is written from it by `web/scripts/guide-tokens.mjs`, and `components.css` holds the
    guide's shared component rules.
  - `guideTokens.test.ts` fails when `tokens.css` and `tokens.json` disagree, when the app reads a token that does not
    exist, and when a colour has no light value.
- **Comfortable density (in the files since 4.129.2, switched on in 4.130.0):** the guide's larger scale for the
  overhaul (`docs/new-ui-overhaul-plan.md`): `comfortable-*` surfaces, text colours, type, control sizes, icon sizes
  and radii; the rail's sizes (`rail-width`, `rail-width-collapsed`, `rail-row`); section tints (`tint-blue`,
  `-amber`, `-orange`, `-violet`, `-teal`, `-pink`, `-neutral`, each a `-bg` fill and a `-fg` icon colour, on a
  section's icon tile only); and state fills (`ok-bg`, `ok-text`, `warn-bg`, `accent-disabled-bg`,
  `accent-disabled-fg`).
  - One attribute, `data-density="comfortable"` on `<html>` in `web/index.html`, points the usual names (`--bg`,
    `--panel`, `--text`, `--control-md`, `--text-body` and the rest) at the comfortable tokens; the rule is in
    `guide/components.css`.
  - No script sets or clears the attribute. Page rules that still name their own sizes in pixels keep them until their
    phase of the overhaul.

## Built files

- `web/dist/` is committed and marked `-text` in `apps/RulzTrainer/.gitattributes`.
- File names are stable (no content hashes): `assets/index.js`, `assets/vendor.js`, `assets/index.css`, so a UI change
  touches the small files only.
- `web/dist/BUILD_STAMP` holds `sha256:<hex>` over `web/src/**`, `web/index.html`, `web/package.json`,
  `web/package-lock.json`, `web/vite.config.ts`, `web/tsconfig*.json`, `web/.env` and `web/.env.*` (Vite builds them
  in, when there are any) and `web/public/**` (when it exists), each file's path (relative to `web/`, forward slashes)
  and content with CRLF turned into LF, in sorted path order.
  - Names match case-sensitively. Inside `src/` and `public/` only regular files count (links found there are
    skipped); the named files and the two folders themselves are read as they are.
  - A pytest recomputes it and fails when it differs, so a source change without a rebuild cannot merge. The same hash
    code is in Python (`rulztrainer/app/buildstamp.py`) and in `web/scripts/stamp.mjs`.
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
  `tests/golden/form_keys.py --write` computes and nobody edits: on a headless classic form with no Model rule wired,
  a config with one field changed is loaded (`Form.from_config`) and the controls that change are the candidates; each
  is put back alone and kept only when that moves the field in `Form.to_config()`.
  - A field the default model does not settle is tried on other models (a video model for the frame settings, SDXL,
    Z-Image, the Wan 2.2 experts, MiniMax H3); a few need another setting first (`sweep_split` with `sweep_async` on,
    `race_pick` with `race_follow`, `nvfp4_backward_cache` with the FP4 backward, `turbo_lora_2` on the Wan 2.2
    experts).
  - A hand-written exceptions table (with reasons) takes what neither direction settles; it is empty today. The schema
    test recomputes the map and fails when the file is stale.
  - One control may hold several settings (`datasets`: `datasets` and `dataset_dir`); one setting may need several
    controls (`lora_targets`: the `target_*` boxes; `sample_width` and `sample_height`: `sample_aspect` and
    `sample_mp`; `turbo_lora`: `turbo_mode` and `turbo_lora`; `model_path`: `model_preset` and `model_path`, the
    latter read only while the model is "Custom path / repo id").

### The settings draft (built)

One draft per server, held by the server, so a phone and a desktop edit one set of settings. It is the classic Train
form without a page (`webui.headless_form`, through `Hooks.form_factory`) with the classic form's Model rules
(`rulztrainer/app/rules.py`): a change sent here runs every rule the classic form runs on that change, **as on a
classic form whose wizard was never set up**.

The draft is the form with the wizard untouched: once a person has set up the classic wizard (which `.webui_form.json`
keeps across restarts), the classic page also puts the wizard goal's recipe over a model switch; the draft does not.

Its engine keeps the **Advanced state off** (Alpha follows Rank): the Advanced state is not a draft value (one draft,
many viewers, each with their own view level), it is never saved, and phase 3 decides how a viewer's level reaches the
engine. The draft is made on the first request that needs it.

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
  including what `to_config` refuses (an emptied number box is `null`).
  - The composite controls as their stand-ins keep them: `datasets` the ticked rows (`{"path", "resolutions",
    "repeats", "trigger"?, "class"?, "kind"?, "weight"?, "samples"?, "control_dir"?, "probe_face_prompt"?,
    "probe_body_prompt"?}`), `race_configs` and `merge_loras` their row lists.
  - A number that is not finite comes as text. `device` and `text_encoder_device` hold the control spec's neutral
    values (`cpu`, `auto`) until phase 3 fills them from this machine; `config` shows the same.
- `fields`: every key of `values`: `enabled` (false: greyed out on the classic page right now); `options` for a select
  or radio only, as `[value, label]` pairs (the model's refused choices already taken out); `note` where the engine
  holds a reason text for the key: the picked model's "Not available for <model>: ..." under a setting it does not
  take, and the greying rules' texts (Scale LR to alpha = rank; the weight noise controls; the schedule, warm-up and
  final share).
  - The other reasons come in phase 3: the prodigyplus locks (`learning_rate`, `lora_ema`, `max_grad_norm`: the
    classic page's note under Optimizer), `sweep_split` (greyed out while `sweep_async` is off), the controls the
    classic page hides for a model (visibility), and the Identity preset's status note (kept by the classic page, not
    saved with the draft).
- `config`: `Form.to_config().to_dict()`, or `null` when `to_config` refuses the form.
- `issues`: `[{"field"?, "key"?, "message"}]`, what the classic page would refuse now.
  - When `to_config` refuses the form (what classic Save and Start refuse with "A setting is invalid: ..."), that is
    the one issue and `config` is null.
  - Otherwise the run's own check, `TrainConfig.validate()` on a copy (which includes a race's checks, the part of it
    classic Start runs before starting; the wizard's review and the job run all of it): its first refusal, with
    `field` and `key` (the `form_key`) when a model's table (`capabilities.py`) raised it.
  - Not in `issues`: what classic Start checks on this machine at that moment (`webui._start_training`: a job or LoRA
    test already running, Hugging Face access, the Merge LoRAs files, the dataset, model and Turbo LoRA files
    existing, the job name taken by the queue; since 4.140.0 a taken job name is no refusal, see "4.140.0: a taken job
    name is numbered"): that comes with the Start route (phase 3).
  - `validate()` resolves the dataset paths, so an issue can depend on the machine. Issues describe the draft's state
    and are computed on every answer.
  - Working them out never fails an answer: whatever goes wrong while checking (a saved value the check cannot take,
    say a file name with a NUL character in a draft file from before the PATCH check) is itself the issue.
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
  `model_source` (the page offers single files only for a model that takes them, so the source is checked on the model
  this PATCH picks), then `turbo_mode`, then `optimizer` (their rules follow the model), then the rest in the page's
  order (the control spec's order).
  - Each value is set as a person's change (`.value = `), so every rule wired to it runs; deferred work then settles.
- **`skipped`**: `[{"key", "reason"}]`, values a person could not give on the page at that moment, checked as each key
  comes (after the keys before it have applied; from release 2 a key greyed out or hidden at its turn is tried once
  more after the others, see "Phase 3, release 2"):
  - a greyed-out control (`greyed out`);
  - a control the classic page hides (`hidden`, from release 2);
  - a choice not among its options;
  - a number box given anything but a finite number a float can hold or `null` (`null`: an emptied box, which is set; a
    JSON integer of 400 digits is `not a number`);
  - a switch or checkbox given anything but `true` / `false`;
  - a text box given anything but text, or text with a C0 control character other than tab, line feed and carriage
    return (code points 0 to 31: NUL above all, which no path or name can hold; a box of several lines takes the other
    three, and the control spec does not tell the kinds of box apart, so a one-line box takes them too) or a lone
    surrogate (a JSON escape of U+D800 to U+DFFF: UTF-8 cannot hold it, so no answer or file could);
  - a `datasets` value that is not a list of objects with a `path` the picker can hold (also a row whose text holds
    such a control character, or whose number is not finite or too large, as given or as the picker reads it:
    `"weight": "inf"`);
  - single files (`model_source`) for a model that reads Hugging Face only (the page hides that radio).
  - The other keys still apply. A skipped value is this request's answer, never an issue. Number boxes take numbers as
    the browser sends them (as floats: `32` is kept as `32.0`).
  - Up to 4.75.1 any other control the classic page hides was still taken; from release 2 of phase 3 it is skipped
    (`hidden`).
- **`overridden`**: keys of `set` that no longer hold the value asked for once the whole PATCH has applied (a later
  key's rule changed them: `optimizer` adamw with `finetune` on, whose rule sets adafactor).
  - A `datasets` value is compared as the picker keeps it: the picker keeps its rows in the order it first saw them
    and the spelling of a path it has seen (the classic list cannot be reordered), so a PATCH that asks for another
    order or spelling of the same folders is applied as the picker holds it and listed in `overridden`.
- **The answer**: 200 with the draft as GET answers it (its `notices` and `errors` are this PATCH's), plus `skipped`
  and `overridden`. The rev goes up by one only when the draft changed (the saved state before and after); a PATCH
  that changes nothing keeps the rev and writes no file.
- **500 `draft`**: a change that raised although it was checked first: the draft goes back to its state before this
  PATCH, at the same rev ("the draft is as it was").
  - A state that cannot be put back either gives a fresh draft (the defaults) at a new rev, saved at once so a restart
    does not bring back an older file, and the message says the draft was reset.
  - If that save fails too, the message says so: until a change is saved, a restart can bring back the older saved
    draft.
- **The keys PATCH takes**: every control of the form (Form.w and Form.extras) except `device` and
  `text_encoder_device` (this machine's GPUs: phase 3 fills them), `race_configs` and `merge_loras` (row lists the
  classic page's own row editors check row by row, which the key sweep that proved the draft's form matches the page
  left out; phase 3 brings their editors).
  - No key served or taken is a secret: no control or `TrainConfig` field holds a token, key or password (a test
    checks the names; `tokenizer_path`, `max_token_length` and `target_token_refiner` match the pattern and are none).

#### Persistence

- The draft is kept in `.webui_draft.json` beside `.webui_form.json` (`Hooks.draft_file`; git-ignored), written whole
  (a temporary file, then a replace) after every PATCH that changed it: `{"version": 1, "rev", "form": <values>,
  "preset_snapshot": <the settings from before the Identity preset, or null>, "prodigyplus_held": <the values of
  learning_rate, lora_ema and max_grad_norm from before prodigyplus locked them, {} while it is not the optimizer>,
  "hf_source_by_family", "turbo_none_by_family": <true while an HF-only family moved the model source to Hugging Face,
  or a family without turbo moved the turbo mode to none>, "explicit_arch": <[model_arch, preset, path]: the last
  loaded config's model_arch with the model fields it holds for, or null>}`.
  - The Advanced state is never in it.
  - `explicit_arch` is in force only while the form's model and path equal its own (another model picked and the
    loaded one picked back: in force again); a load replaces it, Reset clears it, and a restart or reload keeps it as
    saved when it is a well-formed triple of a known family, in force or not (else null).
  - While it is in force its family is the form's family everywhere (the effective family): the rules that change
    values (the limits an optimizer change applies again, the turbo mode's sample defaults, the Training data menu's
    preset), what is shown or hidden on the classic page and in `fields[key].visible`, the block count, and what
    `to_config()` keeps of the sample start and end pictures.
  - `to_config()` writes it as `model_arch` only where the path does not already say it (`rules.written_arch`: the
    type in force and `preset_arch(preset, path)` another family, else `"auto"` as before; the path's family alone is
    compared, never a single file's name, so a save and a load keep the type).
  - A listed model, or a Custom path whose name tells the same family, therefore still writes `"auto"`, also where a
    single file's name hides the path's family from `arch_name()` (it reads the path and the file name as one text,
    with either source: an older fault of its own); a typed load there writes `"auto"` as a load without the type
    does, and the two configs differ only where `from_config` takes a family's values from the loaded config's own
    `arch_name()` (the file quantization choices, the default LoRA targets), as up to 4.75.1.
  - The single-file fields never end the type: a file of another family under a written type is refused by the trainer
    when the run starts (`archs.detect_arch`).
  - `turbo_last` (the turbo mode before the last change) is not saved: restoring the form leaves it equal to the
    restored turbo mode (a file that holds it is read without it).
- On the first request after a start the server reads it back: a new form, `restore(form)`, then the engine's page
  state: the settings from before the Identity preset (switching it off still brings them back) and the values
  prodigyplus holds (restore puts the locked values back before the optimizer, whose rule would then hold those:
  leaving prodigyplus gives the user's values back) and what the model rules set by themselves (so leaving LTX-2.5
  after a restart still gives single files back, leaving Ideogram 4 the turbo LoRA, and a loaded config's model_arch
  still names the family: `restore(form, explicit_arch=...)` keeps it and, while it holds for the restored model
  fields, puts the values back under its limits and download formats, not those of the family the path names, so the
  values that family would refuse stay; a restore without it, a roll-back, keeps the form's own), with the Advanced
  state off.
  - A file written before `prodigyplus_held` (4.74.0 before its fix) loads as before, and one written before the model
    rules' flags (phase 3) too: none of them set.
  - The classic page keeps the same in `.webui_form.json`, and since 4.74.1 also the loaded config (`base`:
    `Form.base_state()`, put back with `Form.restore_base()` before the form), which the settings without a field come
    from (`to_config`); Reset puts back none.
  - Since release 2 of phase 3 it also keeps the setup Wizard's record of its family values (`wizard_model_auto`:
    `{family, applied, prev}` from `Wizard.model_auto_state()`; null while the Wizard is not set up or a load made the
    values the config's own), which `restore_page` gives to `Wizard.restore_model_auto` right after the set-up flag
    (the rule is under "A loaded model type stays with the run"); 4.75.1 reads a file with the member and ignores it.
  - Since 4.74.2 it also keeps whether the wizard's Save as path is one the user typed (`save_path_typed`,
    `last_save_path` from the engine's `page_state`; a state without them, the draft's included, is judged from the
    path and the job name: the job's own `configs/<job>.yaml` is the wizard's, any other path the user's).
  - The draft has no Load yet, so it has no loaded config to keep: Load comes to the draft in phase 3, and with it
    `base` in its file. The rev goes on from the saved one.
- A fresh draft is a restored one: like a fresh classic page (since phase 3) it applies the default model's own limits
  (`apply_family_support`, as `restore()` does), so on MOSS-Image the nine settings only video, SDXL or Z-Image models
  take are greyed out with their notes from the start, and a draft's `fields` are the same before and after a restart
  (the values and the config were the same already).
  - A file that cannot be read or used is moved to `.webui_draft.json.bad`, a line in the server's log says so, and a
    fresh draft starts at rev 0 (a page still holding a rev of the old draft could match it by chance; phase 3 adds a
    draft id to the rev check).
- One lock around every read and change: two PATCHes on one rev, one wins and the other gets 409. The issues check
  (`validate()`, which resolves the dataset paths) runs inside it, so a slow or missing drive slows every request to
  the draft (not the classic page); phase 3, with viewers that ask often, moves it out of the lock.

#### Still to come (phase 3)

`POST /api/v1/draft/from-classic` and `POST /api/v1/draft/to-classic` (the classic form's `.webui_form.json` is a
snapshot in the same keys), loading a config into the draft, Start from the draft, and the reasons and keys listed
above as phase 3's.

## Phase 2: Runs (runs on this PC)

Phase 2 adds the Runs list, the run page, the queue and a first Settings page. Everything here is for runs on this PC
and the Previous Runs records; vast.ai runs are listed from their records only (their live pages are phase 6). Every
rule of phase 1 holds: GETs need no token, every other method needs `X-RulZ-Token`, the Host check applies, handlers
that read files are plain `def`, nothing under `rulztrainer/app/` imports `webui` (webui's functions come as `Hooks`).

### Run ids: one id per run

- A run that has a Previous Runs record is `history:<record id>` everywhere: in the list, on its page and in the pill.
  The record that belongs to a job folder is the one its status.json's `run_id` names (the trainer writes it); for an
  older status.json without `run_id`, webui's `history_job_dir` rule decides.
- A job folder with no record (a run with no likeness data yet, or ever) is `local:<token>`. `local:` resolves for the
  current job's folder, the job folders of local records, and **job folders in the runs folders**: the folders with a
  `status.json` directly under `ROOT/output` and under the `output_dir` the classic page saved last (both, without
  duplicates; names starting with `_` skipped: `_history`, `_crops`, `_queue.json` ...).
- New kind **`queue:<entry id>`**: a run waiting in this PC's queue (the queue entry's own `id`). It has a summary and
  its settings, no files.
- `GET /api/v1/state`'s `run.id` and the `current` topic's are the canonical id. `GET /api/v1/runs/{id}` (and every
  run route) answers for any id that names the run, and adds `"canonical"`: when the page's id is not the canonical
  one (a `local:` run whose first record was just written), the page replaces its address with the canonical one.

### Removing runs from the list (since 4.136.1)

`POST /api/v1/runs/remove` takes 1 to 2,000 ids (`actions.REMOVE_MAX`) of `history:` and `local:` rows and answers per
run. Nothing in a job folder is ever touched.

- A run with a record loses the record (`history.delete_runs`), and the job folder that still holds it goes on the
  **hidden list**. So does the folder an "-imported" record was made from.
- A job folder with no record (a `local:` row) goes on the hidden list. Before 4.136.1 such a row was refused with 409,
  which refused every other ticked run with it.
- The hidden list is `_hidden_folders.json` in the run records folder, beside `_hidden_vast.json`:
  `{"<the local: token>": "<mark>"}`, no path. The mark is the folder's `status.json` `run_id` (`run:<id>`), else the
  time its `config.yaml` was written (`cfg:<ns>`). A folder is hidden only while its mark is the one it was hidden
  with, so a new run trained in the same folder shows again.
- `GET /api/v1/runs` leaves a hidden `local:` folder out (the live job is never left out), and `history.import_jobs`
  (the start-up import) makes no record of a hidden folder. The run's own address still opens.
- Import old runs pressed by hand (`POST /runs/import-old`, the classic button) empties the hidden list first
  (`history.unhide_folders`): every job folder on disk counts again.
- The classic Previous Runs tab's Remove hides the same folders (`webui.removed_run_folders`), so a run removed there
  no longer comes back at the next start either.
- `skipped` names what stayed, by id with the reason: a run that is running now, an id that is in no list any more.
  The page shows the run's name, never the id, and does not send a ticked run that is running.
- Refused whole, before anything is changed: a body that is not such a list (400), a race configuration (409
  `race_config`), a vast.ai or queue row (409 `state`: they have their own menus), a run records folder that cannot be
  written (409 `state`).

### Removing runs with their files (since 4.137.0)

The Remove dialog's tick box "Also delete the files of these runs" (off by default). Two calls, both in
`rulztrainer/app/runremove.py`:

1. `POST /api/v1/runs/remove-plan` `{"ids": [...]}` (1 to 2,000 ids) changes nothing and answers
   `{"runs": [Row], "folders": N, "bytes": N, "disposal": "recycle" | "permanent" | "mixed" | "none"}`. `Row`:
   `{"id", "files", "why", "bytes", "recycle", "token"}`. No path is in the answer.
   - `files: "delete"`: the run's job folder would be deleted; `bytes` is its size and `recycle` says it goes to the
     Recycle Bin (Windows, not a network drive) and not for good. That is what the server asks Windows for, not a
     promise: Windows deletes a folder for good when it is larger than the bin's limit, and still reports success.
   - `"keep"`: it has a folder that is never deleted, and `why` says why (the list below).
   - `"none"`: it has no folder of its own any more (the folder is gone, holds a later run of the same job, or another
     ticked id already stands for it): only the list entry goes.
   - `"skip"`: the run stays in the list (it is running now, or it is in no list any more).
2. `POST /api/v1/runs/remove` `{"ids", "files": true, "plan": {"<id>": "<token>"}}` does it.
   - Every id is looked at again first; a run whose row is no longer the one its token was made from (it started, a
     new run was trained in its folder, the folder moved) is left alone and named under `failed`.
   - Then, per run: the folder is deleted **first** (`Hooks.dispose_folder`: the classic's
     `rulz_fleet.move_to_recycle_bin`), and the record is removed only when that worked.
   - A run whose folder could not be deleted stays in the list, under `failed` with the reason (a file name at most,
     no path). A kept folder goes on the hidden list, as a Remove without the files.
   - Answer: `{"ok": true, "removed": N, "skipped": [{"id", "why"}], "failed": [{"id", "why"}], "deleted": {"folders",
     "bytes", "recycled"}}`. The page sends 20 runs a request (`REMOVE_FILES_BATCH`) and shows how far it is.

Which folder is a run's: only the one the resolver answers (`Run.disk_folder`), so for a record the folder that still
holds that very run. A record's `job_dir` is text from a JSON file, so `runremove.folder_refusal` also has to pass
before anything is deleted. A folder is **kept** when:

- it is a link or a junction to another folder;
- its real path is not strictly inside one of the runs folders (`Hooks.runs_folders`: output, and the folder Train saves
  to). A runs folder itself is never deleted;
- it holds the app's folder, the run records folder or a runs folder;
- a run that is running or waiting in the queue uses its job name (`Hooks.busy_job_names`);
- it holds other job folders (a `status.json` below it);
- the run came from a vast.ai instance: its downloaded files are removed on the GPUs page.
- the queue's file cannot be read, so a waiting run may use the folder (`runremove.QUEUE_UNREAD`).

Refused whole: `"files"` that is not true or false, a plan that does not hold a token for each id (400); a race
configuration (409 `race_config`); a vast.ai or queue row (409 `state`); a server without the delete hook (503). The
demo server (`scripts/demo_runs.py`) deletes for real, only inside its own throwaway `output` folder. The classic
Previous Runs tab has no such option.

### `GET /api/v1/runs`: the list

```json
{"rev": "<opaque>", "runs": [Row], "queue": Queue, "history": {"folder": "E:/runs/_history", "missing": false, "moving": false}}
```

`runs` is newest `started` first: every Previous Runs record, every `local:` job folder without a record, and the
current job (the canonical row, never twice). `Row`:

| Field | Meaning |
| --- | --- |
| `id`, `kind` | the canonical id and its kind (`history`, `local`) |
| `job`, `label`, `name` | the job name; the label the user gave (or ""); the name shown (`label`, else job and start time, as `history_label`) |
| `state` | `running`, `finished`, `failed` or `stopped`. **`running` only for the live job** of this PC (its process runs) and, from phase 6, a fleet run. A record still saying `running` that is not live is `stopped` with `interrupted: true` (the WebUI or the PC stopped under it; the classic table shows it as running). Exception: a vast.ai record (`where.place` vast.ai) keeps the state its last download said, because this PC cannot tell whether the instance still trains (phase 6's fleet view answers that). |
| `interrupted` | see `state` |
| `step`, `total` | numbers or null |
| `where` | `{"place": "this PC" \| "vast.ai", "detail": "RTX 5090 · $1.23" \| ""}` (the classic Where column) |
| `adapter`, `lr`, `model` | the classic table's Adapter text, the learning rate as a number, the model's name (`arch` label) |
| `best` | `{"score", "step"}` from the record's `probes.combined` (the highest point), or null |
| `last` | `{"face", "body", "combined"}` last smoothed probe scores (numbers or null) |
| `started`, `updated` | epoch seconds or null |
| `error` | the run's error line when it failed, else null |
| `experiment` | `{"name", "arm"}` or null |
| `files` | true while a job folder on this PC holds this run (Files, Log, Samples, the loss chart need it) |
| `race` | true for a race run (Compare, release 4a, does not take it) |

`Queue` (also the `queue` topic): `{"paused": bool, "hold": "<text>", "problem": "<text>", "waiting": [QueueRow], "recent": [{"job", "started"? , "error"?}],
"after": After | null, "autostop": Autostop | null}`. `QueueRow`: `{"id": "queue:<entry>", "entry": "<entry id>",
"job", "label", "added", "position" (0 first), "steps", "model", "adapter", "error"}` (`error`, since 5.37.0: why its last try to start failed, while the queue is paused; else
null). `hold`: the automatic LoRA test the next
run waits for, `""` for none, with nothing waiting or while paused. `problem` (absent from an older server): the queue
file is damaged (and the name it is kept under) or cannot be read, `""` when it is fine; the Runs page says it over the
list, with nothing waiting too.

`After` (only to a browser on this PC, null otherwise, as the classic page shows it only there): `{"action":
"nothing|sleep|hibernate|shutdown|command", "counting": bool, "held": bool, "seconds_left": int|null, "notice":
"<last notice>"}` (`counting`: a countdown runs or waits; `held`: it waits for a download from vast.ai, `seconds_left`
is null then, and a full countdown starts when the download ends).
`Autostop` (vast.ai instance only, else null): the Monitor's autostop box (`armed`, `seconds_left`, `can_stop`, the
box's text).

`rev` changes when anything in the answer except the live job's progress changes; the live job's progress comes from
the `current` topic, which the list lays over its row.

### `GET /api/v1/runs/{id}/status`: what the run page draws

```json
{"id", "canonical", "kind", "state", "interrupted", "where", "files": true,
 "status": {...} | null, "record": {...} | null, "activity": {...} | null,
 "notes": {"near_duplicates": "", "working_rate": "", "region_watch": "", "second_gpu": {...} | null}}
```

- `status`: the job folder's `status.json` (only while that folder holds this run), cleaned: a number that is not
  finite becomes null; every path the trainer wrote (`samples`, `saved`, `states`, `probes[].images`, and any other
  path) is made relative to the run's folder (`samples/x.png`), and a path outside the folder is dropped.
  - A bare file name in one of those keys (the watch tables' `image`, beside their dropped `path`) has no folder in it
    and stays. A `queue:` run has none.
  - The page computes the Monitor's charts, chips, tables and banners from it, as the classic Monitor does. Two keys are
    warning banners: `side_job_error` (a save, a probe or a sample round that failed; the run itself was not stopped by
    it, and the banner says so in every state; the trainer drops it once the same job works again) and `training_notice` (the settings of this run that are off or have no
    effect, and why).
  - `side_job_error` can hold several errors, joined with ` | `. `training_notice` is one text made of sentences. Both
    keys are absent when there is nothing to say. A vast.ai run's status carries both; the view of one race
    configuration does not, the race's own view does.
  - The best likeness is the controller's (`likeness.best`), else the highest combined score of the probes (a race has no
    best of the controller's own). The Overview and the Best chip of Charts take it from the same place (`likenessNow`).
- `record`: for a `history:` run, the record without `config_all`: `identity`, `probes`, `probe_raw`, `sweeps`,
  `clock`, `clock_racers`, `clock_of`, `config`, `maps`, `state`, `step`, `total`, `source`. When `status` is null (the
  job folder is gone or holds a later run) the page draws the likeness and identity charts and the region sweeps from
  it, and says what was not kept (loss chart, samples, log, files).
- `activity`: the classic run strip's line while the run is live (`run_activity`), else null.
- `where`: `{"place": "this PC"|"vast.ai"|"SaladCloud", "detail"}`: vast.ai for a `fleet:` run and for a record whose `source` is a
  vast.ai instance (`detail` is its GPU, when known). The page offers Stop (its button reads "Stop and save" since
  4.133.0) and Kill only for a running run on this PC; for a running vast.ai run it points to the classic Fleet tab
  (the server refuses Stop and Kill on it with 409).
- `notes`: texts the classic Monitor shows, made by its own functions (`near_duplicate_note`, `working_rate_text`,
  `regionwatch.describe`, `second_gpu_text`), "" or null when there is nothing to say.

### `GET /api/v1/runs/{id}/pictures`

```json
{"rev", "images_rev", "source": "folder" | "kept" | "none",
 "probes":  [{"step", "summary", "images": [{"url", "kind", "seed", "person"?, "racer"?, "prompt"?, "face"?, "body"?, "combined"?}]}],
 "samples": [{"step", "summary", "images": [{"url", "media": "image|video|clip", "poster"?, "prompt_index"?, "racer"?, "score"?}]}],
 "newest":  [{"url", "media", "poster"?, "name", "modified", "score"?}]}
```

- `images_rev`: the `run.images` topic's rev, taken just before the answer was read: the page reads the answer again only
  when the topic says another one.
- `probes` and `samples`: newest step last, grouped as the classic galleries group them (webui's `probe_steps` and
  `sample_steps`, through hooks), with each image's own scores. `newest`: the Samples tab's list (the folder's
  `samples/` pictures, newest first, at most 120; a video or clip beside a still as `sample_media` pairs them).
- `url` is opaque to the page: `/api/v1/runs/{id}/files/<path>` for a job folder's files, `/api/v1/runs/{id}/kept/<path>`
  for what the Previous Runs record kept (`<history folder>/<record id>/`: probe copies, maps). `kept` follows every
  rule of `files` (the same path checks, headers and types), inside that record's own folder only.

### `GET /api/v1/runs/{id}/maps`

The Training maps tab's data for the run (from the job folder's `training_maps/`, else the record's kept copy): the
steps, the probes and each map's picture `url`, in the shape `rulztrainer/trainmaps.py` reads them, so the page can show
one step and play through them. `{"steps": [], ...}` when the run made none.

### `GET /api/v1/runs/{id}/log?lines=N`

`{"lines": [...], "size": <bytes>, "url": "<download url of train.log>" | null}`: the last N lines of `train.log`
(default 400, at most 2,000).

### `GET /api/v1/runs/{id}/saved`

The Monitor's saved files (`JobFiles`, through `job_loras` and `group_job_loras`): `{"groups": [{"title", "files":
[{"name", "url", "size", "modified", "step", "kind", "likeness", "likeness_of", "best"}]}], "states": [{"name",
"size"}], "zips": {"loras", "logs", "probes", "samples"}, "comfyui": bool}`.

Since 4.138.0 a best file (`kind` `best`, `best_face`, `best_body`, `holdout_best`) has its `step` and `likeness` too,
read from the file's own header (`ss_steps` and the score the trainer wrote there; null when the header has none), and
`likeness_of` says which score that is (null: the probe likeness, else `"face"`, `"body"` or `"held-out"`).

`url` downloads the file (`files`, as an attachment); each `zips` entry is the URL of that ZIP
(`/api/v1/runs/{id}/zip/<kind>`) or null when there is nothing to put in it; `comfyui` says whether Copy to ComfyUI
works here (not on a vast.ai instance).

`send_studio` (bool, since the Send to release) says whether Send to RulZ Render is offered: `comfyui` is true, the
page is on this PC (`security.is_local_viewer`), and the launcher's shortcut is there (see "Send to" at the end).

### `GET /api/v1/runs/{id}/config`

`{"config": {...}, "missing": [keys the record did not keep], "changed": [keys whose value differs from TrainConfig()'s
default]}` (`history.full_config`). The page labels keys with `/api/v1/schema`.

### Writes (token; `409 {"error": "state"}` when the run's state does not allow it)

| Route | Does |
| --- | --- |
| `POST /api/v1/runs/{id}/stop` | the live job only: the classic `stop_training` (a `STOP` file; saved after the step) |
| `POST /api/v1/runs/{id}/kill` | the live job only: `kill_training` (pauses a waiting queue, disarms autostop). The page asks first, with the classic text |
| `POST /api/v1/runs/{id}/save-now`, `POST /api/v1/runs/{id}/sample-now` | the live job only: one save, or one round of samples, after its current step (`livereq.ask`: a `SAVE_NOW` or `SAMPLE_NOW` file the trainer takes). Only when its status offers it: `status.requests` is `{"save": "", "sample": ""}` while the run trains its steps, a text there says why not, and no `requests` means not now (loading, past the last step, an older Trainer). 409 with the reason otherwise, or while it is stopping |
| `POST /api/v1/runs/{id}/race/drop` `{"name"}` | the live race only, `name` one of its configurations: `request_race_drop`. The page asks first |
| `POST /api/v1/runs/{id}/race/pick` `{"name"}` | a relay race waiting for a pick: `request_race_pick` |
| `PATCH /api/v1/runs/{id}` `{"label"}` | a record only: rename (`history.set_label`; "" gives the job and date back) |
| `POST /api/v1/runs/remove` `{"ids": [...]}` | Remove from the list; the files stay (since 4.136.1 a `local:` row too; see "Removing runs from the list" below). Answer `{"ok": true, "removed": N, "skipped": [{"id", "why"}]}`. The page asks first |
| `POST /api/v1/runs/remove-plan` `{"ids": [...]}` | What Remove **with the files** would do to each run, changing nothing (since 4.137.0; "Removing runs with their files" below) |
| `POST /api/v1/runs/remove` `{"ids", "files": true, "plan": {id: token}}` | Remove from the list and delete the job folders the plan named (since 4.137.0). Answer `{"ok", "removed", "skipped", "failed", "deleted": {"folders", "bytes", "recycled"}}` |
| `POST /api/v1/runs/{id}/trim` `{"keep": N, "apply": false}` | Keep newest N (`trim.trim_checkpoints`): `apply: false` answers the plan (files, bytes, refusal), `apply: true` moves them. The page shows the plan before it applies; its button is off while the number's box is empty. 409 `state` while the queue's file cannot be read |
| `POST /api/v1/runs/{id}/report` | the run report (`runreport.generate`) into the run folder; answers the files' URLs |
| `GET /api/v1/runs/{id}/likeness.xlsx` | the likeness spreadsheet (`likeness_export.export`), for a run with probes |
| `POST /api/v1/runs/{id}/comfyui` `{"name", "how"?: "replace"\|"both"}` | Copy to ComfyUI, as the classic Files box does: `{"result": "copied"\|"same", "targets", "copied", "note"}` (`copied`: the files it wrote; the page words it as the classic: "Copied X to <folder>" or "Already in ComfyUI: X", then the `note`). With the info card on, also `"card": {"written": bool, "note": str}` (see "The info card" below); the page shows `card.note` as its own toast |
| `GET /api/v1/runs/{id}/zip/{kind}` | `loras`, `logs`, `probes`, `samples`: the classic ZIP downloads, by run id |
| `POST /api/v1/queue/pause` `{"paused"}` | pause or resume the queue |
| `POST /api/v1/queue/clear` | remove every waiting run (the page asks first: "Remove every waiting run? The running one keeps going.") |
| `DELETE /api/v1/queue/{entry}` | remove one waiting run |
| `POST /api/v1/queue/{entry}/move` `{"to": <position>}` | move a waiting run (up, down or dragged) |

Run again, Continue, Open in Train and Queue again open the Train page, which phase 3 brings; Intruder reduction and
Model card are phase 4.

### Settings (`/app/settings`)

- `GET /api/v1/settings`: `{"local": bool, "history": {"folder", "missing", "moving"}, "notify": {"configured": bool,
  "channels": n} , "after": After | null, "autostop": Autostop | null, "pc": {"keep_awake": bool, "gpu_busy_warn_gb": number, "windows": bool,
  "auto_test": bool | null, "auto_test_last": {"note", "state"}}}`.
  No notification address is in it. `pc.windows` is true when keeping awake does anything here (Windows, not a
  vast.ai instance): the "This PC" card shows its keep-awake box only then.
- Notifications, exactly as the classic dialog (`rulztrainer/notify.py`, `.rulz_settings.json` key `notify`), **local
  only**: `GET /api/v1/settings/notify` (the full settings, addresses masked), `PUT /api/v1/settings/notify`,
  `POST /api/v1/settings/notify/test` `{"channel"}`.
  - A channel is `{"id", "kind", "url_masked", "has_url", "enabled", "events", "send_pictures", "link"}`; a save sends
    `url` in place of the two address fields. `send_pictures` and `link` are off unless sent as `true`. The former
    `pictures` key is ignored and not carried over: its box did nothing, so a tick there must not start uploads.
  - They add a picture (`rulztrainer/notify_media.py`) and a link to the finished, failed and stopped messages only:
    `run_finished`, `run_failed`, `run_stopped`, `fleet_run_done`, `fleet_run_failed`. The link is
    `<tailscale_url>/app/runs/<id>/pictures` (`local:<token>` or `fleet:<key>`); `tailscale_url` is a top-level key of
    `.rulz_settings.json`, a list of `{"url", "pid", "created"}`: a WebUI that serves over Tailscale adds its row and
    takes it out when it stops. A row whose process no longer runs is not used, so a killed WebUI leaves no link.
  - The picture is from the run that ended only: files older than its start are not sent, nor what an earlier run's
    `status.json` names.
  - The generic webhook's JSON may then hold `picture` `{"filename", "mime", "base64"}` and `link`, beside `title`,
    `text` and `event`. It never holds a local path. Without them every request is as before.
- When the queue ends, **local only**: `PUT /api/v1/settings/after` `{"action", "command"}`,
  `POST /api/v1/settings/after/cancel`.
  - `action` "command" with an empty or blank `command` is 400 `bad_request` ("Type the command first."); the page keeps
    Save off until there is one.
  - While only a download from vast.ai is in the way, the countdown is held (the action stays chosen) and a full one
    starts when the download ends. Runs, sends, LoRA tests and rendering that are still going when it ends call the
    action off.
- This PC (`rulztrainer/awake.py` and `gpubusy.py`, `.rulz_settings.json` key `pc`, the classic Monitor's Queue
  section), **local only**: `PUT /api/v1/settings/pc` `{"keep_awake": bool, "gpu_busy_warn_gb": number, "auto_test":
  bool}`, one or more → `{"ok": true, ...}` with the whole `pc` object. None of them, or a value of the wrong
  type or range, answers 400 `bad_request` and saves nothing (the page shows "A number from 0 to 64." under the box for
  such a `gpu_busy_warn_gb`; the box takes one comma as the decimal point). `windows`: whether `keep_awake` does anything here (the
  new UI shows its box only then; the card and the GPU warning are always there).
  - `{"pc": {"keep_awake": true, "gpu_busy_warn_gb": 2.5}}` is the default, also for a missing or broken value; other
    keys of the file, and under `pc`, are kept.
  - A vast.ai instance takes `gpu_busy_warn_gb`; a body with `keep_awake` or `auto_test` answers 409 `state` there.
  - `auto_test` (`rulztrainer/autotest.py`, its own key `{"auto_test": {"on": false}}` in `.rulz_settings.json`, off by
    default): a finished run of this PC is tested (Test LoRAs) before the next queued run. `null` on an instance: the
    page shows no switch. `auto_test_last`: `state` `waiting`, `testing`, `done`, `failed`, `stopped`, `skipped` or
    `""`, and `note`, the sentence to show (which run waits, is tested, or how the last one went; a run that was not
    tested says why). While it is on, `GET /api/v1/draft/summary`'s `issues` has an `info` entry that says whether this
    run will be tested. Waiting tests count in the after-queue blockers and keep the PC awake. No run setting and no
    new route. New notification events `test_finished` and `test_failed` (local, ticked in a new channel; a saved
    channel keeps its own list); neither carries a picture, a link or an error's own words (those are in `note`). A
    finished run that is not tested has the reason in its own message.
  - Two more local events, ticked in a new channel: `queue_paused` (a run could not start, so the queue paused) and
    `autostop_failed` (an instance could not stop itself after its runs, or is still on after
    vast.ai accepted the stop; told once while the stop is tried again).
  - `gpu_busy_warn_gb` (0 to 64, 0 = off): a GPU the run uses on which other programs hold that many GB or more (MiB /
    1024, from `nvidia-smi`, matched to `cuda:N` by PCI bus id) gives a warning, never a refusal. It is a `warning`
    entry (`blocks: []`) in `GET /api/v1/draft/summary`'s `issues` (from the last GPU sample, none older than 30 s; with
    none, the summary waits at most 1 s for the reading it starts), and `" Warning: <text>"` after the message of a start (direct or queued, not an
    out-of-memory restart), whose `train.log` begins with `[gpu] Warning: <text>`. Left out: GPUs the app is using (its
    run, a LoRA test (every GPU), scoring, an intruder run, Render on this PC) and for 30 s after; the WebUI process's
    own torch memory is taken off. A send to vast.ai never carries it. No new route, event or run setting.
  - While `keep_awake` is on, the WebUI asks Windows not to go to sleep by itself (the display may) while a run is
    going, a queue that is not paused has waiting runs, a LoRA test or scoring runs, a Render on this PC helper is switched on (idle or
    not), the Fleet has active runs, or waiting runs in a queue that is not paused, a send is going, waiting or running
    (not an interrupted one), a download from vast.ai is going, or the after-queue countdown is on (running or held). `rulztrainer.train` holds a request of its own for its run, so a
    run that outlives the WebUI is covered. The request is dropped before the after-queue action.
- The save folder of the Previous Runs (`history.plan_save_folder` / `apply_save_folder`): `PUT
  /api/v1/settings/history` `{"folder", "mode"}`, answered with the plan first as the classic does. Only the native
  folder dialog is local-only; a typed path is not.
  - `{"folder"}` alone answers `{"plan"}` and changes nothing; with `"mode": "move"` or `"fresh"` it is done.
  - `POST /api/v1/settings/history/resume` and `POST /api/v1/settings/history/cancel` finish or undo a move that was cut
    off.
- On a vast.ai instance: the autostop switch and "Stop the instance now" (it asks first), as the Monitor offers them
  there.
  - `PUT /api/v1/settings/autostop` `{"armed": bool}` gives `{"ok", "armed"}`.
  - `POST /api/v1/settings/autostop/stop-now` gives `{"ok", "message"}`.
  - Both answer 409 `state` anywhere but on an instance that can stop itself.
- Downloaded models (`rulztrainer/app/modelroutes.py`, `rulztrainer/modelstore.py`). Models are only deleted on a
  vast.ai rental; on a PC the list is empty with `"on_rental": false`.
  - `GET /api/v1/models/downloaded`: `{"on_rental", "busy", "unresolved", "entries", "ticked_bytes",
    "ask_on_model_change", "draft_unreadable"}`.
  - `POST /api/v1/models/checklist` `{"id", "rev"}`: the same list for the model just picked in the draft.
  - `POST /api/v1/models/delete` `{"ids", "id", "rev"}`, or `{"ids", "manual": true}` from Settings: 1 to 500 ids.
    Answers `{"freed_bytes", "deleted", "refused", "failed", "error", "unresolved"}`; 409 `refused` off a rental, or
    when the Train settings cannot be read.
  - `GET` and `PUT /api/v1/models/settings`: `{"ask_on_model_change": bool}`.
- The ComfyUI LoRA folder, exactly as the classic Files box's gear dialog (`JobFiles.open_comfy_settings`,
  `rulztrainer/comfycopy.py`, `.rulz_settings.json` keys `comfy_loras`, `comfy_subfolders` and `comfy_card`). Not local-only (the
  classic dialog is not); not offered on a vast.ai instance (the classic hides it there: these routes answer 409
  `state` on one).
  - `GET /api/v1/settings/comfyui` → `{"folder": str, "subfolders": bool, "card": bool, "available": bool}`
    (`available` false on a vast.ai instance; `card`: write an info card beside each copy, true unless saved off).
  - `PUT /api/v1/settings/comfyui` `{"folder", "subfolders", "card"?}` → `{"ok": true, "message": "ComfyUI LoRA folder
    saved"}` (without `card` the saved choice stays; a `card` that is not true or false answers 400);
    a folder that is not empty and not a directory answers 400 `bad_request` "Not a folder: <folder>. Nothing was saved." (an
    empty folder clears the setting, as the classic Save does).
  - `POST /api/v1/settings/comfyui/detect` → `{"found": [folder, ...]}` from `comfycopy.detect` (the RulZ ComfyUI
    Launcher's config); an empty list means "No ComfyUI found through the RulZ ComfyUI Launcher; type the folder."
  - `POST /runs/{id}/comfyui` answers 409 `comfyui_folder` while no folder is set or it is not a folder; the page then
    opens the same folder form (as the classic Copy opens the dialog).
- The info card (`rulztrainer/comfycard.py`), written by every Copy to ComfyUI (both UIs, a fetched instance file and
  Send to RulZ Render, also when the file was already there) unless `comfy_card` is false:
  - `<name>.rulz.json` beside the copy, `<name>` being the copy's stem (a pair of expert files: one card under the
    shared stem): `{"version": 1, "made_by": "RulZ AI Trainer", "trainer_version", "files": [{"name", "sha256"}],
    "family", "trigger" (or "triggers": [..] for several subjects), "strength", "strength_source": "test pick" |
    "not tested", "steps", "cfg", "turbo_lora"?, "turbo_lora_2"?, "turbo_strength"?, "sample_lora"?, "sample_lora_strength"?, "companions":
    [{"name", "strength"}], "notes"?: [str], "preview"?: {"name", "sha256"}}`. Fields that cannot be read are left out.
    LoRAs and models are named by file name (a Lightning pair with its release folder); no path, prompt or score.
    An already distilled model gets no `turbo_lora`; a Lightning pair gives its own steps and CFG.
  - `<name>.preview.png`: the picked column's best picture, else a likeness probe of the file's step, pixels only.
  - A `.rulz.json` without our `made_by` is left alone and no card is written; a `.preview.png` that our card does not
    list by its hash is left alone. `card.written` false never changes the copy's answer.
  - With the card switched off nothing is written or removed; `card` is in the answer only when a card there names an
    earlier file.
- Every local-only route is in `security.LOCAL_ONLY_ROUTES` and refuses a proxied request (403 `local_only`). The set
  stays exactly the classic one.

### Live topics (phase 2)

`subscribe` may carry `"run": "<id>"` for the run topics: `{"type": "subscribe", "topics": ["current", "machine",
"run.status", "run.log", "run.images"], "run": "history:elena_v3-20261208-091200"}`. A topic's value is read only while
a connection subscribes to it, at most once per its interval however many pages ask (per run id for the run topics).

| Topic | `data` | Checked |
| --- | --- | --- |
| `runs` | `{"rev"}` of `GET /api/v1/runs`; the page fetches the list again when it changes | every 2 s |
| `queue` | `Queue` (above) | every 1 s |
| `run.status` | first `{"id", "full": <GET status answer>}`, then `{"id", "diff": {"set": {k: v}, "drop": [k], "slide": {k: {"drop": n, "append": [...]}}}}` over `status`'s top-level keys; `slide` carries a capped list (`losses`, `step_times`, `grad_norms`, `id_losses`, `probes` ...) that moved on by `drop` items at its start and `append` at its end; any other change of a list is a `set` | every 1 s |
| `run.log` | `{"id", "append": [lines]}`, or `{"id", "reset": true, "lines": [...]}` when train.log was replaced | every 1 s |
| `run.images` | `{"id", "rev"}`: the pictures, maps or saved files changed; the page fetches what it shows again | every 3 s |
| `gpus` | this PC's GPUs and memory, as the Monitor's machine tiles show them (`{"gpus": [{"index", "name", "vram_used", "vram_total", "load", ...}], "ram": {...}}`) | every 2 s |

### As built (server notes, phase 2)

Where the server differs from or adds to the text above:

- **`rest` in `run.status` diffs.** A diff is `{"id", "diff": {set, drop, slide}, "rest": {...}}`: `rest` holds the
  changed members of the answer other than `status` (`state`, `interrupted`, `activity`, `notes` ...), whole. The first
  message is `{"id", "full": <the status answer>}`; a run that cannot be read is `{"id", "missing": true}`.
- **`run.log`** is `{"id", "reset": true, "lines": [...]}` first (and again when train.log was replaced), then
  `{"id", "append": [lines]}`.
- **`gpus`** is `{"gpus": [...], "ram": {"used", "total"} | null, "bucket_download": {"state", "gb"} | null}`:
  `bucket_download` is the model download banner (from `machine.bucket_download` on the models folder), null when no
  download is going. Units: `vram_used` and `vram_total` in MiB (nvidia-smi), `load` in percent, `ram` in GB.
  `bucket_download.state` is `running`, `failed` or `done` (no banner for `done`, as the Monitor).
- **`GET /runs/{id}/log` has `console`**: the last 30 lines of `console.log`, only when the run is not live and its
  status has an `error` or no `done`; otherwise absent or empty. The `run.log` topic does not carry it.
- **`GET /runs/{id}/kept/{path}`**: the second file root of a `history:` run, the kept folder `<history>/<id>/` (kept
  probe pictures, `maps/`), with the same containment checks and headers as `files`. A run without a kept folder
  answers 404. Kept pictures and maps carry `.../kept/...` urls.
- **Row `id` is always canonical**; the run answers add `canonical`. `queue:<entry>` answers `state: "queued"`.
- **A `history:` run whose job folder now holds a later run** answers from its record and kept copies only (status
  null, no files); `trim`, `report` and `comfyui` answer 409 for it.
- **Local-only routes** (registered in `security.LOCAL_ONLY_ROUTES`, a proxied request gets 403 `local_only`):
  `GET|PUT /settings/notify`, `POST /settings/notify/test`, `PUT /settings/after`, `POST /settings/after/cancel`,
  `PUT /settings/pc`, `POST /settings/pick-folder`. A notification address is never sent back: `GET` shows
  `url_masked` and `has_url`, and a save with an empty `url` keeps the saved one.
- **Queue move**: `POST /queue/{entry}/move {"to": n}` (position, 0 first) uses the new `TrainQueue.move_to`.
- **Per-run cache**: the server keeps the last 8 run ids' topic values (`live.RUN_CACHE_KEEP`); a ninth drops the
  oldest.
- **Measured** (scripts/demo_runs.py, the `big` run, 3,000 steps, `losses`/`step_times`/`grad_norms` capped at 2,000,
  samples every 500 steps, probes every 250): the cleaned status is 47,922 bytes; one `run.status` tick that adds a
  step to each capped series is 191 bytes.

### Pages

- `/app/runs`: the list, grouped Running, Queued, Finished, Stopped or failed; filter by state, place and text; tick
  runs (Remove; Compare opens `/app/compare?runs=...`, filled in phase 4 release 4a). A phone shows each run as a card.
- `/app/runs/<id>` and `/app/runs/<id>/<view>`, `view` one of `overview`, `pictures`, `charts`, `maps`, `log`,
  `files`, `settings`.
- `/app/settings`: the first Settings page.
- Since 5.0.0 the classic header has **Back to the new UI** (to `/app/`) and the gear menu **Open the classic UI** (to
  `/classic`). Before: the classic header has a **Try the new UI** button (to `/app/runs`: the Runs pages are the first finished part; it
  may move to `/app/` once Train is built in phase 3); the new UI keeps **Back to the classic UI** in the gear menu
  and on the placeholder pages.

### The run page and the Runs list as drawn (since 4.133.0, board B3)

The data, the routes and the actions above are unchanged; this is the layout only.

**Run page.** Three parts, top to bottom:

1. The header, which stays in place: a back button to Runs beside the run's name (a long name wraps beside the
   button), the state badge, where it runs, the experiment badge, then the actions (Stop and save, Kill, Stop run and
   Download now for a run on an instance, Compare configurations for a race, More actions).
   - Stop and save asks first (Keep running / Stop and save). It says that the LoRA is saved after the current step, and
     that the next waiting run then starts when one waits and the queue is not paused. While a stop or kill is on its way
     its button is `aria-disabled`, not `disabled`, so it keeps the focus.
   - Under it the activity line of a running run and the instance panel of a run on vast.ai. Then the seven views as
     pills with an icon; the current one is filled (`aria-current="page"`). The pills wrap; on a phone they scroll
     sideways.
2. Under the pills, on every view but the Overview, one progress line: the step (or the stage while it sets up or
   counts its own work), a bar, the percent, the time left or how the run ended, and the model line.
3. The view. It scrolls; the header does not. On a phone the whole page scrolls, the header with it.

`runBandModel.ts` makes the words and the share for both the line and the Overview's band from one input, so they cannot
disagree: a waiting run has no ring, a counting stage and a setup with no share turn a ring with no number, a setup
with a share shows the setup's share (never beside the word "Step"), and an ended run keeps where it got to and says
how it ended.

**Overview.** One column that scrolls:

1. The band. Left: a ring with the percent (accent while it runs, green when finished, amber when it failed, grey when
   stopped), the step, the time left with a clock, the stage with what the status says about it, and the model line
   (model, adapter, when it started).
   - A waiting run has a clock tile in place of the ring and its "Starts when" line.
   - Right: the key numbers, a `<dl>` of tiles, each with a tinted icon: Likeness (with the best score and its step,
     and the scale's note), Face and body, Loss (with the average, or "Not kept"), Learning rate (with the working
     rate), Clarity when the run has it, and Held-out identity when photos are held out (since 5.24.0: the subject's
     share of its starting error gone on them at the last sweep, with the best; in a race the highest configuration's). The Step and Stage tiles of before are the band's left half.
2. Notices, the race's configurations (they wrap), the run's second-GPU note.
3. Newest pictures: the newest samples large, the newest probes with their score, each group with its step.
4. The Likeness and Loss charts side by side, 300 px high.

Widths (the window's): from 1856 px the newest pictures stand in a column beside the rest, so a full-HD window shows
the band, the charts and the pictures at once; below 1456 px the band's two halves stack and the numbers take as many
columns as fit; below 900 px the charts stack; below 700 px (a phone) the pictures are strips that scroll sideways.

**Charts.** Axis, legend and tooltip text is the caption token's size (14 px), read at run time with the colours. A
run's own lines: the main one `--text`, face and the smoothed loss `--chart-1`, body `--chart-2` dashed; a race's
configurations keep `--text`, `--warn`, `--ok`, `--muted` with dash patterns. A fixed 0 to 100 axis is cut in four.
The best point is a green ring 14 px wide. The plot's margins follow its labels (`containLabel`).

**Runs list.** Each run is a card row of five parts: the tick box; the name with two lines under it (what the row is:
model, experiment, a stop or an error, a waiting run's "Starts" line; then adapter, place and start time, which were
columns before); the state; the progress (a running run has a small ring, its percent and step, and the time left);
the best likeness; the row's menu or a waiting run's queue buttons.

Grouping, filters, ticks, the queue's drag and drop and the phone's cards are unchanged. A row has no thumbnail: the
list's rows carry no picture, and a request per row for one is not worth its cost.

### Compare and Test LoRAs as drawn (since 4.134.0)

The layout, the data and the requests are as before; this is the scale only (phase 5 of the overhaul plan).

- Every size comes from the type tokens (`compare.css`, `tests.css`, `extras.css`, `intruder.css` and
  `raceExtras.css` are in `typeScale.test.ts`'s list); nothing is under 14 px.
- A Compare chart is 260 px high (`CHART_H` in `compareChart.ts` and `.cp-plot` are the same number). The name at a
  line's end is the caption size, cut at 14 characters, in 136 px of room at the right; two names whose boxes would
  meet are both left off, as before. The experiment's dot chart has a band of 60 px per arm and the same text size.
- A side panel (Pick this file, Test LoRAs, Average, Score sample folders): the title is the card title, a section's
  heading the label size, a tick box or radio button 20 px.
- A test's page has the run page's header: a back button (`Back to Compare`) and the name as the page title. Its
  picture grid has a 200 px label column and columns of at least 180 px that grow to 320 px when there is room
  (128 and 160 px on a phone, where the grid scrolls sideways).
- The blind view: X and Y are the section-title size and the vote buttons the large control height.
- Test LoRAs: why Start is off (the first problem of the draft, a failed check or the check's `refusal`) stands above
  Start in the footer, which does not scroll.
- A test's page shows the error of a failed test and the reason of a refused one in the error box; the other notes stay
  plain.

### Datasets, GPUs and Send as drawn (since 4.135.0)

The layout, the data and the requests are as before; this is the scale only (phase 5 of the overhaul plan).

- Every size of `datasets.css`, `gpus.css` and `pathBrowse.css` comes from the type tokens (all three are in
  `typeScale.test.ts`'s list); nothing is under 14 px, a `<small>` included.
- The Datasets list: a card is at least 320 px wide and shows up to four of the dataset's pictures 120 px high. A
  badge too long for its card wraps inside it. A dataset's page keeps its grid (the Columns choice; two columns on a
  phone); a caption box shows the same focus ring as an input. A box with no text that is saved shows "No caption"
  (warning colour), not "Saved". A `.json` beside a picture is not mentioned when the model reads `.txt`: training does
  not use it.
- The Captions part of a dataset's Check also lists "No caption: N pictures". The count is `matching` of
  `GET /pictures?show=no_caption&limit=1`; its button opens the Pictures tab with the No caption filter. "No caption
  problems found" shows only when that count is 0.
- The GPUs page's own box is `.gp-page`. Plain `.gp` is the Guided page's path of steps (`guided.css`); a class has
  its plain rule in one style sheet only, and `classNames.test.ts` fails on a second one.
- Send to vast.ai: the plan and the list of targets are stacks with a step between parts and a larger one before a
  section; a section's heading is the label size. A list with no rows draws nothing. The last button says what it does
  (Send, Start and send, or Rent for its price and send); the reason it is off is beside it in the footer.
- Rent on the GPUs page: the question says once that it bills until it is stopped (`no_timer_note`, or `billing_note`
  from a server without one) and once how long the credit lasts.
- The folder browser's dialog is as wide as its list needs (48rem, less on a narrow window); nothing in a dialog
  scrolls sideways. A row is the small control height (the large one on a phone or a touch screen, as before).

### Settings, help, search, the first-run guide and the dialogs as drawn (since 4.136.0)

The layout, the data and the requests are as before; this is the scale only (the last part of phase 5 of the overhaul
plan).

- No style sheet of the app sets a font size in pixels: `typeScale.test.ts` reads every `*.css` in `web/src` (the
  guide's own copies in `web/src/guide/` are not the app's to change), so a new sheet is checked without being
  listed. Two drawn marks (the "!" of Guided's path and of the Your run ticket) write a size inside the `font`
  shorthand, 14 px or more, and the test names them.
- Nothing is under 14 px in the whole window: the page, the rail, the phone's top and bottom bars, a menu, a
  dialog, a toast, the Help panel, the search. The bottom bar's five names are the caption size on one line each
  (all five fit a 320 px phone; a name too long for its fifth would be cut with an ellipsis, never the bar). In the collapsed rail (700 to
  1,239 px) the ring is 56 px so its percent fits at that size.
- The small icon button (`.rz-iconbtn--sm`) is the small control height, 40 px (the large one on a phone's Train
  page, as before); its icon stays the small one. A sheet sizes it with a control token only (a test checks it). A
  setting's (i) (`.hp-info`) reaches 6 px over what is around it, so a label's line is as high as it was (not on a
  phone's Train page, where it is the large height and takes its own room).
- The picture viewer (`Viewer`) is a modal through `useModal`, like every dialog: the focus goes to Close, Tab stays
  inside it, what is behind it is inert, Escape closes it and the focus goes back to what opened it. The left and
  right keys still move through the set. A video's player (`video[controls]`) is a Tab stop of a modal.
- The search's typing box draws no ring of its own; while it holds the focus its bar shows a 2 px accent line
  along its lower edge. When a list could not be read, a search without results names the lists that are missing instead
  of "Nothing matches that."
- A menu (`PopMenu`) is placed in the window (`position: fixed`), on the side it asks for when it fits there, else on the
  side with more room; it scrolls when it is higher than that room and never passes the window's edge.
- A button that is busy uses `aria-disabled` and ignores presses, so it keeps the focus; `disabled` is for a reason the
  person can act on. A `Dialog` with several steps passes `step`, and the focus goes to its title when the step changes.
- The first-run guide's dialog is 600 px wide (less on a narrow window). Its step "Guided or All settings" shows
  Guided's three goal pictures (`GoalArt`: character, style, object), each with its name under it ("A character or
  person", "A style", "An object") and its own description for a screen reader; no other step has pictures. The step "The five places" says where they are: the left rail, along the bottom on
  a phone.

## Phase 3, release 2: Train with All settings

Release 2 of phase 3 makes the draft the whole Train form and adds the Train page's routes. Everything of phases 1 and
2 holds: GETs need no token, every other method needs `X-RulZ-Token`, the Host check applies, handlers that read files
are plain `def`, nothing under `rulztrainer/app/` imports `webui` (its functions come as `Hooks`).

**No route of this release is local-only** except the native file dialog (`POST /settings/pick-folder`, phase 2) and
saving or removing the Civitai token (`PUT` / `DELETE /train/civitai-token`: the classic page refuses both from a page
opened on another machine): the classic Start, Add to queue, Load and Save buttons work from a phone today, and the
set of local-only actions stays exactly the classic one.

This section replaces, where they differ, the "Release 2" text above: the draft answer is version 2, PATCH needs the
draft id, takes every control and skips hidden ones, and the "Still to come (phase 3)" list is closed except for what
"Release 3" below names.

### The draft, version 2

```json
{"version": 2, "id": "9f2c41d07ab35e61", "rev": 12,
 "values": {"...": "..."},
 "fields": {"lora_alpha": {"enabled": true, "visible": true, "yours": false, "follows": "lora_rank"},
            "lora_rank": {"enabled": true, "visible": true, "yours": true},
            "learning_rate": {"enabled": false, "visible": true, "yours": true, "note": "prodigyplus sets ..."}},
 "config": {"...": "..."},
 "issues": [],
 "base": {"source": "file", "name": "configs/elena_v3.yaml"},
 "undo": {"what": "Loaded configs/elena_v3.yaml", "rev": 9},
 "notices": [], "errors": []}
```

- **`id`**: 16 hex digits, made when a draft starts from nothing: no draft file, a file that could not be read (set
  aside as `.bad`), or a state that could not be put back.
  - It is kept in the draft file, so a restart keeps it; a version 1 file gets one on its first load and is written as
    version 2 at once, so the id holds.
  - Every changing draft route carries `{"id", "rev"}`; an id that is not the draft's is answered like a stale rev
    (409 `rev` with the draft). This closes "rev 0 after a `.bad` file".
- **`fields[key].visible`**: false while the classic page hides the control for the values the draft holds (the model
  family, another setting's value).
  - The Advanced switch is not part of it: the new UI's levels come from the settings list (`level`). The page never
    shows a control whose `visible` is false.
  - Source: the table `rules.VISIBLE`; a test on the real classic page fails when the page and the table disagree
    (below).
  - One family source, as on the classic page: every family test reads the form's effective family, a loaded model
    type in force and else the family of the model fields as they are now
    (`rules.visibility_family(values, effective)`, the one place the table and the page read it).
- **`fields["datasets"].shows`**: `{"edit": bool, "probe": bool}`: which of each row's own fields the classic picker
  shows (the control folder, for a model that trains edit pairs; the per-person probe prompts, with LoRA Isolation).
  The fields inside a composite value are not in the table, and a PATCH is not refused on them. The Merge LoRAs
  rows' expert choice comes with the row editors.
- **`fields[key].yours`**: whose value the control holds: true = the owner's, false = the app's ("Whose value" below).
- **`fields[key].follows`**: on a control that follows another while its value is the app's, the key it follows
  (`lora_alpha`: `lora_rank`). The page says "Follows rank" while `yours` is false and offers "Follow rank again"
  (a reset) while it is true.
- **`fields[key].note`** now also carries: the prodigyplus locks (`learning_rate`, `lora_ema`, `max_grad_norm`),
  `sweep_split` while `sweep_async` is off, and the Identity preset's status note (on `preset_toggle`).
- **The controls this machine fills** hold what a fresh classic page holds on this PC (`Hooks.gpus`, webui's
  `_gpus()`): `device` (the choices are the GPUs, or `cpu`; the value the first), `devices` (the first two GPUs, comma
  separated, when there are two or more; else the setting's default) and `text_encoder_device` (`auto`, the GPUs,
  `cpu`; the value `auto`).
  - A fresh draft and a fresh classic page on one PC therefore save the same file. The same-file tests run with one,
    two and no GPU faked on both sides (CI has none).
  - One function gives the three entries (`rules.device_entries`): the classic page, the headless form and the draft
    all read it. A PATCH takes the three keys; a choice this machine does not have is skipped.
- **`issues`**: as before (what `to_config` refuses, else the first refusal of `TrainConfig.validate()`), but worked
  out on a copy of the config **after the draft's lock is released**: a slow or missing drive slows the one request,
  not every request to the draft.
- **`base`**: where the draft's settings came from, or null for a draft built from the defaults: `source` is `file`
  (Load), `upload`, `run` (Run again, Continue) or `classic` (Bring from the classic page); `name` is the file's path
  as typed, the uploaded file's name, the run's name, or "". The settings without a control keep the loaded values
  (`Form.base_state`), as on the classic page since 4.74.1.
- **`undo`**: null, or what the last whole-draft replacement was and the rev before it. See "Undo".

### Whose value: the owner's or the app's

One record per control (`origins`), kept in the draft file and over a restart. It decides two things in this
release: whether Alpha follows Rank, and what the summary lists as "your changes" with a reset. Release 3 uses the
same record for a model switch.

1. A fresh draft: every value is the app's.
2. `PATCH set`: every key that is applied becomes the owner's, also when it is set to the value it already holds. A
   skipped key keeps what it was.
3. After a request has applied and settled, a key whose value a rule changed without being asked to becomes the app's:
   a key that was not in `set`, or a key of `set` that ended at another value than the one asked for.

   A `set` key whose control holds what was asked as the control keeps it (the `datasets` picker's own order and
   spelling of the same folders, which `overridden` lists) stays the owner's. Two exceptions, both "the value comes
   back, so whose it was comes back with it":
   - a key the engine holds the owner's value for (`prodigyplus_held`: `learning_rate`, `lora_ema`, `max_grad_norm`
     while prodigyplus is the optimizer) keeps what it was while the engine still holds it after the request, and
     when it ends at the value the engine held for it (the owner's value given back). A locked key another rule
     moved somewhere else (the Identity preset, fine-tune) is the app's;
   - a value a rule gives back on leaving a model (`model_source` after a Hugging Face only model, `turbo_mode` after
     a model whose turbo is off by default) is again whose it was before the rule took it: the owner's only when the
     value the rule took was the owner's own (not one another rule had moved first in the same change: a turbo file
     of another model set back to `auto`), and the app's after a `reset` of the key while the rule held it.
4. Load, upload, Run again and Continue: every key becomes the owner's, except `lora_alpha` when it equals
   `lora_rank` (the app's, so it goes on following). This is done by those routes, not by `Form.from_config`: the
   Identity preset also goes through `from_config` and follows rules 3 and 6.
4a. Bring from the classic page (`Draft.from_classic_checked`; the classic file keeps no record of whose each value
   is):
   - a classic state with a loaded config (`base` is an object) and no Identity preset snapshot
     (`preset_snapshot` empty): rule 4, as a Load of that file would give;
   - any other state: a key is the owner's only when its value differs from the app's value of that key on that model
     (compared in the served form, `rows_same`); `lora_alpha` is the owner's only while it differs from `lora_rank`.
     - Worked out in two stages, the driver keys first and then every key, each until a pass changes nothing (at most
       8 passes a stage; past that the draft is put back and the answer is 400 `classic`).
     - An untouched classic page comes over with no key the owner's; a page where the owner switched the model and set
       two values comes over with exactly those marked.
   - Known limits: the classic page never clears its preset snapshot (a Load leaves it, switching the preset off goes
     through `from_config`, which also sets `base`), so a page that used the Identity preset and then loaded a config
     goes through the value comparison, not rule 4.
     - Draft → classic → draft loses the owner's mark on every key whose value equals the app's. Values the classic
       Wizard set count as the owner's when they differ from the app's value, except (release 3a) the family values in
       the classic file's `wizard_model_auto` that still hold the value it applied: those are the app's, and the
       Guide's record takes them over (`wizard_set_up`, `wizard_goal`, `wizard_kinds` too; no `wizard_goal` reads as
       character, a goal text the Guide does not know brings the draft over not set up).
5. `PATCH reset`, Reset of the whole draft: the app's. A `reset` of a key that is greyed out or hidden is put aside
   and tried once more after the other resets; still so, it is skipped like a `set` of it (`greyed out`, `hidden`).
   - The value a reset would put back is checked like a `set` value: one the control cannot take now is skipped with
     the same reason, and the key keeps its value and whose it was. A `reset` of a key with `follows` takes the
     followed key's value in the draft.
6. The record travels with every whole copy of the values: the draft file, Undo, and the snapshot the Identity
   preset keeps (switching the preset off gives back the values and whose they were). In a PATCH that sets other
   keys and switches the preset on, the record the preset keeps is the record as rule 3 leaves it for what was
   applied before the switch.
7. After a restart the record is read before the form is restored (the Alpha rule reads it while Rank is restored).
8. A version 1 draft file (4.74.0 to 4.75.x, which no page could edit) loads with: the owner's = every key whose
   value differs from a fresh form's and that holds its saved value after the load (a choice this version no longer
   has is not put back, so it is the app's).

**Alpha follows Rank** (the owner's answer 3): a Rank change sets Alpha to the same value while Alpha is the app's,
for every adapter type; it leaves Alpha alone while Alpha is the owner's. In the engine `follow_rank` asks a predicate
instead of reading the Advanced state: the classic page's predicate is "Advanced is off" (unchanged), the draft's is
"`lora_alpha` is not the owner's". The draft's Advanced state no longer reaches any rule.

**The app's value of a key** (what `reset` puts back and what the summary shows as "the app would use"): the value the
key holds on a second form that never reaches the draft: a fresh form with this machine's devices and the draft's
loaded model type (in force there when the replayed model fields are the loaded ones), onto which the owner's values
are replayed in three groups:

1. the rules' **inputs**, in the page's order: keys no rule is wired to whose value changes what a driver's change
   does to another key. They are `trigger_word` (the Identity preset's probe prompts), `job_name` (the wizard's
   config path), `sample_steps` and `sample_cfg` (each other's model defaults) and `train_frames` (the video
   training-data menu);
2. the Identity preset (its recipe would replace what the owner set after it);
3. the other **driver keys**, in the PATCH order: the keys the engine has a rule wired to (the model, the source,
   turbo, the optimizer, fine-tune, Rank ...). The set is read from the engine's wiring, and a test fails when a
   wired key is missing from it.

`datasets` is a driver that is also an input: a dataset's own trigger word is the run's while `trigger_word` is empty. It
is replayed before the Identity preset, or before the set-up on a set-up draft (`draft.GUIDE_INPUTS`).

The inputs are found by `tests/golden/sweep_keys.py --inputs` (about 5,000 headless forms, 77 s, not in CI); the
list is pinned in `draft.INPUT_KEYS` with one sequence test per key. That sweep also finds `noise_run` and `soup_run`:
the Identity preset reads the whole form and loads it back with its recipe, which switches both off, so an owner's
value of them never reaches the preset afterwards; they are left out on purpose (`INPUTS_LEFT_OUT` in the sweep).

One such form gives the app's value of every key that is neither a driver nor an input; for a driver or an input the
form is built once more without that key. It uses the same engine, so there is no second copy of any rule.

Measured 2026-12-08: a fresh form is 5 ms, a fresh form with 14 changes 15 ms; the app's value of every key after a
Load (every key the owner's) is 44 forms in about 0.5 s. The answers are cached by what is replayed and the loaded
model type (not by rev), so a change of any other key reuses them. Notices and handler errors of these forms never
reach a request.

### `PATCH /api/v1/draft`

Body `{"id", "rev", "set"?: {key: value}, "reset"?: [key]}`. A key in both is 400.

- `set` first, in the order release 2 of phase 1 fixed; then `reset`, each key taking the app's value (its own rules
  run). A reset value is set as the program sets one: a `reset` of `datasets` is never a person's tick, so it starts
  no new training.
- `{"id", "rev"}` alone is a valid body: nothing changes and the rev stays. A `set` of a key to the value it already
  holds makes the key the owner's (rule 2), which is a change of the draft, so the rev moves. For that one case this
  replaces "a PATCH that changes nothing keeps the rev".
- **Every control is taken**, also `device`, `text_encoder_device`, `race_configs` and `merge_loras`.
  - The two row editors are served and taken as parsed rows (`race_configs: [{"name", "<setting>": value}]`,
    `merge_loras: [{"path", "strength", "expert"}]`), the shape `values` already had.
  - A `set` puts them through the editor's own setter, as a Load does, and compares in served form what the editor
    gives back: a difference is `overridden`.
  - A value sent equal to the one served is not put through the editor again (some race texts, such as a value of four
    apostrophes, do not survive the editor's round trip); whose it is and the rev follow rule 2.
  - Skipped only: a value that is not a list of row objects; a text the page's text box could not hold (the
    `typed_text` rule: on a race row every text, keys included; on a Merge LoRAs row the path, the only text its
    editor keeps); a row the editor cannot read (`reason`: the editor's text, "Cannot read this: ...").
  - Everything else a loaded file could hold is taken: a strength out of -10..10, `inf` / `nan`, an expert that is not
    a choice (put to "both"), a race row that changes a shared setting.
  - A race row's check ("A race shares these, so a configuration cannot change them: ...") is not a refusal: it is
    served per row in `fields.race_configs.checks`, from the same function the classic editor calls
    (`race.row_check`); the run-start checks refuse such rows at Start.
  - After a `set` of a row key the family support runs as at a Load: on Wan 2.2 A14B race rows are `[]` (the
    capability's only value, `overridden`), also rows that cannot be read (up to this release the classic page raised
    an error there and kept the row), and an expert other than "both" off Wan 2.2 A14B is put to "both"
    (`overridden`); a family change that only puts experts to "both" does not change whose rows they are.
  - A `set` of `[]` there makes the key the owner's and moves the rev, as for any key (rule 2).
  - Known limits: a float in a race row keeps 6 significant digits (`race.format_overrides`, as on the classic page at
    a Load or reload); a race row holding a setting name with a comma cannot be read after a Load (the issue "A
    setting is invalid"; a `set` of other rows repairs it).
- **A hidden control is skipped** (`reason`: `hidden`). This closes "a control the page hides is still taken". For
  a `set` the value's own checks come first (single files on a model that reads Hugging Face only keep their own
  reason; a value the control cannot hold keeps its own), then `hidden`.
- **One second try.** A `set` or `reset` key that is greyed out or hidden when its turn comes is put aside.
  - After every other key of its list has been applied and the rules have settled, each key put aside is tried once
    more, in the same order; refused again, it is skipped with the reason it has then, and such keys come last in
    `skipped`.
  - So a key the order applies before the one that shows or enables it (`automagic_lr_reset_to` before
    `automagic_lr_reset`) is taken, as a person could have set the two one after the other, and every key taken at its
    turn applies in exactly the order above.
  - A whole replacement (Load, Run again, Bring from the classic page) skips nothing: a loaded file may hold a value
    for a setting its other values hide.
- A person's tick of a dataset that was not ticked before clears the last run's subject settings, as on the classic
  page (`new_training`, now an engine rule).
  - A `set` of `datasets` is applied as a whole list and decided once, on the final list: it is a new training when
    the list is not empty and holds none of the folders picked last (every folder picked since the list was last
    empty; when it is empty now, those picked before it was emptied).
  - The rule runs once, with the final list. For a change of one row this is exactly what a tick on the classic page
    gives; a list changed in several rows no longer depends on the rows' order.
- The answer is the draft, with `skipped` and `overridden` as before.

### `GET /api/v1/schema`: every control described

- New member `controls`: `{form key: {"kind", "label", "min"?, "max"?, "step"?, "placeholder"?, "multiple"?,
  "rows_of"?}}` for every control of the form, read from the real classic page into `form_controls.json` by the spec
  recorder and checked live like the rest of the spec (only what never changes with the form's state: the choices and
  a label that changes are the draft's, `fields[key].options` and `fields[key].label`).
  - `kind` is `number`, `text`, `textarea`, `select`, `radio`, `switch`, `checkbox`, `datasets`, `race_rows`,
    `merge_rows`, `file` or `folder` (a text box with a file or folder button on the page).
  - `rows_of` describes a row editor's members, read off the page's own row: for `merge_rows` the path (`file`), the
    strength (number, -10 to 10, step 0.05) and the expert (its choices); for `race_rows` the name and `settings`,
    every setting a race configuration may change (`race.ALLOWED`), each either `{"control": true}` (drawn by that
    setting's own entry in `controls`) or a `type` the page draws plainly (`number`, `switch`, `text`, `names` with
    `choices`, `numbers`) with its label.
- The draft's `fields` add, per state: `label` only where it differs from `controls` (today the single-file box on
  Wan 2.2 A14B), `shows.expert` for `merge_loras`, `checks` for `race_configs`. The live visibility test compares
  every choice control's options and every label with the real page in each state it walks.
- Every setting has a `label` and a one-line `hint` (the 28 settings without a label get one; a test fails on an
  empty label or hint).

### What this machine offers

- `GET /api/v1/train/options`: `{"gpus": [{"id": "cuda:0", "label": "cuda:0", "name": null, "vram_gb": null}],
  "configs": ["configs/elena.yaml"], "megapixels": [0.25, ...], "dataset_kinds": ["auto", "person", "thing", "style"],
  "race": {"groups": [{"name", "keys": [setting]}]}, "merge_experts": [{"value", "label"}]}`.
  - `gpus`: the choices the Train tab's Training GPU picker offers (torch's `cuda:N`, or `cpu`); the picker shows the
    id itself, so `label` is the id and no name or memory is matched to it (`name` and `vram_gb` stay null in this
    release).
  - `configs`: the `.yaml` / `.yml` files under `configs/`, relative, forward slashes. `race.groups`: what a race
    configuration may change (`race.RACE_KEYS`).
- `GET /api/v1/train/datasets`: `{"datasets": [{"path", "name", "images", "captioned", "mark", "check": {"warnings",
  "stale"} | null}]}`: the list the classic picker shows (`known_datasets` with the draft's own rows as `extra`), the
  counts (`dataset_counts`), the Hugging Face mark, and the saved dataset check.
  - The first call can take a moment (it counts files); answers are cached by every file's size and change time under
    each folder (one walk, folder links not followed, `.rulz_cache` included), so an image or caption added in a
    subfolder or edited in place is seen.
  - A draft row's control folder (`control_dir`) is left out of that row's counts and of `stale`, as the classic
    picker does.
- `POST /api/v1/train/datasets` `{"path"}` (exactly that key): add a folder that already holds a dataset to the list
  (the classic "add a folder" buttons' work once a folder is picked, `register_dataset`); its refusals are 400
  `dataset` with the classic text ("Not a folder: ..." also for a path no folder can have). Answer `{"added",
  "datasets"}`. No `id` / `rev`: it changes the list, not the draft. Creating, uploading and editing datasets is
  phase 5.

### Config files

Every body carries `{"id", "rev"}`; a wrong one is 409 `rev`. A file the route must read is read before the id/rev
check, so a stale request whose file is missing or cannot be read gets that file's error (404 or 400) instead of 409
`rev`; nothing changes either way.

| Route | Does |
| --- | --- |
| `POST /api/v1/draft/load` `{"path"}` or `{"name", "text"}` (not both) | Load a config file of this machine, or an uploaded YAML text (at most 2,000,000 bytes UTF-8, else 413 `too_large`; a leading BOM is dropped; `name` at most 255 characters, else 400; the JSON body may be up to 5 MB). The classic Load: `TrainConfig.load_report` / `parse_report`, `Form.from_config`. A local `.yaml` / `.yml` file that lacks newer options gets them appended after the draft took it, as the classic does; any other name, `configs/example.yaml` and an upload are never appended (their missing options are listed in `defaults`; the owner's rule of 2026-12-09, the classic page alike). 400 `config` "Could not load config: ..." (an upload: "Could not load <name>: ...") changes nothing; a path no file can have is 400 `config` too. Answer: `{"draft", "loaded": {"message", "appended": [keys], "defaults": [keys], "ignored": [keys], "note"}}`: `message` is the classic sentence; `note` is "The newer options added to the file stay in it." when lines were appended (an Undo of the load leaves them), else "". A choice in the file that the page does not list (for example `optimizer: prodigy`) is put back to the page's own value, and each one is named once in the answer's `draft.notices` as a warning: "<Setting>: <value> is not one this version has; set to <default>." A text that differs from a listed option only in case is that option, and nothing is said. The GPU choices (`device`, `text_encoder_device`) and the download formats (`model_file_quant`, `text_encoder_file_quant`) are not changed. |
| `POST /api/v1/draft/save` `{"path", "replace"?: false}` | Save `to_config()` as YAML (`path` "" = `configs/<job>.yaml`). Checked in this order, as the classic Save: 400 `invalid` ("A setting is invalid: ..."); 400 `example` "configs/example.yaml ships with RulZ AI Trainer; save under another name."; 400 `extension` "Save a config as a .yaml or .yml file." for any other name (the owner's rule of 2026-12-09; the classic Train tab and Wizard refuse it with the same text); **409 `exists`** `{"message": "Replace <path>?", "detail", "path"}` when the file exists and `replace` is not true (the page asks every time, with the classic text); 400 `save` when the write fails or the path is one no file can have (a NUL in it). Answer `{"saved": true, "path", "message": "Saved <path>"}`. The draft does not change. |
| `GET /api/v1/draft/config.yaml` | The same YAML as an attachment named as the classic Download names it (`filename*=utf-8''...` when the name is not ASCII); 409 `invalid` when the form cannot be read. |
| `POST /api/v1/draft/reset` | Every setting back to its default, the loaded config forgotten, every value the app's (one Undo). Answer `{"draft", "message": "Settings reset to their defaults"}`. The page asks first: "Reset every setting to its default? Config files you saved are not touched." |
| `POST /api/v1/draft/undo` | Puts back the draft as it was before the last whole-draft replacement (Load, upload, Run again, Continue, Reset, Bring from the classic page): values, whose they were, the loaded config. One step; kept in memory until the next replacement, an Undo or a server restart. Answer `{"draft"}`. 409 `state` "There is nothing to undo." when there is nothing to undo, and 409 `state` when the draft from before cannot be put back. The page offers Undo for 30 s after the replacement and in the config menu while `undo` is not null, and asks first when the rev moved on since. |
| `POST /api/v1/draft/from-classic` | Bring the classic page's settings (`.webui_form.json`: its values, its loaded config, the engine's saved state) into the draft; whose each value is: rule 4a under "Whose value". Answer `{"draft"}` (one Undo). 404 `classic` "The classic page has no saved settings yet: open it once." when that file does not exist; 400 `classic` when it cannot be read or put in (the draft as it was). |
| `POST /api/v1/draft/to-classic` | Write the draft as the classic page's saved state. A draft that is not set up keeps that file's `wizard_set_up` and `wizard_goal` (no such file yet: the wizard not set up, no goal) and writes no `wizard_model_auto`: the values are the draft's, so the classic page's Wizard notes the family and applies nothing when it loads them. A draft set up (release 3a) writes `wizard_set_up`, `wizard_goal`, `wizard_kinds` and a `wizard_model_auto` holding only the family values that are still the app's. Answer `{"message": "The classic page now holds these settings. Reload it if it is open."}`. 409 `save` when the file could not be written (it is written whole through a temp file of its own, so the classic page and this route never tear it). An open classic page that is changed afterwards writes its own state over it. |

### The summary: `GET /api/v1/draft/summary`

What the right-hand panel shows, worked out on a copy of the config outside the draft's lock. The page asks for it
after each draft change (300 ms after the last one) and when something of the `current` topic that can change what
blocks has changed: the run's id, whether a run is going, the queue's entries (not on every step of a run).

```json
{"id", "rev",
 "rows": [{"label": "Job", "text": "elena_v4"}, {"label": "Dataset", "text": "nvrss_elena: 62 images, 62 captioned"}],
 "notes": {"steps": "About 96 epochs: ...", "race": "", "noise": ""},
 "issues": [{"level": "error", "message": "Dataset folder not found: D:/x", "blocks": ["start"]}],
 "changes": [{"key": "lora_rank", "label": "Rank", "value": 64, "app": 32}],
 "start": {"can": false, "why": "Dataset folder not found: D:/x"},
 "queue": {"can": true, "why": ""},
 "later": "Some checks run when you press Start: whether a run started elsewhere is still going."}
```

- `rows`: the classic wizard's review rows, from its own text builders (`datasets_line`, `model_review_text`,
  `extra_review_rows`, `likeness_review_text`, `race_review_line`).
- `notes.steps`: the classic epochs readout (`steps_readout`); `notes.race`: the race summary line; `notes.noise`:
  always "" in release 2 (the noise check's line comes with phase 4).
- `later`: what only the click checks, as one sentence: "Some checks run when you press Start: whether a run started
  elsewhere is still going." With a model link, ", and the linked model's download." is added. The summary never
  reattaches a job, uses the network or checks a link (`check_link_config`).
- The VRAM fit line and the time and disk estimates come with release 3 (the classic "Fits your GPU" badge judges
  the model alone, not this config's quantization and block swap; the memory plan that does is part of the
  recommendations).
- **One function decides what blocks** (`blocking(config) -> {"start": [text], "queue": [text], "warnings":
  [text]}`), and the summary, `POST /draft/start` and `POST /draft/queue` all call it, so the page can never start
  what the summary forbids:
  - both: `to_config` refusing the form, `validated_config` (a race's checks), and `runplan.first_checks` on a copy:
    the trainer's own first checks in its order (edit-run settings, expert-pair settings, `TrainConfig.validate()`,
    then the settings that fail only after the start (`latechecks`)), the same function `trainer._run` calls, so the
    page refuses what the trainer would stop on, with its words (a page never waits for the model layouts some of
    `latechecks` builds: `first_checks(wait=False)` leaves out what is not built yet);
  - Start only: classic Start's own checks at that moment (a job or LoRA test already running, Hugging Face
    downloads, the Merge LoRAs files, the dataset, regularisation, model and Turbo LoRA files, another model's
    sampling files, the job name);
  - Add to queue only: `queue_run`'s own checks (the training state paths, Hugging Face downloads, the Merge LoRAs
    files, a job name that is running, queued or taken: since 4.140.0 only for a run that carries an earlier run
    on from that run's own state, every other run is numbered) and the model link's own rules (`link_problem`, "Not
    queued: ..."). It does not check that the files exist now, and a running job does not stop it.
  - A model link on an automatic model type: the type is known only once the file is downloaded, so a refusal of
    `first_checks` blocks nothing when some family that takes single files would pass. It is a warning instead, in
    `warnings`: "<refusal>. The settings are checked again when the linked file is downloaded." The link's own rules
    and the classic checks still block.
- `issues`, sorted error, warning, info: what blocks, then `blocking`'s warnings, then what `review_issues` and
  `start_warnings` say (one text is listed once, with the level of the first of these that names it). `blocks` lists what the issue stops (`start`, `queue`), `[]` for none. An error of the review that
  blocks nothing is still shown as an error: the classic Train tab starts such a run, so this page does too.
- **How the page words an issue (since 4.145.0, `web/src/blockers.ts`).** The server's texts are not changed.
  - The page keeps a table of the ones it knows (`RULES`): a pattern, where the fix is (a part of the run, a setting's
    key, or another page), and for three of them the page's own line (`say`): no dataset picked ("No dataset picked
    yet. Add or tick one under Dataset."), a run going on this PC (one ending while Add to queue is on, another while
    it is off), no reference pictures.
  - `shownIssues(issues, queue.can)` folds the issues of one rule with a line into one row at the first's place, with
    the gravest level and the union of `blocks`; the texts as they came are kept (`said`) and drawn folded under "What
    the check said".
  - `start.why` and `queue.why` go through the same table (`shownWhy`), so the foot, the phone's bar and the Add to
    queue tooltip say the same line. An issue no rule matches is printed as it came, with no link.
  - The link (`fixLink`): "Go to <part>" for a part or a setting, or the other page's name.
  - In Guided a part with a card goes to the card; a setting the card does not draw opens All settings at the setting
    for this visit (`performJump(..., {keepView: true})`: the remembered view is not written).
  - On a phone the sheet closes before the page moves. `blockers.test.tsx` reads `webui.py` and
    `rulztrainer/config.py` and fails when a piece of text a rule matches is gone from them.
- **As drawn on Train since 4.145.0.** A toast never covers the ticket: on a wide page the toasts sit left of the
  ticket's column (Guided is centred on a window wider than its 1480 px page, and the rule counts that margin in), on
  a phone above the summary bar, and at the top while the sheet is open (`guided.css`, by `body:has(...)`).
  - The estimates' basis is folded under "How this is worked out". A row of "Your changes" for the datasets reads the
    folder's name (or "N folders"), `changeText`.
  - A setting is named by the setting whose key is its first control when there is one beside it in the same group
    (the picker reads "Datasets"); a setting with several controls of which one shows, and that one not its own, takes
    that control's label (and for `model_preset` its own hint). The fix link and the folded words are 44 px to press
    on a phone.
- `changes`: the owner's keys whose value differs from the app's value, in the settings list's order, without keys
  that are hidden or greyed out now. The page shows four and "and N more", each with a reset (`PATCH reset`).
- `start.can` / `queue.can`: false while something blocks; `why` is the first text.
- **Cost.** The parts that read the disk are cached: the dataset scan, captions and the saved dataset check by the
  dataset folders' change times (and the change times of what is inside them, so an added picture counts); the Merge
  LoRAs and model file checks by those files' sizes and change times; the job and queue state is read on every
  request.
  - A check that fails to run is an error issue, never a pass. The click's own check (the two routes) is the one that
    counts; the summary can be up to one request behind.

### Settings that do not go together: `GET /api/v1/train/conflicts?id=&rev=`

Which switches and choices of the draft cannot be picked now, and because of which other setting, so the page can grey
them out with a reason until the person changes the other setting back.

Worked out from the trainer's own checks (`runplan.first_checks`: the run-setting checks, then `cfg.validate()`), not
from a list: each switch that is off is turned on, and each other choice of a select or radio is picked, on a scratch
form made from a copy of the draft (the draft, its file, its rev, its undo and its notices are not touched), and the
checks' refusal is read.

The route is its own, not part of the summary: it costs about 0.7 to 2 s on a warm process (more with `lora_blocks`
set; the summary's own budget is far less, and its exact key set is pinned by a test), so the page asks for it after
the summary, once per rev, and keeps the answer until the rev moves.

```
{"id", "rev",
 "conflicts":        {"<key>": {"kind", "by", "by_label", "text", "why"}},      // a switch that is off: it cannot be turned on
 "option_conflicts": {"<key>": [{"value", "kind", "by", "by_label", "text", "why"}]},   // choices of a select or radio that cannot be picked
 "pending": true}                                                                       // only when true: see below
```

- `kind` is `"not_with"` (the setting `by` is on or holds a value, and putting it back, off or at its default, takes
  the refusal away) or `"needs"` (the switch `by` is off and turning it on takes the refusal away).
  - `by` is a form key, `by_label` its label on the page, `text` the sentence to show ("Not with Fused LoRA. Turn that
    off first.", "Not with Optimizer prodigyplus. Pick another optimizer first.", "Needs Region-weighted loss. Turn
    that on first."), `why` the check's own message.
- Only a single cause is named: one other setting whose change makes the refusal go away (first those the message names, then others that are not at their default). Nothing is blocked when no one setting does it, when what would have to change is not shown, enabled and itself free to change, or when the cause is itself blocked (two that wait for each other are both left open).
- Never blocked: what is on or chosen now, a pick that only fails because a path, a text or a table is empty (a race
  with no rows, self-training with no references), a pick the form's own rules make work (prodigyplus on a default
  draft: the form sets what it needs), and a control the page already greys out (`sweep_split` without `sweep_async`).
  - Number and text boxes and multi-selects are not asked ("0 = off" numbers are left out on purpose).
  - A model link with the model type on auto, whose family is only guessed, is not blocked by a refusal that some
    family passes (the carve-out of the Start check).
- The dataset check is left out of the tries (a draft with no dataset yet would hide every later check); a refusal of the draft's own is taken away for the tries (up to three settings given back on the scratch form) so it does not hide them either.
- The server still accepts any value in `PATCH /api/v1/draft`, and the summary's issues still stop Start; this answer only shapes the page.
- `409 {"error": "rev", "draft"}` when `id` or `rev` is not the draft's (also when the draft moves on while the answer is worked out), `400` for a missing or malformed `id` or `rev`. The answer is kept per `(id, rev)` outside the draft's lock. Whatever goes wrong inside leaves that item open: the answer never fails. The search stops after about 8 s and returns what it has found.
- **`pending`** (the key is there only when it is `true`). The trainer's own checks need a model layout (built on the
  meta device in the background: 0.02 to 1.3 s, SDXL's first about 50 s, and the first ask in a fresh process loads
  torch, about 4 s) for some settings (`lora_blocks`, `lora_targets`, the shape-bound network types, attention
  localisation); this route waits for a build at most 0.3 s (a layout of a model that is already in the process takes
  a few milliseconds; the summary and the page's other checks never wait), so a rule whose build is not ready after
  that is skipped, and what the checks refuse can change once it is.
  - An answer worked out while any rule was skipped that way is not settled: it is given **empty** (`conflicts` and
    `option_conflicts` both `{}`: nothing is blocked, so no block is shown whose cause could be a skipped rule) with
    `"pending": true`, and the server does not keep it (the next ask for the same rev works it out again, and the work
    stops at the first skipped rule, so a pending answer is cheap).
  - An answer without the key is final for that rev.
  - The same empty answer with `pending` is also given when the draft moved on while it was worked out and a request
    for the newer rev is waiting (the page gets the 409 for the old one first when it moved before the answer was
    sent; a client that sees `pending` for a rev that is not the draft's any more drops it).
- **What the page does with `pending`**: it keeps showing the last settled answer (or none), asks the same `id` and `rev` again after about 0.5 s (then 1 s, 2 s, 4 s, at most every 5 s, and stops after about 2 minutes; the first ask in a fresh process loads torch, and SDXL's first build can take a minute) and uses the first answer without `pending`. A new rev starts the asking over. It never greys anything out from an answer with `pending`.

### Start and Add to queue

| Route | Does |
| --- | --- |
| `POST /api/v1/draft/start` `{"id", "rev"}` | Reads the config in the same draft lock that checks `id` and `rev` (409 `rev` when the draft moved on), checks with the summary's `blocking` function, then the classic Start's starting part (the same code the classic button runs, under the one start lock, which makes its own checks once more as it starts). Answer `{"started": true, "run": "<run id>", "message": "Started job ...", "notices": [...]}`; the page opens the run page. Refused: 409 `refused` with "Not started: <text>" (the classic's own text for its checks); 400 `invalid` "A setting is invalid: ..." when the form cannot be read. A file that could not be written is a 409 `refused` too, never a 500. Emptied number boxes are named in `notices` as `{"level": "warning", "message": "Empty boxes use their defaults: ..."}`, as the classic warns. Two Starts at once: one starts, the other is refused with the classic text. |
| `POST /api/v1/draft/queue` `{"id", "rev"}` | The same check for queueing, then the classic Add to queue (its name check and the add under one lock, after the start lock): `{"queued": true, "entry": "queue:<id>", "message", "notices"}`, or 409 `refused` "Not queued: <text>". Once the entry is in the queue the answer is `queued` even when something after the add fails. A name already waiting in the queue does not stop a later Start (the classic Start does not refuse it either). |

Warnings never ask a second time: they are in the summary beside the button all the time (the classic "Before you
start" dialog showed them only on the click).

### The model link and the Civitai token

The classic Train page (since 4.79.0) takes the diffusion model as a link (`transformer_link`: Civitai or Hugging
Face) instead of a file, with a Check button and a Civitai token box. The new UI gets the same, from the same
functions (`webui.check_link_config`, `webui.link_clash_message`, `webui.save_civitai_token_action`,
`webui.clear_civitai_token_action`, `modellink.civitai_token_status`).

| Route | Does |
| --- | --- |
| `POST /api/v1/draft/check-link` `{"id", "rev"}` | Checks the draft's `transformer_link` over the network (the classic Check; plain `def`, never on the event loop, never inside the draft's lock; each network call has a 30 s limit per connection and read, with at most 4 calls for a Hugging Face link and 3 for a Civitai one, and no overall deadline; at most one check at a time, a second gets 409 `busy` "A link check is already running.", and the flag is released however the check ends). The config is read with `id` and `rev` in one draft-lock hold (409 `rev`; 400 `invalid` "A setting is invalid: ..." when the form cannot be read). No link: 400 `bad_request` "There is no link to check."; that is also the answer while the model source is not "files", since the config then holds no link, whatever the box says. Answer `{"ok", "text", "link", "applied", "draft"}`: `text` is the classic sentence (what the link names, or why it cannot be used); on success `link` is the pinned link (a Civitai link to its version, a Hugging Face link to its commit). When the pinned link differs from the checked one (the link as the draft's box holds it, without spaces at the ends; a pin equal to it writes nothing and `applied` is false) and, after the check, the draft has the same `id` and its `transformer_link` still holds the link that was checked (other settings may have changed meanwhile), the pinned link is written into the draft at its current rev as an ordinary change (rev + 1, like a PATCH: no Undo of its own) and `applied` is true; when the draft was replaced meanwhile (any whole-draft replacement: Load, upload, Reset, Undo, Run again or Continue, Bring from the classic page, or the roll-back of a failed change, even when the same link is in the box) or its link changed meanwhile, nothing is written and `applied` is false (`applied` is true only when the draft serves the pinned link afterwards) (the classic page drops the answer when the box changed), and the page shows `text` only. `draft` is the draft after the call (as GET answers it). A refusal is `ok: false` with its text and a 200, not an error: the check ran. |
| `GET /api/v1/train/civitai-token` | `{"set": bool, "from": "env" \| "saved" \| null, "line", "local": bool}`: whether a token is there and where it comes from (the environment's `CIVITAI_TOKEN` or the file saved on this PC); never the value. `line` is the classic status line ("Civitai token: saved on this PC", "Civitai token: from CIVITAI_TOKEN", "Civitai token: not set"). `local` says whether this browser may change it. |
| `PUT /api/v1/train/civitai-token` `{"token"}` | Local only (a proxied request gets 403 `local_only` before its body is read). Saves the token on this PC (the classic save). Answer `{"message": "Civitai token saved on this PC.", "set", "from", "line"}`; 400 `civitai_token` with the classic text for one that does not look like a key (not `token`: that code is the page's own session token, 401); 400 `bad_request` for a body that is not `{"token": text}` (its text names neither the keys nor the values sent); 409 `save` "The token could not be saved on this PC." for a save that failed in any way. |
| `DELETE /api/v1/train/civitai-token` | Local only. Forgets the saved token (the environment's is not touched): `{"message", "set", "from", "line"}` with the classic "Saved Civitai token removed." or "No saved Civitai token to remove."; 409 `save` "The saved Civitai token could not be removed." when the file could not be deleted. After a save or removal that worked, a status that cannot be read back answers 200 with the message, `set` and `from` null and `line` "". |

- **The token's value never leaves the request that saves it**: it is in no answer, no error text, no log line, no
  draft, config, schema or summary, and a request body that holds it is never echoed (a 400 names the field, not
  its value). A malformed body is answered without its content.
- The either-or rule (a link and a file both set) is the draft's `fields.transformer_link.note` whenever both are set
  (also while the link box is hidden),
  with `webui.link_clash_message`'s words, added by the draft layer (not the shared engine, so the classic page and
  the recorded model rules do not change); `blocking` already refuses Start and Add to queue for it
  (`link_problem`).
- The token routes join the local-only set (the classic page saves nothing from a page opened on another machine:
  `CIVITAI_REMOTE_PAGE_NOTE`). `check-link` is not local-only: it changes only the draft, as a PATCH does.
- The page shows the link box with its Check button where the schema puts `transformer_link`, the check's `text`
  under it (red when `ok` is false), and the token box beside it: a password box that is cleared when sent (whatever
  the answer), Save and Remove, the status line (the answer's `line`), and, when `local` is false, the box and its buttons
  disabled with the classic note ("This page runs on another machine: a token saved here would sit on that
  machine's disk, so saving is off. Save it on the Trainer page of your own PC.", `webui.CIVITAI_REMOTE_PAGE_NOTE`).

### From an old run

- `GET /api/v1/runs/{id}` and each `Row` add `"actions": {"again": bool, "continue": bool, "queue_again": bool}`
  (not part of a run's `summary`). What each kind offers:

  | Kind | `again` | `continue` | `queue_again` |
  | --- | --- | --- | --- |
  | `history:`, and `local:` with a record | the record has settings (its full settings, the job folder's `config.yaml` while the folder holds the run, or the recorded subset) | a vast.ai run whose downloaded training state is complete, not on an instance; any other run whose job folder holds a complete saved training state (below; on an instance too) | all its settings are recorded |
  | `fleet:` | false | the downloaded training state is complete, not on an instance | false |
  | `local:` without a record, `queue:` | false | false | false |

  The list sees a state folder that gains or loses a file at its next refresh (30 s at most in any case). The classic
  Continue buttons keep their own rule (the folder exists) and refuse an incomplete state on the click.

  A run trained on this PC is offered Continue when all of these hold: its record has all its settings (its full
  settings or the job folder's `config.yaml`), its output folder is not a network path (nothing on disk is looked at
  for one), its job folder is the recorded output folder plus job name, it is not a fine-tune or a race (they keep no
  training states), no run of that name is running or waiting in the queue, and the job folder holds a complete state:
  a `state_<step>` folder with `train_state.pt` (written last), `lora.safetensors` and, for a PSOFT, DeLoRA or HRA
  run, `adapter_native.safetensors`.

  The highest-step complete folder counts; a newer incomplete one is passed over. The list keeps the answer for 5 s,
  then looks only at the job folder's and the newest state folder's change times, and reads the folders again when
  either moved, the record was written again, or after 30 s.
- `POST /api/v1/runs/{id}/to-draft` `{"id", "rev", "mode": "again" | "continue"}`: replaces the draft (Undo keeps the
  one before; its base is `{"source": "run", "name": <the run's name>}`) and answers
  `{"draft": ..., "message", "warnings": [{"level": "warning", "message"}]}`; the page opens Train.
  - Errors: 404 `run` (no such run), 400 `bad_request` (another mode), 409 `rev`, 409 `state` (nothing to take: "This
    run has no settings on record.", "This run has no training state downloaded here.", or the classic "The downloaded
    training state is gone or incomplete: ..."), 409 `refused` (the classic refusals, such as a network path an
    instance run's settings name), 400 `config` "Could not open the settings: ..." when the draft cannot take them
    (the draft as it was).
  - `again` (Run again; the classic Open in Train): the run's recorded settings under a free job name. `message` is
    the classic "Opened <run> in the Train tab as '<job>'."; `warnings` are the classic notes (settings the run did
    not record, settings this version no longer has, cleared network paths of an instance run).
  - `continue`: the downloaded training state of a vast.ai run (the classic Continue on this PC): the same settings
    with `resume_state` set to the newest downloaded state and the job name kept. Continue on an instance is phase 6.
  - `continue` of a run trained on this PC (an instance's own run, on that instance; the classic page has no button for
    it, only the Train tab's resume box): the run's recorded settings with `resume_state` the highest-step complete
    state folder of its job folder, `job_name` and `output_dir` kept (Start takes the name: it carries its own run on),
    one Undo, and the draft's Run as back at One run. It does not start training. `message`: "Filled the Train tab with
    <job>, carrying on from its saved training state at step <N>. Training has not started."; `warnings`: where it
    carries on and what is replaced (the final LoRA, and the checkpoints and states of the steps it reaches again; the
    earlier logs are kept as segment files), "The run already reached its <N> steps: raise Steps on Train to train
    further." when the state's step is at or past `steps`, and the settings this version no longer has.

    409 `state`: no settings on record, no complete state ("The saved training state is gone or incomplete in
    <folder>"), a run that is running or waiting; 409 `refused`: a network output folder, a folder that is not the
    recorded output folder and job name, a fine-tune or a race.
- `POST /api/v1/runs/queue-again` `{"ids": [...], "seeds": "1-4", "experiment": ""}`: the classic Queue again for this
  PC's queue: per run its recorded settings, one queue entry per seed (`<job>_s<seed>`; no seeds = the same seed and
  name), tagged with the experiment name; each add goes through the classic Add to queue (two requests at once for one
  name: one entry, one refusal).
  - Answer `{"queued": n, "refused": [{"id", "message"}], "message"}`: `message` is the classic notice; an id that
    names no run is refused as "<id>: No such run.", a run without settings as "<id>: This run has no settings on
    record." (both listed first), the classic refusals as "<run> (<job>): ...".
  - One run sent twice is queued once. 400 `bad_request` only for the body, an empty list ("Tick the runs to queue
    again.") or a Seeds text the classic refuses (its words); any other failure is a server error, since runs may
    already have been queued. The Fleet queue is phase 6.

All three use the classic tab's logic moved into module-level functions that the classic buttons call too.

### Persistence, version 2

`.webui_draft.json`: `{"version": 2, "id", "rev", "form", "origins": [keys that are the owner's], "base": <the loaded
config or null>, "base_source": {...} | null, "engine": <the engine's page state without the Advanced state>, "kept":
{...}}`.

`kept` is what the draft keeps of whose a value was before the engine took it: `preset` (the keys that were the
owner's before the Identity preset was switched on), `model_source` and `turbo_mode` (true or false while a model rule
holds that value: rule 3's second exception) and `preset_note` (the Identity preset's status text).

It also holds `picks`, the datasets picker's history (`now`, `run`, `gap_anchor`: lists of folders), so that "untick
everything, then tick another dataset" is a new training also after a restart, a roll-back or an Undo. A saved history
whose `now` is not the folders ticked after the load (a row this version could not put back, a file changed by hand)
is dropped: the ticks stand, and the next pick is a first pick.

The classic page's saved state has no such member and loses the history on every reload, as before. A file whose
`version` is not the number 1 or 2, or whose `kept` is not this shape, is moved aside as `.bad` and a fresh draft
starts.

A version 1 file loads (rule 8 above; its `preset_snapshot`, `prodigyplus_held` and, in a file of 4.75.1,
`hf_source_by_family`, `turbo_none_by_family` and `explicit_arch` move into `engine`) and is written as version 2 at
once. Its `device`, `devices` and `text_encoder_device` values are dropped (version 1 held the control spec's neutral
`cpu` and `auto`, which no page could change), so this machine's own stand.

It has no status text of the Identity preset, so `preset_toggle` carries no note after such a load until the preset is
switched.

The roll-back of a failed PATCH and Undo carry the engine's page state with the values and whose they are. The
Identity preset's snapshot is the engine's own (the settings as a config, as on the classic page), with whose each
value was kept beside it (`kept.preset`). Undo is not in the file.

When a whole copy cannot be put back:

- **Undo**: the draft stays exactly as it is (values, whose they are, id, rev, the file), the Undo is forgotten, and
  the error text is "The settings from before could not be put back: ...". This holds wherever the failure happens,
  also in a rule that runs after the values were put into the form being prepared.
- **A replacement from a state** (Run again, Continue, Bring from the classic page) whose state cannot be restored:
  nothing changes, and the error says why.
- **A failed PATCH or replacement whose roll-back fails too**: the draft is reset to a fresh one (a new id, the rev
  one higher so every page fetches it, no Undo), saved at once, and the error says "it was reset to a fresh draft
  (the settings are the defaults)".

### Visibility: one table, checked against the classic page

The classic page keeps its own show and hide bindings until phase 8 removes the page; the draft reads `rules.VISIBLE`
(226 keys; a key without an entry is always shown).

Conditions are data: the family in or not in a list (the effective family: a loaded model type in force, else the
path's; the "reads Hugging Face only" test of the model source and the single-file fields is written as a kind of its
own and reads the same family); another key's value in or not in a list; another key on or off; a number box above a
value, with what an emptied box counts as; one named rule (`h3_fl2va`: whether the model the samples use loads as
MiniMax H3's first-and-last-frame base, a rule on file names); all / any / not.

A key's condition includes its rows' and groups' conditions (a control inside a hidden row is hidden). It does not
include the condition of a control it reads where the classic page binds the two apart: "Keep FP4 backward weights"
follows the backward choice even while NVFP4 matmul is off and hides that choice, and the four EVA boxes follow "LoRA
start" even while the adapter hides it. Not visibility: the Advanced switch, a collapsed section, a tab that is not
open.

This is a second copy of the visibility rules only (never of a rule that changes a value), kept honest two ways:

- **The live test** (`tests/test_visibility_live.py`, which runs `tests/golden/visibility_sweep.py` in a process of
  its own) builds the real page and reads every control's effective visibility (its own and its rows' and groups').
  - Part 1, the consistent states: the page equals the table for every control, and every entry is seen both shown and
    hidden (every model; a Custom path of each family; each select, radio and switch moved once; every truth
    assignment of each condition's own atoms, on a family that makes its family atoms hold and on the fresh page's;
    the emptied number boxes and the name rule's inputs; each state where a control is hidden while an entry that
    reads it is shown by its own condition).
  - Part 2, the orders in which the classic page showed a stale family up to 4.75.1 (`STALE_ORDERS`: Custom and then
    the path, the path typed away and back, Reset, a Load, a reload after it, Open in Train and its Undo, a Load with
    a model type, a second Load where only the type differs, and more): each must run and is compared with the table
    like every other state.
  - Part 3, the setup Wizard's conditional settings in the same orders: each against its own condition worked out
    afresh, and the eight family settings against the test's own list of which family shows which.
  - The run in the suite takes about 135 s (626 states); `RULZ_VISIBILITY_FULL=1` runs every family in every part
    (about 13 minutes, 1441 states). Both NiceGUI versions (3.18.0 and 4.0.0) give the same result.
- **The boundary scan** (`tests/test_rules_boundary.py`, `VISIBILITY_SITES`) names every show and hide place of the
  Train tab by its source text with the keys it reaches: a new or removed place fails until the list and the table
  have it.
  - A second rule: a show or hide function reads only the value it is bound to (no control, no form, no engine
    inside), so it cannot go stale; the few that need a second input are bound to it too and listed with the reason
    (`VISIBILITY_READS_MORE`).

The key sweep (`tests/golden/sweep_keys.py`) is not part of this: it sets values on the form, not through PATCH.
The table is the rule itself, each condition on the values the form holds now.

**The classic page's repair** (the owner's decision of 2026-12-09, in release 2 of phase 3).

Up to 4.75.1 about forty show and hide places of the Train tab were bound to the model choice alone and read the path
inside, so with "Custom path" they showed the family that was in force when the model choice last changed (after
typing the path, a Load, any reload); and the model source radio and the single-file fields missed a Load's model
type.

Now every such place follows one value per page (`webui.ModelShowHide`, holding `rules.model_state`: the preset, the
path, `rules.visibility_family` and the effective family), set by one function on each of its three inputs: a change
of the model choice, a change of the path, and an assignment of the loaded model type (the engine's `explicit_arch`,
whose setter runs a hook the page registers; a hook that raises is reported like a change handler's error and the load
carries on). No value, no config and no notice changes: the golden recording is byte-identical.

**The setup Wizard** reads the same value.

Its eight family settings (`show_if=(Wizard.MODEL_STATE, ...)`: the two Ideogram 4 notes, the LTX-2.5 captions note,
Krea 2's text fusion and attention gate, the training adapter, "Preview with Krea 2 Turbo", "Preview with Anima
Turbo") are listeners of `ModelShowHide`, run by the property's own change callback after the bound sites; a listener
that raises is reported like a change handler's error and the others still run.

On the page they were not stale before (the Wizard's own model controls ran its refresh, which re-checks every
condition); what changed is that they no longer depend on that refresh succeeding and that they follow a loaded model
type. A test in the boundary scan keeps a Wizard condition from reading the model path on its own.

The Wizard's model-source and single-file conditions read the Wizard's own family (`to_config().arch_name()`: with a
model type written it is the type's; without one a single file's name can tell another family than the path, where the
Wizard and the Train tab then differ as before).

**A loaded model type stays with the run** (the owner's decision of 2026-12-08, in release 2 of phase 3). Up to 4.75.1
`to_config()` always wrote `model_arch: auto`, so a config for a Custom path that names no family lost its type at
Start, Save, Add to queue and at the Identity preset.

Now the type in force is written where the path does not say it (`rules.written_arch`, above), and everything that
reads the form's family reads the effective one. What comes with it:

- **A load is never changed by the Wizard.** `Form.load_scope()` is up for the whole of `from_config` and of a
  roll-back's restore (`Form.roll_back`).
  - While it is up the Wizard's refresh applies none of its family values (`MODEL_WIZARD_AUTO`); when the outermost
    one ends, failed or not, `Wizard.after_load` marks the values as the config's own and refreshes, which notes the
    family as followed and applies nothing.
  - The Wizard's own set-up, its Reset and a goal change apply the family's values as before, once, after the set-up's
    basics are in (`Wizard.holding_family` is up while they are written): up to 4.75.1 a bound control's refresh put
    them in half-way and the basics wrote over them, so on Ideogram 4 the learning-rate box showed 1e-4 where the
    family's value is 1e-5. What a Reset displaced is now what the Reset itself put in, as after a set-up.
- **A page reload applies nothing.** `restore_page` and the Train tab's Reset are outside the load scope. Up to 4.75.1
  a reloaded page's Wizard started without its record of the family values, so its first refresh put them over the
  restored form: a Wizard value changed by hand was lost, an extra switched on was switched back, a loaded config's
  values were replaced.

  Now `restore_page` decides the record right after the set-up flag, before any refresh can run
  (`Wizard.restore_model_auto`), with the family of the form as restored, which it takes from the method the refresh
  takes it from (`Wizard.family_of`):
  - the Wizard not set up (a page that never used it; Reset): a fresh Wizard's record, empty and current;
  - set up, and the saved record (`wizard_model_auto`) fits: its family is the form's, its `applied` keys are within
    that family's `MODEL_WIZARD_AUTO`, its `prev` keys within `applied`, its values plain. That record is taken, so
    the same clicks end the same with and without a reload in the middle;
  - set up, anything else (no record: a file of 4.75.1 or older; another family; not well-formed): the form's family
    noted with an empty record, nothing applied.
    - It is noted here and not at the first refresh, so that the saved state does not change on a page nobody touched
      (`persist` would write the whole state, over another open page's newer one).
    - Only a form that gives no config (a number box left empty) gets the stale mark, and its first refresh that
      succeeds notes the family and applies nothing.

  Accepted: after the first reload of a file written before this, the Wizard no longer knows which values were its
  own (on MOSS-Image the timestep setting then reads as an extra switched on, until the next set-up or model pick).
  And a model path typed while the form gives no config, followed by a reload before the form is whole again, keeps
  the earlier family's values, where without the reload the next refresh switches them.
- **The Wizard's family never lags the form.** The model source's listener (`Wizard.follow_model_source`) runs the
  family conditions and then a refresh, on a change of the model choice, of the path and of the loaded type alone.
  - The listener never applies a value: it runs before the Model rules of the same change, so the Wizard's family
    values go in where they did before (its own handler on the model choice, which runs after the rules; a bound
    control's refresh), and the end of a load only notes the family.
  - The live test asserts in every Wizard state that its family equals `to_config().arch_name()`.
- **Every load with a way back goes through one routine.** The Load button, a config upload, Continue and Open in
  Train load with `Form.load_with_undo(cfg)`: it takes the snapshot, the loaded type, a copy of the settings without a
  field (`_base`; a built page always has one) and what each undo keeper takes (`Form.undo_keepers`), then runs
  `from_config`.
  - When that raises, it rolls everything back (`Form.roll_back` with the type and `_base` from before, which it puts
    back first so every handler of the restore reads `to_config()` with them; then each keeper's put-back, after the
    roll-back's load scope has ended; every step runs even when one raises, and an error of the roll-back is reported,
    never shown in place of the load's) and raises the load's error; otherwise it returns the same roll-back for an
    Undo button.
  - A failure before the form is touched changes nothing and rolls nothing back: a file that cannot be read or is not
    a config (Load, upload), and Continue's and Open in Train's own checks (a record this version cannot read, a job
    name that is a path, a network path).
  - A failed Load never writes to the file (missing settings are appended only after a load that worked). Up to 4.75.1
    the Load button had no roll-back, and the type of an opened config stayed on the restored fields.
- **A roll-back puts the Wizard's record back.** The Wizard registers a keeper: at the snapshot it takes its record
  (`model_auto_state()`) and the values that decide the family (`Wizard.MODEL_SELECTING`: the model choice, the Custom
  path, the single-file box, and the loaded type); after the roll-back `restore_model_auto` decides for the Wizard as
  it is then, the same function a page reload uses.
  - So after an Undo with nothing done in between, the Wizard knows its values as before, as in 4.75.1 (whose restore
    ran outside a load scope and applied the family's values again); with something done in between (a set-up, a
    Reset, a goal change, a model pick, another load) its record is what fits the Wizard now, and a refresh after the
    Undo applies nothing (when the roll-back itself succeeded).
  - Only for a roll-back: when the Wizard is set up, the form gives no config (a number box empty), the record taken
    is valid for its family, and the model-selecting values and type are the ones taken, the record taken is current
    again.
  - The Undo puts back neither the set-up flag nor the goal (as in 4.75.1). Known limit, as in 4.75.1: an Undo does
    not put back the page's notes outside the form (`preset_note`, `save_path_typed`, `last_save_path`,
    `wizard_cfg_path`).
- **After a load, a change of the model by the owner is a model switch like any other**: with the Wizard set up,
  typing another path and typing the loaded one back applies the new family's values each time, and the loaded
  values the first switch replaced do not come back.

### Errors added

`exists` 409, `refused` 409, `invalid` 400 / 409, `config` 400, `example` 400, `classic` 404.

### The page (`/app/train`)

- **Layout.** Every view has the page header: the title "Train a LoRA", one line under it and the Guided /
  All settings switch at the right.
  - **All settings** (board B2 of `new-ui-overhaul-plan.md`, since 4.132.0): "Find a setting" in the header (the
    search, `Ctrl K`), a strip of the eight sections across the page, then the open section with its groups as tabs
    and the ticket beside it as a card.
    - Measured in 4.132.0, counting the part of the page that scrolls as one screen: a section with its groups closed
      fits one screen; an open group is at most about 2.6 screens at 1600 x 960 (11 of the 26 groups fit one screen)
      and about 2.1 at 1920 x 1080 (15 of 26), with a character draft.
    - The longest are Probes, Regions and loss watch, and Samples. (Before 4.132.0 the targets were two screens and
      one; the larger text and controls of the new look do not fit an open group of 19 settings in one.)
  - **Guided** (board B1 of `new-ui-overhaul-plan.md`, since 4.131.0): the path across the top, then the step cards
    in one column with the ticket beside them. No outline.
- **The strip** (`nav` "Sections", All settings only): one tile per section, a link to it: the section's icon in its
  tint, its name, "N settings" (the ones shown now), "N yours" and the number of issues.
  - The open section's tile has `aria-current="true"` and the chosen look (the accent border and fill, never the
    section's tint).
  - In a window lower than 900 px the tiles are the icon and a short name (Model, Dataset, Training, Adapter,
    Likeness, Saving, Experiment, Where to run) without the counts; the marks stay. Narrower than 900 px they are four
    to a row.
- **Groups as tabs** (All settings): under the section's title and one line saying what it holds, one button per group
  with its number of settings, "N yours" and "Needs fixing" (`aria-expanded`, `aria-controls`; a closed group's
  one-line summary is the button's tooltip).
  - Pressing a closed group opens it alone; pressing the open one folds it, and the page then says "Pick a group above
    to see its settings." **Open all** shows every group as one long page, each under its name, and becomes **Close
    all**.
  - A jump to a setting in a closed group opens that group beside the ones already open. A section with one group has
    no tabs. The address holds the open groups as before.
- **Tiles** (All settings): a setting is a tile, as many to a row as fit at 260 px or more each: its label, the (i)
  button, the "yours" mark with its reset, the control, the hint printed under it, the engine's note, the "Not saved"
  line; greyed while it cannot be used.
  - A row editor, a text area and the schedule's curves take the whole row.
  - A setting and what hangs under it are one cell of the grid (`.tf-cell`), so they stay together at any width: a
    readout (the steps in epochs, the sample size, the clean-end presets) stands under its tile, and a helper that
    needs room (a probe prompt's presets, a check button) takes the whole row with its setting. The folded blocks of
    the big groups (`cardBlocks.ts`) are unchanged and drawn as cards.
- **Drawn controls** (in the tiles of All settings only; Guided's cards, the extras, the race editor and a run's
  Settings view keep the plain control). All three write the same value through the same request as the plain one.
  - A stepper (one less, the box, one more) for a whole-number setting whose own value is 1 to 12 and whose control
    steps by 1 or does not say (`isStepper`): batch size, sample steps, seeds per probe and the like.
    - Steps, Rank and an "every N" that is off at 0 keep the plain box.
    - The buttons are named "One less: *label*" and "One more: *label*" and stop at the control's `max` and at its
      `min`; when it gives no `min` they stop at 1, or at 0 where the setting's label or hint gives 0 a meaning ("0 =
      all") or the page knows it has one (Feather) (`stepFloor`). The box can still be typed in.
  - The learning-rate schedule as a radio group of five curves (Constant, Cosine, Linear, Rex, Restarts), only while
    every choice the server offers is one of those five (`canDrawSchedule`); otherwise the select.
  - Warm-up steps with a small ramp beside the box whose knee sits at the warm-up's share of the steps.
- **A jump to a setting** (search, Help, an issue's link) ends with the setting in view and focused, also when it
  changes the section: the section's own "start at the top", and on a phone its "focus the title", do not run over
  a setting that was just found (they did before 4.132.0). Nothing outside the settings column moves: the column
  is the box its screen-reader-only texts are placed in, so the page is never taller than the window.
- **The path** (`nav` "Steps", Guided only): one node per step in the order of the cards ("1 What", then the sections
  Guided shows, then "Extras"), each a button with the section's icon in its tint, its name and its value now, and a
  Start flag at the end.
  - The values are read from the draft the page holds (`trainParts.ts`: the model's name, the dataset folder's name or
    "Not picked yet", "3,000 steps", "LoRA, rank 32", the likeness focus, "Every 250 steps", the number of extras that
    are on); no request is made for them.
  - A step is amber, with "Needs attention" for screen readers, while one of its settings has an issue in the draft
    or, for Dataset, while no folder is picked.
  - Pressing a node scrolls to its card and puts the focus on it; the node of the card in view has
    `aria-current="step"`.
  - The flag says Ready, Not ready or Checking (the same gate as Start) and goes to Start: it opens the sheet where
    the ticket is a sheet.
  - In a window narrower than 932 px the nodes are icons only and one line under them names the step in view ("Step 3
    of 8: Dataset, Not picked yet").
- **The ticket** ("Your run": `aside` "Summary", and the sheet's content):
  - the job name;
  - the other summary settings folded under "Saved in *folder* · Change" (open by itself while one of them holds
    unsent text, was not saved or has an issue);
  - a row per part of the run with a tick or an amber mark and the same values as the path (Experiment and Where to
    run are listed only while they have an issue), each a button to its step in Guided or its section in All settings;
  - the server's steps line (`notes.steps`);
  - "Show everything that will run", which opens the summary's full list of rows;
  - the race and noise notes;
  - the three estimates as tiles (the server's sentences, each with its help);
  - the issues;
  - the changes;
  - then, always in view at the foot, one status line ("Ready to start", or why Start is off), Start (the one red
    button) and Add to queue, Config and Send to vast.ai as three labelled buttons.
  - The ticket stays in view while the steps scroll, and its foot stays inside the window. In a window under 800 px
    high and at least 1,240 px wide the ticket scrolls as one; its whole foot stays in view, with Add to queue, Config
    and the other ways as one row of low buttons without icons (two rows while SaladCloud is on).
- **Narrower windows**: below a 1,240 px window (and on a phone) the ticket is a bar at the foot of the page that
  opens as a sheet; Start is in the bar, or in the sheet while it is open (one primary button at any time). The bar
  shows what stops Start first: the unsent text's "Fix ... first", else the first error or warning with "and N
  more"; a run that can start with only notes left says "Ready" and "and N notes".
- **Phone** (390 x 844): in All settings the sections are a list (the strip's tiles as rows, with "Find a setting"
  above them), one section per screen with its tiles one to a row; in Guided the goal tiles are rows.
- **The address** holds the open section and the open groups, so a reload keeps the place. Changing the section makes
  a history entry (Back returns to the section before); opening or closing a group does not.
- **Levels**: release 2 shows All settings (every `level` except `config`; `experimental` settings behind the
  switch that owns them), without the five tool settings of the settings list's section 9 (the seed soup and the
  probe noise check: phase 4 and release 3). `datasets` and `sample_height` have no entry of their own: they are
  drawn with `dataset_dir` (the datasets control) and `sample_width` (the samples' size). Guided is release 3.
- **A setting**: its control by `controls[key].kind`, its label and hint from the settings list, the engine's `note`
  under it, greyed out while `enabled` is false, not drawn while `visible` is false, and a "yours" mark with a reset
  while it is in the summary's `changes` (or, for a control with `follows`, while `yours` is true).
- **Changes** go out as PATCH on the current `id` and `rev`: at once for a switch, select or radio; 400 ms after the
  last key for a typed box and when the box loses focus.
  - **A number setting** is a text box with the number keyboard. One comma counts as the decimal point; a whole-number
    setting refuses commas and fractions. A refused text is not sent, holds Start while it stands, and leaves the value
    as it was; the reason is under the box. An empty box names the default that the run uses. The number boxes of a
    dataset row do the same. Those of a race configuration read a number the same way, but hold a refused text: the
    list is not sent until every value can be read. The value a pair came with is never refused.
  - **A box that holds what the draft holds sends nothing** (numbers compared as numbers: `32` is `32.0`), so tabbing
    through Alpha never makes it yours. A 409 `rev` replays the pending change on the draft it brings.
  - `skipped`, `overridden`, `notices` and `errors` are shown where they belong (under the control, or as a toast).
  - A change that could not be sent (an error, or given up after six 409s in a row) is marked under its control ("Not
    saved: ..."), and the control shows the draft's value again. Leaving the page sends a typed change that is still
    waiting.
- **Start and Add to queue are enabled only** while the summary held is for the draft's `id` and `rev`, no change
  waits or is on its way, and the last summary request worked; else they are disabled with the reason ("Sending your
  change...", "Checking the settings...", the request's error).
  - A refetch because of the `current` topic does not disable them. `POST /draft/start` and `/draft/queue` go out only
    after every waiting change was sent; when one could not be sent, nothing is posted. The click's own check on the
    server is the one that counts.
- **The draft is shared** (a phone and a desktop edit the same one): a live topic `draft` carries `{"id", "rev"}`
  (checked every 1 s, sent when it changed; both null until a request has made the draft; the server publishes the
  pair once per request, when the request ends, so the topic never carries the id of one draft with the rev of
  another, nor a draft a failed change was rolled back from); the page fetches the draft again when the pair is not
  the one it holds, and when the window gets the focus.
  - For one draft id the higher rev always wins; an answer with another id is taken only when its request started
    after the newest answer the page took (else the page asks again).
  - **A list setting is sent whole** (`datasets`, `race_configs`, `merge_loras`): when two devices change the same
    list at the same moment, the later one wins, rows the other added included. Known limit; one person on two devices
    does not edit one list on both at once.
- Run again and Continue are on the run page and in the Runs list's row menu; Queue again is on the run page and
  for the ticked runs of the list.

## Phase 3, release 3a: Guided (server side)

The classic setup Wizard's value logic is one shared Guide (`rulztrainer/app/guide.py`, stage 1); the draft runs it
over its own form (`draft.DraftGuide`), so Guided and the classic Wizard recommend, set up and switch models with the
same code. The classic page is unchanged apart from Try the new UI, which now opens `/app/` (same tab).

### Follow unless I set it

- The Guide writes a key only while it is the app's (`Draft._guide_may`): a key the owner set stays, whatever the
  Guide recommends. Values from a Load, Run again, Continue or a recipe are the owner's (rule 4). Alpha follows Rank.
- **An explicit request writes whoever set the key** and makes what it wrote the app's: the set-up
  (`/draft/guide/setup`), a focus, Use of an automatic key, and No on the Extras page. Each is one Undo.
- **A model switch moves only** the classic Wizard's basic settings (`WIZARD_BASICS`), its automatic settings
  (`WIZARD_AUTO`), the focus settings and the family values (`MODEL_WIZARD_AUTO`: MOSS-Image, Ideogram 4), and only
  where they are the app's. Leaving the family gives back what the family values replaced, unless the owner set the
  key since. Everything else the Guide recommends is an **offer** (`offers`, below) with its reason and Use.
- **Use** of an automatic key makes it the app's again (it follows from then on); Use of any other key makes it the
  owner's (the value was the owner's choice to take).
- **The app's value of a key** (what `reset` puts back, the summary's "the app would use") runs the Guide's set-up
  for the draft's goal and focus first when the draft is set up: the model-selecting keys and the datasets, then the
  set-up, then the owner's other drivers. Not set up: as release 2.
- **Inputs that are not settings**: this machine's GPU rows (`Hooks.gpu_stats`) and the ticked folders' scan
  (`Hooks.datasets_summary(paths, control_dirs)`: `webui.datasets_summary`, wired in the app's `Hooks(...)`; the draft
  passes the paths only).
  - Both are kept in memory only. Requests read them outside the draft's lock; the one exception is a draft restored
    set up, which reads the GPU rows once as it restores.
  - The GPU rows are read the first time the Guide needs them (a set-up, Use, a refresh, or that restore), never by
    opening the draft.
  - A PATCH of `datasets` scans only when the ticked folders differ from the ones the last scan was for (compared as
    the picker keys them), as the classic page rescans only on a tick: a change of a row's repeats, weight,
    resolutions or Kind does not scan; `/draft/guide/refresh` always does.
  - New GPU rows give offers only.
  - A scan that lands after the set-up writes `steps`, `resolutions` and `look_warmup` over the app's values and says
    so in `notices` ("The photo scan set ..."); its new save, sample and keep-checkpoint numbers are offers ("New
    suggestions after the photo scan (Use takes them): ...").
  - Before the set-up a scan changes nothing (the classic Photos page comes after the set-up).
- The prompts the app wrote follow the run's trigger word (`trigger_word`, else the first dataset's own), so a PATCH of
  either key can move `probe_face_prompt`, `probe_body_prompt` and `sample_prompts` (`Guide.follow_trigger`, the classic
  Wizard's too).
  - Only a key that is the app's is changed, and only while its text is what the app writes for some trigger word (or
    for none): the Identity preset's probe prompts and the goal's suggested sample prompts. An edited prompt is the
    owner's, and so are the prompts of a loaded config, of Run again and of Suggest prompts.
  - The classic Wizard keeps no record of whose a value is: there a text that is word for word what the app wrote for
    the last trigger word follows.
  - The probe prompts and references that a focus put aside follow too, so the next focus does not bring back the last
    subject's.

### The draft answer gains `guide` and `offers`

```json
{"guide": {"goal": "character", "focus": "face_focus", "set_up": true, "extras_yes": null, "extras_open": false,
           "family": "moss_image",
           "model_auto": {"family": "moss_image", "applied": {"weight_decay": 0.0001}, "prev": {"weight_decay": 0.01}},
           "extras": {"isolation": {"shown": true, "on": false, "off": false}},
           "gpus": [{"index": 0, "name": "RTX 5090", "total": 32607.0}],
           "scan": {"images": 62, "captioned": 62, "median_mp": 1.0, "outliers": 0, "missing": 0}},
 "offers": [{"key": "steps", "value": 4000, "text": "4000", "now": "3000", "reason": "Small dataset: more steps.",
             "applied": false, "auto": true, "visible": true}]}
```

- `goal`: `character`, `style` or `object`; `focus` one of the five character focuses (`face_focus`, `face_body`,
  `face_only`, `body_focus`, `body_only`), kept for the other goals but unused.
- `model_auto` is null until the set-up; `scan` is null without a scan; `gpus` is `[]` until the rows were read.
- `offers`: every recommendation the Guide has now, in its order: `text` the value as the classic Wizard shows it,
  `now` (since 4.145.0) what the control holds now in the same wording ("0.25 MP" beside "0.25 MP, 0.5 MP, 1 MP";
  "none" for no value, "" when it cannot be worded, and the page then words the bare value: up to four numbers or
  words joined with commas, else a count),
  `applied` whether the draft already holds it, `auto` whether Use makes the key follow again, `visible` whether the
  control is shown now.
- The draft file keeps the Guide's record (`guide`: goal, focus, set-up, focus stash, the Extras answer, the Kinds'
  and the family values' records); Undo and every whole replacement carry it. A file without it (release 2) is not
  set up. After a whole replacement (Load, Run again, a recipe) the family values' record is decided for the new
  values: not set up, fresh; set up and the record fits the family, kept; else the family noted with nothing applied.

### Routes

Every body carries `{"id", "rev"}` (409 `rev` with the draft when it moved on); every write answers `{"draft"}`.

| Route | Does |
| --- | --- |
| `POST /api/v1/draft/guide/setup` `{"goal", "focus"?}` | Not set up: the classic first set-up for the goal (keeps a form that has the Identity preset), then the focus (character only). Set up: the goal's recommended setup over the keys it writes, whoever set them (as the classic Reset), then the focus. One Undo ("Set up: <goal>"). |
| `POST /api/v1/draft/guide/focus` `{"focus"}` | The focus's settings. 409 `not_set_up` before the set-up, 409 `goal` when the goal is not a character. One Undo. |
| `POST /api/v1/draft/guide/use` `{"keys": [...]}` | Each key's recommendation, one Undo for the batch ("Use: ..."). 409 `no_offer` with `"keys"` when a key has no recommendation now: checked before anything changes, so nothing does (not the GPU rows the Guide holds, not its recommendations). |
| `POST /api/v1/draft/guide/extras` `{"yes"}` | The Extras page's answer; No switches every extra off, whoever set it. One Undo. |
| `POST /api/v1/draft/guide/refresh` | The GPU rows and the scan read again (no Undo); the page calls it when it opens Guided. |

Refusals are `409 {"error": <code>, "message", "keys"}`; 500 `draft` when the Guide raised while writing (the draft
put back as it was).

### `GET /api/v1/schema` gains `guide`

`{"goals": [{"id", "icon", "title", "text", "kind"}], "focuses": [{"id", "icon", "title", "text", "note"}],
"evidence": {<id>: {"badge", "text"}}, "extra_groups", "likeness_groups", "extras": [{"key", "group", "title",
"badge", "badge_text", "badge_tip", "short", "what", "tested", "cost", "control", "options", "off", "sub"}]}`: the
classic Wizard's own texts. Each extra has its evidence badge and its "What is this?" text (`what`).

### Recipes

The built-in three are the goals (`character`, `style`, `object`): applying one is the goal's set-up (one Undo,
"Recipe: <title>"). The owner's own are one file each, `<RULZ_TRAINER_HOME>/recipes/<slug>.yaml`
(`{"version": 1, "name", "created", "trigger_slots"?, "settings"}`).

- **The file name** comes from the name: lower case, every run of other characters a `-`, at most 64 characters,
  matching `^[a-z0-9](?:[a-z0-9-]{0,62}[a-z0-9])?$`.
  - A built-in id and the names Windows keeps for devices (`con`, `nul`, `com1` ...) are refused; a name has at most
    120 characters. A name that looks like an access token or key is refused (400 `bad_request`, the name not
    repeated).
  - A file whose `name` field does is listed as unreadable by its file name.
  - A file whose own file name looks like one is never named: `unreadable` holds the text "(a file whose name looks
    like a key)" for it, and an apply or delete with that id is 400 `bad_request` without the id in the answer (the
    file stays).
- **What a recipe holds**: the draft's values that differ from a fresh draft's on this machine, without the run-bound
  keys (job, output folder, datasets, trigger word, Isolation's class and kind, the subject description, references, holdout, resume, the model link, the race and merge
  rows, every file and folder setting, the sample start/end/reference pictures, the soup / noise / EMA files, the
  experiment), the one-off switches (`soup_run`, `noise_run`), a model given by path (a Hugging Face repo id is kept)
  and any text that looks like a token.
  - The Civitai token is never in a recipe.
  - **The trigger word in its prompts** is saved as `{trigger}` (`recipes.PROMPTS`: the sample, probe, self-training and
    reward prompts and the two crop captions; whole words, not in a sample prompt's flags), and `trigger_slots: true`
    says so. A draft without a trigger word is saved without that key.
- **Applying one** starts from a fresh draft (set up for the draft's goal and focus on the recipe's model when the
  draft is set up, so every other key gets the app's value with the set-up in), then sets the run-bound values and the
  recipe's values as a PATCH sets them (a recipe value refused is left out and named in `notices`, as is a key this
  version lacks).
  - The run-bound values then come over exactly as they were, whatever the new form's rules say (a hidden or
    greyed-out box keeps its value).
  - The recipe's values are the owner's; the run-bound keys stay whose they were; every other key is the app's. The
    Guide's record stays (goal, focus, set-up); the family values' record is decided as after a Load: kept for the
    family values the new draft still holds and that are the app's (a recipe value over one is not given back), when
    it fits the new form's family. One Undo.
  - **`{trigger}`** in its probe, self-training and reward prompts is filled in with the draft's trigger word ("the
    character" without one; `notices` names the owner's own prompts that say it). In sample prompts and crop captions it
    stays: a run fills it in when it starts. A prompt that is then what the app itself writes on this draft is the app's
    value, so it follows the next trigger word.
  - A file without `trigger_slots`: the last subject's word is told from the prompts when two or more of the app's own
    texts hold the same one, and replaced everywhere. Otherwise the prompts stay as saved and `notices` names the ones
    that may still name the last subject.

| Route | Does |
| --- | --- |
| `GET /api/v1/recipes` | `{"recipes": [the built-in three, then the owner's by name: {"id", "name", "created", "builtin": false, "count"}], "unreadable": [file names]}` |
| `POST /api/v1/recipes` `{"name", "replace"?, "id"?, "rev"?}` | Save the draft as a recipe. 409 `exists` unless `replace`; 400 `bad_request` / `builtin` for a name that gives no usable file; with id and rev, 409 `rev` when the draft moved on. Answer `{"recipe", "message": "Saved the recipe <name>"}`. The file is written whole through a temp file. |
| `POST /api/v1/draft/recipe/apply` `{"id", "rev", "recipe"}` | A built-in or own recipe; 404 `not_found`, 400 `bad_request` for a file that is not a recipe. Answer `{"draft"}`. |
| `DELETE /api/v1/recipes/{id}` | `{"deleted": id}`; 404 `not_found`, 400 `builtin`. |

### The probe noise check

`POST /api/v1/draft/start` takes `"noise_check": true`: the config is read with `noise_run` on for this Start only
(the switch is put back in the same hold of the draft's lock; no PATCH, the rev stays), then the normal Start checks
and the run: no training, the probes of the listed LoRA files.

409 `refused` when no LoRA file is listed, and for Wan 2.2 A14B, where the classic page hides the noise check
(`noise_run`, `noise_files` and `noise_seeds` are hidden there). `"noise_check": false` is the normal Start; any other
value is 400.

### Not in release 3a

Several seeds as a run set, the VRAM fit line, and the time and disk estimates (both are release 3b, below). The page
(`web/`) is stage 3.

## Phase 3, release 3b: several seeds and the estimates (server side)

### Run as: one run or several seeds

The draft holds a side value `run_as` = `{"mode": "one" | "seeds", "seeds": "<text>"}`. It is not a setting: never in
the config, the schema or the control spec. It is in every whole copy of the draft (`.webui_draft.json` gains
`run_as`; a file without it reads as one run), so Undo puts it back, and Reset leaves one run.

The draft answer (`GET /draft` and every route that answers the draft) gains `run_as` and `run_set` =
`{"count": n, "runs": [{"seed", "job"}]}`: the runs a Start would make, with the job names as they would be taken now
(empty for one run and for text that does not parse; at most 64 listed).

The seeds text is the Queue again box: empty is the config's own seed, `+n` is own seed + n, `1-4` or `1, 3, 7` a
list; each seed once. A set needs 2 to 16 seeds.

It is written through `PATCH /draft` like a control, as two keys of the draft's own:

| Key | Value | `reset` |
| --- | --- | --- |
| `run_as_mode` | `"one"` or `"seeds"` | `"one"` |
| `run_as_seeds` | the seeds text, at most 200 characters | `""` |

- The draft takes them off `set` and `reset` before the form sees them and writes them to `run_as` under the same lock
  and rev as the rest of the PATCH: a PATCH with only these keys is a write like any other (a change is one new rev,
  the same values change nothing); beside form keys, the whole PATCH is one rev.
- `skipped` reports what the draft cannot hold, as for any key, and nothing is written for that key: a mode that is
  neither value (`not one of its choices`), a seeds value that is not text (`not text`), holds a control character,
  or is longer than 200 characters. The seeds text is never refused for what it says (a text box holds any text, as
  stage 2c's row editors): text that does not parse is held as typed.
- `values` carries `run_as_mode` and `run_as_seeds`; `fields` carries both (`visible` and `enabled` true, `label` "Run
  as" / "Seeds", `options` for the mode). While mode is `seeds` and the text does not parse,
  `fields.run_as_seeds.note` is the parser's message; the summary's issue (below) is what blocks Start and Add to
  queue. Mode `one` keeps the text (a switch back loses nothing) and checks nothing.
- `POST /api/v1/draft/run-as` of the first 3b build is gone.

`GET /draft/summary` gains `run_as` rules in its issues: for a set that cannot run (a race, a resume state, bad text,
fewer than 2 or more than 16 seeds) an error issue `blocks: ["start", "queue"]` comes first and `start` / `queue`
say `can: false` with its text.

- `POST /draft/start` with a set: every run is named `<job>_s<seed>` (through the classic free-name rule against the
  running and waiting names and each other), validated and checked with the same `blocking` as one run (the first on
  its Start list, the others on their Add to queue list).
  - One refusal refuses the whole set with nothing written (409 `refused`, "Seed 3 (job_s3): <text>").
  - The runs after the first are written at the FRONT of the queue in one locked write, then the first starts; when
    that start fails the queued ones are taken out again.
  - Answer `{"started": true, "run", "message", "notices", "queued": ["queue:<id>", ...]}`. Each run's `experiment` is
    the job name when the config has none. `noise_check` is one run whatever the set says.
- `POST /draft/queue` with a set: the same checks (all on the Add to queue list), then every run appended in order in
  one write. Answer `{"queued": true, "entry": <the first>, "entries": ["queue:<id>", ...], "message", "notices"}`.

### The run-set file

`configs/<name>.runset.json` = `{"rulztrainer_run_set": 1, "seeds": "<text>"}` beside `configs/<name>.yaml`.

`POST /draft/save` of a `.yaml` / `.yml` config, after the config itself is written, writes it for mode `seeds` (text
that does not parse: no file is written or touched, and the answer's `notice` says "The seeds text does not parse, so
no run-set file was written."; the config is saved) and deletes a file of that exact name for mode `one` only when it
holds the `rulztrainer_run_set` key: a file that is not ours is never written over or deleted (the answer gets a
`notice`; the config is saved either way).

`POST /draft/load` of a path reads it in the same replacement (one Undo step): no file means one run, a file that
cannot be used (not JSON, not ours, another version, bad seeds) means one run with a notice in the answer's `notices`.
An upload has no such file. `POST /draft/to-classic` says in its message that the classic page runs one run when the
draft holds several seeds.

### `GET /api/v1/draft/estimates`

`{"id", "rev", "vram", "time", "disk"}`, each line `{"text", "level": "ok" | "warn" | "unknown", "basis"}`. Worked out
outside the draft's lock from the draft's current config, the history, this PC's GPU rows and the free space of the
output folder's drive; never a 500 (a line that cannot be worked out says so, `unknown`; a config the classic Start
would refuse puts that text in all three).

- `vram`: the config's own GPU (`device`) only. A finished run of the owner's first (the Guide's block swap offer
  reads the same run: `ok` when the set block swap is enough), else the Guide's table (`warn` when it needs more
  swapped blocks, otherwise `unknown`: never a table-only `ok`). Multi-GPU, fine-tune, race, SDXL, Wan 2.2 A14B, the
  MiniMax H3 models and a CPU run are `unknown`.
- `time`: finished local runs with a usable training clock (30 steps or more, not shared, not resumed, not a vast.ai
  record) that match the model, GPU, quantization, largest resolution, batch, checkpointing, adapter, optimizer, thinning
  and identity-loss use, block swap within 2 and rank within 2x: steps x seconds per step x the run's own wall / train
  ratio, as a range over those runs, times the number of runs of a set.
- `disk`: checkpoint, sample and state sizes measured in matching runs' own folders (cached on the folders' change
  times), times what `save_every`, `keep_checkpoints`, `sample_every` and `save_state` leave, times the runs of a set,
  against the free space (`warn` above 80% of it). Not counted: model downloads, caches, probe pictures.

## Phase 4, release 4a: Compare and Pick this file

The Compare page replaces the placeholder at `/app/compare`. It reads only routes that exist, plus one new route (the
common scale). Race runs are not in 4a.

### Address and slots

`/app/compare?runs=<id>:<slot>,<id>:<slot>`. An id is `encodeURIComponent`-ed (so its own colon is `%3A`); the slot is
written after a literal colon, and the parser splits on the last literal colon when what follows is 1 or 2 digits and
what is before it reads as `kind:...`. A plain list `runs=a,b` gives the slots 1, 2 ... in order (what the Runs list's
Compare button writes: `compareHref`).

The page repairs the address: a repeated id keeps its first entry, a slot used twice or outside 1..12 goes to the
lowest free one, and from the 13th run on the runs are left out with a note.

- Max 12 runs. Removing a run frees its slot (the others keep theirs, so their colours do not move); adding takes the
  lowest free slot. The page rewrites the address with `history.replaceState` (no new history entry).
- Slots 1-6 use the run colours and dash patterns 1-6 in the first row of charts; slots 7-12 use colours and patterns 1-6
  again in a second row titled "Runs 7-12" (the first row is then titled "Runs 1-6").
- Colours: the tokens `--chart-1` .. `--chart-6` of `web/src/guide/tokens.css` (dark / light: 1 `#338ced` / `#257de0`,
  2 `#e76624` / `#f47230`, 3 `#00a888` / `#00b894`, 4 `#9887ef` / `#6a4ce2`, 5 `#d28e05` / `#f2a600`, 6 `#e24d8b` /
  `#ee7fac`), read through `chartColors.ts`.
  - Red (`--accent`) is never a data line. Colour is on the line, the dot and the chip swatch only; all text stays in
    the text and muted tokens. Patterns in order: solid, long dash, short dash, dotted, dash-dot, long dash-dot.
  - A line carries its run's name at its end when the line ends are apart; the run chips (swatch with the same pattern
    and the name) are the legend.
- A race run (`race: true` on its Runs row, which `record_row` and `local_row` now add) cannot be added: the Runs
  list's Compare button is off with the note "Race review comes in a later release", the Add run picker lists it
  disabled, and a race id in the address shows a dashed chip with that note and is not loaded.
  - Nothing is fetched until the Runs list has arrived (it carries the flag); if the list cannot be read the page
    fetches and draws nothing and says so with Try again; a loaded answer whose own settings say `race` is refused as
    a second check. The Runs list also turns Compare off with a note above 12 ticked runs.

### Data

- Own-scale lines come from each run's `GET /api/v1/runs/{id}/status` through the same TypeScript models as the run
  page (`chartsModel.ts`): likeness is the `combined` line of `likenessSpecs`, loss the `smoothed` line of `lossSpecs`
  (same smoothing value as the run page, `rulz.smoothing`), identity the `mean combined` line of `identitySpecs`,
  regions the `held-out` subject line of `sweepRegionSpecs`.
  - `compare.test.ts` pins each Compare line to the run page's line for one status fixture. A run whose folder is gone
    has no `status`: its likeness and regions come from the kept record, it has no loss and identity line, and the
    chart says so.
- Pictures from `GET /api/v1/runs/{id}/pictures` (`probes`), files from `GET /api/v1/runs/{id}/saved`.
  - Live runs (state `running`) are read again every 15 seconds while the page is visible, and so is a run whose last
    read failed (the chip says "Could not load", "Not found" only for a real 404); finished runs are not.
  - A run taken off the page loses its cached answer, so adding it again reads it afresh. With On one scale the scale
    route is read again whenever a run's step or state changes.
- One slider over 0 .. the largest step of all runs. Default: the newest step at which every run has a probe, else the
  smallest run's last step (a run with no step at all, nothing kept, is left out of both). A dashed vertical marker on every chart sits at the slider step. Each chart has a Table
  switch that lists the values (each run's value at or before the step, at most 40 rows including the slider's row, which is marked).

### `GET /api/v1/compare/scale?runs=id1,id2,...` (On one scale)

Likeness probes only; the classic Compare's "On one scale" for the new page. Ids only: nothing but a run id is ever
resolved (a path, `..` or an unknown id is listed in `unknown` and never read). At most 12 distinct ids; none, or more
than 12, is a 400 `bad_request`.

Answer: `{"scale", "runs", "own", "unknown"}`.

- `scale`: the common scale values. They are the Trainer's defaults (`TrainConfig()`), as the classic starts it:
  `face_scale_span` 1.35, `face_scale_curve` 1.5, `body_scale_span` 1.35, `body_scale_curve` 1.5, `face_weight` 0.7.
  The classic's "Recommended" button is a choice of the user and is not applied.
- `runs`: `{<id>: {"probes": {"face": [[step, y], ...], "body": [...], "combined": [...], ...}}}` for every run with raw
  scores (`probe_raw`), rescored by `history.rescore` (the module `rulztrainer/app/comparescale.py`, shared with the
  classic page's `rescaled_runs`).
- `own`: `[{"id", "label"}]` runs left on their own scale (no record, or no raw scores: a queue entry, an old record).
  The page says "<run> has no raw scores and stays on its own scale".
- `unknown`: ids that resolve to nothing.

### Pictures and Pick this file

- One column per run, one row per probe (kind, seed and person), all at the slider step.
  - A cell is the run's picture at that step, else its latest one before it with "from step N", else "No picture yet".
    Whole picture on `--media-bg`; a click opens the Viewer (it keeps its picture across refreshes by run, row and
    step).
  - A row whose probe prompt text differs between the runs (exact text, ends trimmed; a person's own dataset prompt is
    used on that person's rows) shows a short note (the full texts are in its tooltip).
  - More columns than fit scroll sideways with the run names sticky at the top. Below 768 px two runs show at a time
    with arrows (and a swipe) to move one run along.
- Every column head has "Pick this file": a side panel with the run's saved files (`/saved`).
  - The file saved at the slider step is ticked, else the newest one saved before it ("nearest saved: step N"), else
    nothing with a plain message. An expert pair is one entry (two download links; Copy to ComfyUI copies both).
  - Download is the existing file URL; Copy to ComfyUI is `POST /api/v1/runs/{id}/comfyui` with the Files view's
    folder and replace dialogs (`useComfyCopy.tsx`).
- A run whose folder is gone: charts from the kept record, kept pictures if there are any, Pick this file off with "Files
  were removed".

## Phase 4, release 4b: Blind compare and Your votes

The Compare page gets a **Blind compare** button (toolbar, secondary) and a collapsible **Your votes** panel under the
pictures. Both use the classic page's vote file, `_votes.json` in the Previous Runs folder, and write the very same
records.

### The records (shared with the classic page)

- A vote is `{a, b, probe, seed, winner, blind, time[, scores]}`.
  - `a` and `b` are `votes.probe_item(<history record id>, step)`: the record id has no `history:` prefix (the new
    UI's `history:<id>`, or a `local:` id that a record holds, is mapped to the record's `id`).
  - `probe` is the picture entry's kind as a string (`face`, `body`), `seed` the entry's own seed.
  - The pairs come from one builder (`rulztrainer/app/blindpairs.py`, which the classic `webui.py` imports): one pair
    per (kind, seed) that both sides have a kept picture of at their step, whose files are there.
  - A run with no history record is refused ("Blind compare needs the run's kept pictures in Previous Runs").
  - `tests/test_blind_routes.py` votes the same runs and steps through the new route and through the classic call path
    and compares `a`, `b`, `probe`, `seed`, `winner`, `scores` and `votes.comparison_key`.
- `winner` gains `"bad"` (Both bad). `tally()` counts it as one loss for each side and in a new per-item `bad` count
  (every row has `bad`, 0 by default); `agreement()` skips it like a tie; `latest_blind` keeps it as the comparison's
  latest vote (a later vote on the same comparison, from either side's order, replaces it, and it replaces an earlier
  one).
  - Share is wins / (wins + losses + ties), bad votes being among the losses.
  - **Older Trainer versions** read only `a`, `b` and `tie`: their `_valid` rejects `bad`, so for them a comparison
    whose latest vote is "bad" falls back to its earlier vote (no crash, the vote is just not counted there). The
    classic Your votes table has a **Both bad** column.
- Data-loss protection. Only a **missing** `_votes.json` counts as empty.
  - A read that gets PermissionError (Windows readers hold the file briefly) is tried again a few times.
  - A file that is there and cannot be parsed (not JSON, not a list) is, on the next `record` or `clear` (`record_ex`,
    `clear_ex`), moved aside to `_votes.unreadable-<YYYYmmdd-HHMMSS>.json` in the same folder (a number is added when
    that name is taken) and logged, and the new state is written to a fresh file; the answer carries the kept file's
    name ("Your votes file could not be read; it was kept as <name> and a new one started.").
  - A file that stays locked is neither moved nor replaced: the write fails (`VotesUnreadable`) and the vote is not
    saved.
  - `votes.load()` keeps its lenient signature (an unreadable file reads as empty) for callers that only display;
    `load_strict()` is for the new paths. A moved-aside name is not a run record (a name starting with `_`).

### Routes (`rulztrainer/app/blind.py`)

Plain `def` handlers; POSTs need the page token as every write does.

- `GET /api/v1/compare/blind/options?runs=id1,id2` (max 12): per run `{id, ok, note, steps, default}`: the steps that
  have kept probe pictures and the run's best step. `ok` is false (with the note above) for a run with no record.
- `POST /api/v1/compare/blind {x: {run, step}, y: {run, step}}` starts a session and answers
  `{session, total, index, counts, done, pair, revealed}` with `pair = {id, label, x_img, y_img}`.
  - `label` is the probe kind and seed ("Face probe, seed 1"), never a run name or path; `x_img` and `y_img` are
    `/api/v1/compare/blind/img/<token>` with random tokens only. The random side flip of every pair is chosen and kept
    only on the server.
  - 400: the same run at the same step; 404: no such run; 409 `no_record`; 409 `no_pairs` ("These two have no probe
    pictures in common").
- `GET /api/v1/compare/blind/img/{token}`: the picture of a live session's token (it counts as the session's use); 404
  for any other. The file is found again under the history folder with the run-file safety (`runs.contained`: links
  followed, no `..`, drive, backslash or device name), and a record file name that leaves the folder never becomes a pair.
- `GET /api/v1/compare/blind/{session}`: the current `{total, index, counts, pair, revealed[, names]}`, or `done: true`
  (lets a phone or a lost reply recover). A revealed pair carries its names.
- `POST /api/v1/compare/blind/{session}/reveal {pair}`: marks the current pair revealed and answers `{x, y}` with the
  names ("<run label> step N"). A pair that was revealed is saved as not blind whatever the switch does afterwards.
- `POST /api/v1/compare/blind/{session}/vote {pair, choice}` with `choice` `x`, `y`, `same`, `bad` or `skip`.
  - `x` and `y` are mapped through the pair's flip to `a`/`b`; `same` is `tie`; `bad` is `bad`; `skip` records
    nothing. `blind` is `not revealed`.
  - Answers `{names: {x, y} (null for a skip), pair (the next one) or done, index, total, counts, kept, voted}`. A
    retry of the answer just given for the previous pair (same pair, same choice) gets the stored answer again and
    records nothing twice.
  - Any other pair that is not the current one is a 409 `stale` whose body is the current state, so the client
    resyncs.
  - 503 `votes_unreadable`: the votes file is locked or unreadable; 503 `votes_busy` ("Your votes file is busy;
    nothing was saved."): the cross-process lock on the votes file could not be taken (writes never go on without it);
    in both the vote is not saved and the pair stays the current one.
- `DELETE /api/v1/compare/blind/{session}` (page token needed): ends the session; its picture tokens answer 404 from
  then on. Answers `{ended: true}`, or `{ended: false}` for a session that was already gone (safe to repeat). The page
  calls it (keepalive, best effort) on Stop, Close, when every pair is done, and when the view goes away.
- Sessions are in this server process only: 2 hours without use, at most 20 (the least recently used goes).
  - An unknown or expired session, or a restart, is 404 `{"error": "session_gone"}`. A session is bound to the history
    folder it was built from: its picture tokens are served only from that folder, and its votes are written there.
  - If the Previous Runs folder setting has changed since, the session ends and every route answers 404 `session_gone`
    with the message "This blind compare ended because the Previous Runs folder was changed." (votes already cast are
    kept).
- `GET /api/v1/compare/votes?runs=id1,...`: the classic Your votes.
  - `rows` (`item` text as the classic words it, `run` the record id and `step` for a run row, `wins`, `losses`,
    `ties`, `bad`, `share`, `share_text`) sorted by wins minus losses, filtered to the comparisons that involve those
    runs (ids mapped to record ids; none given: every vote, Test LoRAs votes included); `counted`, `unblind`, `total`,
    `all`; `agreement` per scorer (`n`, `agree`, `share`) and the `combined_sentence`; `unreadable`
    (`{reason, message}`, with no rows) when the file cannot be read, and `kept_aside`, the last file moved aside in
    this process. 400 above 12 ids.
- `POST /api/v1/compare/votes/clear {confirm: true}`: `{forgotten, kept}`; 400 without `confirm: true`; 503
  `votes_busy` / `votes_unreadable` when the lock was not taken or the file stayed locked (nothing changed). A corrupt
  file is moved aside (`kept`) and the votes start again.
- The Your votes panel is also on the empty Compare page (no runs ticked): it then shows every vote, Test LoRAs votes
  included, and Forget all votes is reachable there.

### The page

- Blind compare opens a chooser: X run + step, Y run + step (selects; steps are those with kept probe pictures; a run
  that cannot be compared is disabled with its note). Defaults: the first two usable runs at the slider step, each
  snapped to the nearest step that has kept pictures (the lower when two are as near); one usable run gives that run at
  two steps. The same run at the same step is refused. Start opens the full-screen view.
- The view: pictures X and Y side by side (stacked below 768 px), whole picture on `--media-bg`, the probe label,
  "Pair 3 of 12", the buttons X better (1), Y better (2), Same (3), Both bad (4), Skip (S) all secondary and equal,
  Stop (Esc), and a Show names switch.
  - After a vote the two names show for 1.6 s, then the next pair. One request at a time: the buttons are disabled
    while a vote or a reveal is on its way; with Show names on each pair is revealed on the server first, and only
    then can it be voted.
  - Keys are ignored while the focus is in a text input, select or textarea, or with Ctrl, Alt or Meta held.
  - A 409 resyncs on the server's current pair with a note; session_gone shows "This blind compare ended (the Trainer
    restarted or it sat unused); votes already cast are kept." with Start again.
  - The done screen shows this session's counts (X better, Y better, Same, Both bad, Skipped) and a link to Your
    votes.
- Your votes (collapsible): rows for the compared runs (the run's chip swatch when it is on the page), wins, losses, ties,
  both bad, win share; the agreement table and the combined sentence; the unblind note; Forget all votes with a confirm
  naming the count ("Forget all 37 votes? This also forgets Test LoRAs votes and cannot be undone."); the unreadable-file
  and kept-aside messages.
- Test LoRAs votes: release 4c adds blind compare of two test columns (`POST /api/v1/tests/{where}/{id}/blind`, below);
  the summary shows Test LoRAs votes when no runs are compared.

## Phase 4, release 4c: Test LoRAs

Set up, start, follow, stop and read LoRA tests (the classic "Test LoRAs" tab) from the new UI, on This PC and on Fleet
instances; blind-compare two columns of a test; Pick a tested file. Server: `rulztrainer/app/testroutes.py`, registered
after `blind` and before the catch-all. This section is the whole contract for the web part.

### One path with the classic tab

- Every action is a module-level function of `webui.py` that the classic tab's handlers call too: `lt_form_spec` (the
  form's checks and the spec), `lt_validate` (the full check, This PC), `lt_remote_precheck` (an instance: what needs no
  files there), `lt_start_local` (`lt_start` under `modelstore.start_guard` and `JOB.start_lock`, the live test and the
  GPUs a training job or an intruder reduction run holds asked again inside the lock), `lt_start_remote`,
  `lt_stop_test`, `lt_remote_poll`, `lt_pull_once` (shares the classic tab's `_LT_PULLS_LOCK`), `lt_fetch_lora` (Pick's
  copy), `lt_confined_file`, `lt_grid_model`, and `blindpairs.blind_pairs_from_test` (moved out of `webui.py`).
- `Hooks.tester` is `webui.lt_api(...)`: those functions bound to their folders (install folder, Fleet downloads folder,
  instances, ssh route, launch). `None`: every `/api/v1/tests` route answers 503 `tester`. `scripts/demo_runs.py` gives
  one rooted in its own folder.
- `tests/test_test_routes.py` checks that the classic tab calls `lt_form_spec`, `lt_start_local`, `lt_start_remote` and
  `lt_stop_test`, and no longer `lt_start`, `lt_stop` or `lt_remote_stop` itself. It also checks that the routes
  call the same functions, and that a start refused for a live test, a GPU held by training, a GPU held by intruder
  reduction, or a busy model cleanup gives the same words both ways.
- Start on an instance makes the test id on this PC and sends it in the spec (`rulz_agent test-start` honours it).
  - No ssh route (nothing was sent), the precheck, or the instance's own refusal: "Not started: ...".
  - The start's answer was lost (ssh 255, timeout 124, or an exception), or a success came back that cannot be read:
    `test-status <id>` is asked.
    - Found: started.
    - Anything else, "No test named" included (the instance checks the spec before it makes the test, so the start may
      still be on its way): the test folder is made with `remote.json` `"unconfirmed": true`, and the answer is "May
      have started on instance N as test <id>: <why>. Check that test before starting again." It is never "Not
      started". The classic tab shows the same words and follows that test.
  - The follower (below) settles an unconfirmed test: any status answer clears `unconfirmed` (so does the classic
    tab's own check, `lt_remote_poll`); "No test named" turns it `failed` only after the start's timeout (600 s) plus
    300 s since the start.
- `remote.json` (this PC's notes on an instance test) also keeps `loras: {contestant: "output/<job>/<file>"}` (what this
  PC sent) and `unconfirmed`. Pick trusts `run_ids` and `loras` from it only, never the downloaded `spec.json`.

### Rules for every answer

- Labels and opaque keys only: no config body, no token, no absolute path. Error and refusal texts, and every name,
  label and status line read from a test's files (`name`, contestant and soup labels, `current`, `error`, `reason`,
  `scale_note`, instance job labels) go through `testroutes.redact`, which takes out:
  - web addresses (`http://`, `https://`) → `<address>`; `hf_` tokens → `<token>`; `Bearer <value>` → `Bearer <token>`;
  - the value of an `Authorization:` pair, and the value after `api_key`, `apikey`, `access_token`, `auth_token`,
    `token`, `secret`, `password`, `passwd`, `pwd` or `key` followed by `=` or `:` (any length) → `<token>`;
  - `X-Amz-*` values → `<signature>`; hex strings of 32 or more characters → `<token>`;
  - `user@host` and IPv4 addresses with or without `:port` → `<address>`;
  - Windows, UNC and POSIX absolute paths → `<path>`.
  Texts are cut to 400 characters (names and labels to 200).
- `where` is `pc` (This PC) or an instance id (digits). A test is `/api/v1/tests/{where}/{id}`, and `id` matches
  `loratest.TEST_ID_RE`.
- A test's `spec.json`, `results.json` and `status.json` go through one loader (a downloaded test is instance data):
  - Files over 16 MiB are not read. Every field is type-checked before use: an id is used only when it is a string.
  - Contestant ids `c<N>`, soup ids `s<N>` (at most 64 together); a soup's `of` only names contestants. Strengths are
    in the spec and within 0 to 2, seeds are whole numbers, prompt indexes are within the spec's prompts (at most 256
    prompts, seeds, strengths and devices). A spec with more pictures than `loratest.MAX_CELLS` is shown without its
    contestants, prompts, seeds and strengths (an empty grid).
  - Scores are finite numbers or null. Texts are cut to 200 characters (prompts to 2,000).
  - Picture paths are made again here (`loratest.image_rel`), never read from the file.
  - `state` is always one of the state words below, `unknown` for anything else; `done`, `total` are whole numbers
    (0 otherwise); an `eta_s` that is not a number gives no `eta_text`.
  - Anything else is left out. One broken test never breaks the list or its own page.
- POSTs need the page token. Actions that start, stop or download need `{"confirm": true}` (400 without it).

### `GET /api/v1/tests/options?runs=id1,id2&steps=id1:step,id2:step&target=pc|<instance>`

The Compare page's runs (at most 12; ids as on the Runs list), the slider step per run, and the target. 400 for more
than 12 runs or a target this PC cannot send to. The targets are This PC plus the Fleet's instances; an install that is
itself an instance has only This PC.

```
{target, targets: [{id: "pc", label: "This PC"}, {id: "<instance>", label}],
 runs: [{id, run_id (bare Previous Runs id or null), label, ok, reason, job (instance target),
         files: [{key, label ("000500" | "final" | "best"), name, step (int or null), size (bytes or null),
                  unavailable}],
         default (a file key or null)}],
 others: This PC: [{key, label, run_id, reason, files}] (runs and job folders not compared);
         an instance: [{key: "job:<job>", job, label, run_id, running, reason, files: null}],
 presets: [{key, label, kind, text}] (built-in and saved; trigger word and subject from the first local config),
 trigger_found, defaults: {name: "LoRA test", seeds: [1, 2], strengths: [0.8, 1.0, 1.2], devices: [first free GPU]},
 gpus: [{id: "cuda:N", label, busy (reason or null)}], live (id of a running test here or null),
 contact (instance target: {ok, error}; null for This PC), on_instance}
```

- File keys: This PC `run:<record id>::<file>` or `dir:<folder>::<file>`; an instance `job:<job>::<file>`. They are
  opaque to the page: send them back as they came.
- An instance target maps a Compare run only when its record's `source.instance` (a Fleet run: its record's instance)
  is that instance and its job is in the instance's job list. Otherwise the row says "Not on instance N." When the
  instance does not answer, `contact.ok` is false with the reason.
- An instance's job list and each job's file listing are reused for 30 s (options, files, check and start), and one
  request spends at most 60 s asking the instance: past that, a row's `reason` (or the check's refusal) is "Instance N
  took too long to answer; try again."
- `default`: the step save with the largest step at or below the slider step. The final file counts as saved at the
  run's last step when that is known. When nothing is at or below the step: the final file, else best, else the newest
  file.
- `GET /api/v1/tests/options/files?target=<instance>&job=<job>`: `{job, files, reason}` for one of `others` on an
  instance.

### `POST /api/v1/tests/check {draft}`

No GPU and nothing written. `draft`:

```
{target: "pc" | "<instance>", name, picks: [{key}] (order = c1, c2 ...), soups: [[pick index, ...]],
 prompts: [{text, kind: "face" | "body" | "both"}], seeds: [1, 2] or "1, 2", strengths: [0.8, 1.0] or "0.8 1",
 devices: ["cuda:0", ...], base: true | false, companions: [{path, strength}]}
```

`companions` ("Also load"; optional, left out when there are none): other LoRAs on at a fixed strength in every picture
(`docs/lora-test-contract.md`, section 2). A row with an empty `path` is skipped; 400 when it is not a list of
`{path: text, strength: number or text}`. An instance target and two or more GPUs are refused in `refusal`.

`base` ("Also render without the LoRA"; the page ticks it, a draft without the key means false; 400 when it is not a
boolean) adds strength 0, rendered once for the whole test (`without_once`), and `pictures` counts it once.

400 for an unknown or repeated key, a soup index out of range, a bad device or prompt kind. Answer:

```
{ok, target, pictures, estimate ("12 pictures, about 4 min to 12 min on 1 GPU"), refusal (first one or null),
 picks: [{key, label, reason}] (This PC: another base model or LoRA layout than the first pick, an unreadable config),
 driver: {contestant: "c1", label, model, render: {width, height, steps, cfg}, references: {face, body} (counts),
          note}, devices (the GPUs that count), live}
```

- The checks run in the classic order and words. A GPU a training job or an intruder run holds is dropped from
  `devices`, as the classic form does, which gives "Pick a GPU that no training job is using." when none is left.
- This PC: `lt_validate`, then a live test ("Test <id> is still running; wait for it or stop it first."). An instance:
  `lt_remote_precheck`; the instance checks the rest when it starts, and its refusal comes back as it is.
- An instance that does not answer while the picks are read: 200 with `ok: false`, `refusal` "Instance N did not
  answer: <reason>" (redacted), `picks: []`, `driver: null` (never a 500).
- The driver is the first pick: its run's model, sample settings and references decide every picture. On an instance
  only the note.

### `POST /api/v1/tests {draft, start_key, confirm: true}`

- `start_key`: 8 to 80 characters of letters, digits, `-` and `_`, one per Start press. A key belongs to the draft it
  was first sent with.
  - A repeat of a key after which a test may run gets the first answer again, with its status code and
    `repeat: true`; nothing is sent again. Kept: started, may have started, a This PC launch that failed with its test
    saved, and the 502 below. Since 4d an answer is never dropped within 24 hours (`ANSWERS_KEPT_FOR`); older ones down to the last 200. In this process only.
  - A repeat while the first is still on its way gets 409 `in_progress`.
  - The same key with another draft gets 409 `start_key_reused` ("This start_key was already used for another test;
    make a new one for each Start press.").
  - A clean refusal (409 `not_started`) is not kept, so the same key may try again.
- Answer 200: `{started: true | false | null, test_id, where, message, url, repeat}`.
  - `started: null`: may have started; show the message and follow the test.
  - A launch that failed on This PC: `started: false` with a test id (the test folder says why).
- 409 `not_started` `{message[, check]}`: the check's refusal (an instance that did not answer included), or the start's
  own refusal in the classic words (for example "Not started: test <id> is still running...", "Not started: cuda:0 is
  busy (...)", "Not started: <the instance's refusal>").
- 502 `unknown` `{error, started: true | null, test_id, where, message, url: null, repeat}`: an instance start that
  started (or may have) as `test_id`, whose folder here could not be made (rare). Do not start it again.
- After an instance start the follower is started for the test.

### `GET /api/v1/tests?limit=100` (1 to 300)

`{tests: [{id, where, instance, name, state, state_text, created, url}], live}`, newest first, This PC's and the
downloaded instance tests. `limit` is clamped to 1 to 300. An instance test's state is the one on disk; listing never
asks an instance.

### `GET /api/v1/tests/{where}/{id}`

```
{id, where, instance, url, name, created, state, state_text, active, done, total, eta_text, current, error, reason,
 can_stop,
 instance tests also: unconfirmed, pulled,
   contact: {state: "waiting" | "checking" | "ok" | "no_answer", last_answer, last_try (epoch s or null), error,
             retry_in (s), pull_error, note (null, or "The instance does not have this test yet; its start may still
             be on its way." / "The instance does not have this test any more.")},
 spec: {contestants: [{id, label, kind: "file" | "soup", of (soups), run_id}], prompts: [{index, text, kind}], seeds,
        strengths, devices, pictures, companions: [{name, strength}] (file names only)},
 notes (only when there are some): [warnings the test runs with, redacted],
 results: null | {complete, scale ("run" | "references" | null), scale_note, best_strength: {cid: strength | null},
                  winner: null | {contestant, strength, combined, label}, render: {width, height, steps, cfg, seconds,
                  gpus}, measures: null | {clarity, framing: {ok, note}, copy: {ok, note, limit, baseline}},
                  suggested: null | {contestant, strength, label (null when nothing is suggested), why,
                  not_checked: [..]},
                  companions: [{name, strength, matched, missed, unread, warning}] (empty without any)},
 grid: {columns: [{contestant, label, kind, strength, face, body, gold, combined, n, winner, best}],
        rows: [{prompt_index, prompt, kind, seed, cells: [null | {face, body, gold, combined, img}]}]},
 exports: {grid: ["grid.jpg" | "grid_01.jpg" ...], scores: bool, report: bool}}
```

- A test with the extra measures (`docs/lora-test-contract.md`, section 4) also has, on each column, `clarity, soft,
  framing: {kept, counted, base_miss} | null, copy, copied, copy_limit` and, on each cell, `clarity, frame, kept, copy,
  copy_of` (a file name, never a folder). `measures` and `suggested` are null for a test of an older Trainer, and the
  page then shows none of it. A suggestion naming an unknown contestant or strength 0 is shown as none.
- The strength 0 column is shown as "No LoRA" with no Pick button; a winner at strength 0 reads "Winner: no LoRA
  (strength 0) ... No save scored higher." (the last sentence only on a complete test). The suggestion is shown under the winner, labelled as advice, with what was
  not checked. A pick's strength is null when the file's best strength is 0.
- With companions the page lists them with how many layers matched (a warning with its icon and the word), says they
  are on in every picture, names strength 0 "No tested LoRA" (and in the winner and best strength lines) and shows
  `notes` while the test runs. Before there are results (running, failed, lost) the names and strengths come from
  `spec.companions`.

- States: `queued`, `loading`, `rendering`, `scoring` (active), and `done`, `stopped`, `refused`, `failed`, `lost`
  ("Lost on the instance": the instance no longer has a test it had; not active, nothing to stop), `unknown`. A dead
  pid on This PC reads as failed; an instance test's state is always its own status, never made from a pid (also for
  a downloaded test without `remote.json`).
- Before `results.json` exists, the grid shows the pictures already on disk on This PC, without scores.
- `img` is `/api/v1/tests/{where}/{id}/img/images/...`.
- An instance test's GET never waits on the instance. It answers what is on disk and starts at most one background
  check of that test. The check runs `test-status` at most every 10 s, and after the instance did not answer it waits
  20, 40 ... up to 120 s (`retry_in`). When the test has ended it downloads the test once (`lt_pull_once`).
- A download refused for what it is (`webui.LtPullRefused`: an unsafe listing entry, a link, a folder outside the
  downloads folder, a bad id) is not tried again (`pull_error`), and that ended test is not checked any more; a broken
  copy or a folder move is tried again on the next check.
- "No test named" from the instance is an answer (`contact.state` `ok`, with `note`):
  - an unconfirmed start becomes `failed` ("the start did not reach it") only after 900 s since the start;
  - a test the instance had becomes `lost` after 600 s of such answers.
- The follower keeps notes on at most 500 tests.
- The page reads the test again every few seconds while it is active, or while it is unpulled or unconfirmed.

### Stop, pictures and exports

- `POST /api/v1/tests/{where}/{id}/stop {confirm: true}`: This PC writes STOP; an instance gets `test-stop`. Answer
  `{stopping: true, message}` ("Stopping: the picture in hand finishes, then what is rendered is scored"), or 409
  `not_stopped` with the reason.
- `GET /api/v1/tests/{where}/{id}/img/images/<...>`: a picture through `lt_confined_file` (`images/` only, picture
  types only, no `..`, links followed and kept inside the test folder); 404 otherwise.
- `GET /api/v1/tests/{where}/{id}/file/{grid|scores|report}[?page=N]`: an export of a test with results.
  - It is made the first time it is asked for (`loratest_export`, off the event loop, one at a time per test) and then
    served from that folder: `export/` for a test of This PC (the classic tab's exports, from its files);
    `export-checked/` for a test from an instance, made only from the checked spec and results the GET serves (no
    instance paths; picture paths made here).
    - An `export/` an instance sent is never served, and a pull never writes into `export-checked/`. `exports` in the
      GET lists the folder that is served.
  - The grid is a JPEG shown inline, with `X-Pages` set to the number of pages (`?page=2` ... for more). The scores
    (xlsx) and the report (PDF) are downloads.
  - 409 `no_results` before there are results.

### Pick

- `GET /api/v1/tests/{where}/{id}/pick/{contestant}` gives `{run_id, file, label, step, strength (the column's best),
  where, local, instance, job, fetched}`.
  - A soup gets 409 `cannot_pick` ("A soup is mixed during the test and is not saved as a file ...").
  - A file without a run (a loose folder) gets 409 `cannot_pick`.
  - An instance test whose `remote.json` is missing, or does not name the contestant's file in `loras` (an older
    Trainer's notes), gets 409 `cannot_pick`; the file never comes from the downloaded `spec.json`.
  - A contestant the test does not have: 404 `contestant`.
  - `local` is false, and `fetched` null, while a download of that file is running.
- `POST /api/v1/tests/{where}/{id}/pick/{contestant} {strength}` → `{"remembered": true, "strength": n}` remembers the
  strength for the file's ComfyUI info card (`docs/lora-test-contract.md`, "Picks"). The page sends it when the tested
  file is downloaded or copied, not when the panel opens. 400 `strength` unless it is a number above 0; the refusals of
  the GET; 409 `cannot_pick` for strength 0, a strength the test has no pictures of, a file that is not on this PC, or
  one that changed since the test.
- A test of This PC: open Compare's "Pick this file" for `history:<run_id>` with `file` ticked and the strength noted.
  The run is not renamed (the classic relabel is not used).
- An instance test with `local: false`: offer **Download from instance N**.
  - `POST .../pick/{contestant}/download {confirm: true}` gives `{id, state: "running", instance, job, file, bytes,
    size, frac, error, fetched}`. Follow it with `GET /api/v1/tests/downloads/{id}` (the same shape). One copy per file
    at a time; the last 50 are kept in this process.
  - A second request for a file that is being copied joins the running job (same `id`).
  - The copy (`lt_fetch_lora`) goes into a hidden `<Fleet downloads>/<instance>/.rz-part-*/` folder and is moved to
    `<Fleet downloads>/<instance>/<job>/<file>` (plus the job's `config.yaml` when it is not there yet) only once its
    size matches; the part folder is removed whatever happens. A failed copy ends `state: "failed"` with a redacted
    `error`, and a new request may try again. It refuses:
    - a move of the downloads folder in progress;
    - a link on the way, or a folder outside the downloads folder;
    - a file the instance does not list for that job;
    - a short copy (it is removed).
- When `local` is true (or the download is `done`), `fetched` is `{download, comfyui}`:
  - `GET /api/v1/tests/fetched/{instance}/{job}/{file}` downloads the file (409 `downloading` while a copy of it is
    running; 404 `file` when it is not there).
  - `POST /api/v1/tests/fetched/{instance}/{job}/{file}/comfyui {how}` is Copy to ComfyUI, as
    `POST /runs/{id}/comfyui` (`how` null, `replace` or `both`; 409 `exists` asks which; 409 `comfyui_folder` when no
    ComfyUI folder is set).
  - These sibling routes exist because a vast.ai record with one downloaded file has no job folder the run routes can
    reach.

### Blind compare of two test columns

- `POST /api/v1/tests/{where}/{id}/blind {x: {contestant, strength}, y: {contestant, strength}}` starts a session of
  `blind.py`. The answer and every later route (`/compare/blind/{session}`, `/reveal`, `/vote`, `/img/{token}`,
  DELETE) are release 4b's.
- The pairs are `blindpairs.blind_pairs_from_test`: one per (prompt index, seed) both columns have a picture of. The
  label is "Prompt N, seed S" (N counted from 1).
- Votes are `votes.test_item(test id, contestant, strength)` with `probe` = str(prompt index), written to the Previous
  Runs folder's `_votes.json`. These are the classic tab's records: `tests/test_test_routes.py` compares a vote through
  the new route with the classic call path, for a test of This PC and for a pulled instance test.
- Picture tokens resolve through `lt_confined_file` bound to the test folder. 400: the same column twice, or a column
  the test does not have. 409 `no_results`; 409 `no_pairs`.
- Your votes (`GET /api/v1/compare/votes`): a Test LoRAs row's `item` reads "<test name> · <LoRA label> at strength
  1.00" (the LoRA label as the test shows it, e.g. "finished-elena · 000200"; a soup's label), from the test's folder
  on This PC or a test downloaded from an instance (its checked spec, redacted). When the test is not here any more:
  the classic text "Test <id> · <contestant> at strength 1.00".

### The demo

`scripts/demo_runs.py` builds tests of every state in `DIR/output/_tests` (queued, running, done, stopped part way,
failed; `serve` gives the queued and running ones the server's own pid, so they stay queued and rendering while it
runs, as a started tester process writes them). It also builds a finished test of instance 4242 in
`DIR/fleet/4242/_tests`.

`demo_tester` roots every tester function in DIR, and the probe presets file is `DIR/configs/probe_presets.json`; a
record's job folder is looked for under DIR, never the real app folder:

- `DemoRemote` answers instance 4242 from a table (jobs `vast-run` and `other-run`) and never contacts anything; its
  test-start and test-stop are refused.
- `DemoRR` stands in for the copies.
- `demo_test_launch` only writes a final status.
- The model cleanup lock is `DIR/output/_model_cleanup.lock`.

`tests/test_demo_isolation.py` replaces webui's own tester defaults and `webui.ROOT` with raisers, calls every 4c route,
and checks that nothing changed outside DIR, including the real `output/_tests` and the real Fleet downloads folder.

## Phase 4, release 4d: Compare extras (slice 1)

The classic Compare tools on the new UI's Compare page: the settings that differ, experiment statistics, seed soup
(Average now, and the probe-selected soup as a run of its own) and post-hoc EMA. Routes:
`rulztrainer/app/compareroutes.py`, registered before the catch-all. Slice 2 (model card, Hugging Face upload, Score
sample folders) is not part of this.

### One path with the classic page

| Tool | The function both pages call |
| --- | --- |
| Settings that differ | `webui.record_config` + `webui.compare_table` (hooks `record_config`, `compare_table`) |
| Experiment numbers | `webui.experiment_report(name, records, choices, job_dir_of=None)` (hook `experiment_report`; the new UI passes its resolver's `history_job_dir`) |
| Experiment choices | `history.save_experiment_ex` (classic: `history.save_experiment`, the same writer) |
| Average now | `averaging.make_plain_soup` (classic Seed soup's Average now button) |
| Post-hoc EMA | `averaging.make_posthoc`, `averaging.run_checkpoints` (classic Average now and "Use this job's checkpoints") |
| Probe-selected soup run | `webui.soup_run_config` (hook `soup_run_config`), then `hooks.blocking` + `hooks.start_run` / `hooks.queue_add` |

Rules that come with the shared functions (both pages):

- **Choices file**: `<history>/_experiments.json`, written under the lock `<history>/_experiments.lock`
  (`train_queue.QueueLock`, strict) by read, change, write to a temporary file, replace.
  - A file that does not parse (or is not an object) is moved aside as `_experiments.unreadable-<time>[-n].json` and a
    new one written; nothing is lost.
  - A file that cannot be read (Windows sharing lock, after 5 tries) or a lock that cannot be taken refuses the write
    (`ExperimentsUnreadable` / `ExperimentsBusy`; classic: its existing "could not be saved" notice).
  - The new UI waits at most 2 s for the lock (another page or program writing), then answers 409 `busy`; the classic
    page waits as it always has.
- **One averaging job at a time** in this process (`averaging.JOB_LOCK`, never waited for): a second Average now or EMA
  from either page is refused with "Another averaging job (Seed soup or Post-hoc EMA) is running; wait for it to
  finish."
- **No file is replaced**: the output is `<job>_soup_plain.safetensors` or `<job>_posthoc_ema_<tag>.safetensors`
  (`<tag>`: `sr<sigma>` for Power, `b<decay>[-<end decay>]`), and the next free `-2`, `-3` ... when the name is taken
  (never `_<digits>`: that would read as a step).
  - It is written to a partial file of its own (`<name>.<pid>-<random>.partial`) and then given the free name by a
    hard link, which never replaces a file, also against another process (a name taken meanwhile moves it on to the
    next free one; a rename where links are not possible).
  - A leftover partial file never takes a name, and one a day old or more is removed by the next write of that output.
  - This holds for the classic Average now and EMA now buttons too: they write `-2`, `-3` ... beside an existing file
    instead of replacing it, and share the one-job lock with the new UI.
- **This run's checkpoints** are its step saves only: `<job>_<6-digit step>.safetensors`, no `_r<rank>`, no expert
  file. A final, best, soup or EMA file, or anything else without a step in its name, is never one of them (a
  step-less file would switch post-hoc EMA to modification-time order).
- **Refused**: fewer than 2 files, the same file twice, an expert file of a two-expert pair (Wan 2.2 A14B, by name),
  and what `soup.read_ingredient` refuses (OFT, BOFT, DoRA, the combined kinds, GLoRA).
  - Exact rank (0) needs LoRA files (the soup's own rule). A run whose record says Wan 2.2 A14B is not offered at all.
  - The new UI checks the files' headers before any job or run starts (`averaging.ingredient_refusal`: the same
    refusals, and an exact soup of LoKr / LoHa files), refuses files of different models (the records' arch, else the
    file's `modelspec.architecture`), and refuses an average whose files' total size passes 40 % of the RAM free now
    (8 GB without psutil).
  - A post-hoc EMA takes at most 32 checkpoints. A link or junction whose target is outside the run folder is neither
    listed nor used.
- **A run that is running now** is not averaged (its folder is still being written).

### Rules for every answer

Files are named by **opaque keys** this server listed: `"<run id>::<file name>"` from
`GET /compare/average/options`. A key is resolved to the run's own folder (`contained`), never to a path from the
browser. Answers carry labels, file names, run ids and numbers; error texts go through `testroutes.redact`. Changing
routes need the token (403 / 401 without it) and `confirm: true`. Every route is a plain def; an average runs in a
thread of its own.

### `GET /api/v1/compare/settings?runs=id1,id2,...` (2 to 12)

```
{"runs": [{"id", "label", "partial": bool}],
 "rows": [{"setting", "head": bool, "values": [text per run], "hidden_difference": bool}],  # first: job_name
 "same": bool,              # only the head row: the settings are the same
 "partial": bool,           # a setting some run did not record was left out for every run
 "left_out": [setting],
 "unavailable": [{"id", "label", "reason"}]}
```

The classic Compare settings' table (`compare_table`): differences are found before anything is hidden. Each value is
then scrubbed of token-like parts (`hf_...`, `Bearer ...`, `Authorization:` values, `token=` / `key=` / `api_key=` /
`secret=` values, `X-Amz-*` values, hex strings of 32+ characters); paths stay, as on the run page.

A setting whose name says it is a secret (`token`, `secret`, `password`, `api_key` ..., alone or after `_`) shows
`<hidden>`. Each row has `"hidden_difference": bool`: true when values that differ look the same after the scrub. 400:
fewer than 2 or more than 12 ids. 409 `state`: fewer than two of them have settings. 503 without the hooks.

### Experiments

`GET /api/v1/experiments`:

```
{"experiments": [{"name", "runs": n,
                  "arms": [{"arm", "runs": n, "finished": n, "ids": ["history:<id>", ...]}],   # oldest first
                  "choices": {"metric", "start", "how", "baseline_arm"}}],                    # newest first
 "choices_unreadable": bool, "metrics": ["combined", "face", "body", "gold"], "hows": ["mean", "best", "final"]}
```

`GET /api/v1/experiments/report?name=&metric=&start=&how=&baseline=`: the classic section's numbers. Choices left out
are the experiment's saved ones (classic defaults: combined, half, mean, no baseline). `start` is `half` or a step
(0 or more).

```
{"name", "choices": {...},
 "rows": [{"arm", "runs", "total", "mean", "sd", "ci_low", "ci_high", "copy_over", "kept", "source",
           "points": [{"label", "score", "seed"}], "labels": [...]}],
 "arms": [...], "baseline", "verdicts": [text], "pool": text}
```

404 `experiment`: no experiment of that name. 400: an unknown metric, how or start. 500 `report`: the report failed
(redacted).

`PUT /api/v1/experiments/choices {"name", "metric", "start", "how", "baseline_arm"}` → `{"name", "choices",
"moved_aside": null | "_experiments.unreadable-<time>.json"}`. 409 `busy` (the lock), 409 `unreadable` (the file
could not be read; nothing written), 409 `busy` also when another program holds the file for a moment (retry),
503 `history` (the folder cannot be written), 404, 400 (`start` above 999999999 too).

### Average now and post-hoc EMA

`GET /api/v1/compare/average/options?runs=id1,...` (1 to 12):

```
{"runs": [{"id", "label", "job", "ok": bool, "reason": null | text, "live": bool,
           "files": [{"key", "name", "kind": "step"|"final"|"best"|"other"|..., "step": n | null,
                      "expert": null | "high_noise" | "low_noise", "size", "modified", "url"}],
           "checkpoints": [key, ...]}],        # this run's step saves, in step order (post-hoc EMA's set)
 "busy": bool,
 "defaults": {"rank": 32, "strengths": "1.0, 1.15, 1.3",
              "ema": {"mode": "power", "sigma": 0.15, "decay": 0.5, "end_decay": null, "rank": null}}}
```

`POST /api/v1/compare/soup {"files": [keys], "rank": 32, "confirm": true}` → 202 `{"job": <job>}`. The plain soup
(strength 1, no probes) of 2 to 32 files, from any of the page's runs.

**Where it goes**: the FIRST file's run folder, as `<that folder's name>_soup_plain.safetensors`. Its metadata has
`rulztrainer_soup_owner` (that run's id) and `rulztrainer_soup_inputs` (JSON: `[{"run", "file"}]`, run ids and file
names only, never a path) besides the soup's own `rulztrainer_soup` and report.

`POST /api/v1/runs/{id}/ema {"files": "checkpoints" | [keys], "mode": "power" | "decay", "sigma": 0.15, "decay": 0.5,
"end_decay": null, "rank": null, "confirm": true}` → 202 `{"job"}`. `"checkpoints"`: this run's step saves. Listed
keys must all be this run's step saves (409 otherwise). `sigma` in (0, 0.288), `decay` and `end_decay` in [0, 1),
`rank` 0 (exact) to 4096 or null (the inputs' rank).

`GET /api/v1/compare/average/jobs/{id}` → `{"job"}`; `GET /api/v1/compare/average/jobs` → `{"busy", "jobs": [newest
first]}` (the last 50 this process ran).

```
job: {"id", "kind": "soup" | "ema", "run", "state": "running" | "done" | "failed", "message", "started", "ended",
      "seconds", "error": null | text,
      "result": null | {"file", "url", "saved",      # the new file's name, its address, the run's /saved
                        "text",                      # the classic notice's describe() line
                        "report": {"agreement"?, "norm_ratio"?, "energy"?, "strength"?, "effective_step"?, "layers"?,
                                   "ingredients"?, "rank"?, "steps"? [n], "weights"? [w], "how"?}}}
```

409 `busy`: another averaging job runs (either page). 409 `state`: the run is running now or has no folder here. 409
`refused`: Wan 2.2 A14B, an expert file, fewer than 2 files, an EMA file that is not one of this run's checkpoints.
404: a key's run or file is gone. 400: a key this server did not list, a path, the same key twice (also through two
ids of one run), no confirm.

409 `refused` before any job: what the headers show the soup would refuse (OFT, DoRA ...), files of different models,
too little free memory. A soup that fails inside the job ends as a `failed` job with its text; a job whose file was
written but whose report could not be read is still `done`, with the file.

The new files show up like any other file of the run: `/runs/{id}/saved` lists them as `kind: "other"`, `step: null`;
Test LoRAs lists them by name (never as a step, never its default pick while step saves exist); Keep newest N moves
step checkpoints only, so they stay; Continue resumes from `state_<step>` folders only, so they never matter there.

### The probe-selected soup as a run

`POST /api/v1/compare/soup-run/check {"files": [keys], "rank": 32, "strengths": "1.0, 1.15, 1.3", "name"?}`:

```
{"ok": bool, "can_queue": bool,
 "source": {"id", "label", "job"},     # the run that supplies the model, the probes and the references
 "job": "<job>-soup" (made free) | null, "files": [{"key", "run", "name"}], "rank", "strengths": "1, 1.15, 1.3",
 "refusal": null | text, "start": [text], "queue": [text], "warnings": [text], "notes": [text]}
```

The config is `webui.soup_run_config`: the FIRST file's run record's whole settings (Queue again's rule: refused when
not all were recorded), changed as the classic Train tab's "Pick the soup with the probes when I press Start" switch
changes them (`steps` 0, `soup_files`, `soup_rank`, `soup_strengths`), plus: a free job name `<job>-soup` (or `name`),
the experiment tags cleared (a soup is no repeat of its arm), `resume_state` cleared, and the settings the validation
refuses beside `soup_files` cleared (`webui.SOUP_RUN_CLEARED`: `resume_from`, `race`, `sample_model_path`,
`noise_files`, `block_audit_every`; with any of them set the classic switch would be refused at Start).

`refusal`: settings not all recorded; a full fine-tune's settings; Wan 2.2 A14B; a vast.ai record whose settings name
a network path; a network path in a local record's output folder, model files or references (never looked up from
Compare); model files (`model_source` files), a local Hugging Face model folder (`model_source` hf with a path, not a
repo id) or face / body references that are not on this PC ("these are the instance's paths" for a vast.ai run); the
files' own refusals as for Average now; strengths that are not numbers above 0.

Before starting the server checks `steps == 0` and 2 or more soup files once more. `start` / `queue`: what
`hooks.blocking` says stops Start / Add to queue now (a job or LoRA test running, the GPU held, the config's own
checks), redacted.

`POST /api/v1/compare/soup-run {"files", "rank", "strengths", "name"?, "start": "now" | "queue", "start_key",
"confirm": true}` → 200 `{"started": bool, "run": "<run id>" | null, "entry": "queue:<id>" | null, "message",
"notices", "source", "job", "repeat": bool}`.

Started through `hooks.start_run` (`start_training_result` via `when_valid`) or queued through `hooks.queue_add`: the
same as Start and Add to queue, not through the Train draft (the draft is left as it is). Idempotent by `start_key`
(as 4c's tests): the same key and body → the first answer with `repeat: true`; the same key for another body → 409
`start_key_reused`; still on its way → 409 `in_progress`.

409 `refused` `{"error", "message", "check"}`: the check's refusal or the first start / queue reason, or what the
start said. A start or queue add that raised may have gone: 502 `{"error": "unknown", "started": null, "message": "...
may have started / been queued ... Look at Runs / the queue before you try again", ...}`, kept for the key (a repeat
gets it again and nothing starts twice).

### The demo

`scripts/demo_runs.py` adds the experiment `demo-exp`: arms `rank 16` and `rank 32`, seeds 1 to 3, all finished, the
probe scores lifted 5 points for rank 32 and spread per seed.

Each run has real tiny LoRA files written without torch (`demo_lora`: rank 4 on two 8 x 8 layers, ss_steps metadata):
step saves at 100, 200, 300 (post-hoc EMA) and a final file (seed soup), a face reference, a probe prompt and a
dataset folder in DIR. `demo.json` lists the arms' run ids under `experiment`. The probe-selected soup goes to the
demo's fake start or the demo queue.

`tests/test_demo_isolation.py` calls every 4d route with `webui.ROOT` replaced by a raiser and checks nothing outside
DIR changed and no process started.

## Phase 4, release 4d: model card, Upload to Hugging Face, Score sample folders (slice 2)

Server side only (`rulztrainer/app/cardroutes.py`, `rulztrainer/app/scoreroutes.py`, `rulztrainer/scoreruns.py`).

### One path with the classic page

- The card is `rulztrainer.modelcard`, the classic dialog's own functions: `default_options`, `sample_images`,
  `matching_scores`, `write_card`, `privacy_scan`, `confirm_info`, `upload_card`.
  - Both pages hold the same **per-run card lock** (`modelcard.card_lock(job_dir)`, a process-wide lock per job
    folder): `write_card` and `upload_card` take it without waiting, so a second write or upload of the same run (from
    either page) is refused (`CardBusy`) instead of racing.
  - `write_card(replace=False)` refuses an existing card (`CardExists`); the classic dialog keeps replacing as before.
- An upload is bound to what was shown: `modelcard.plan_hash(repo_id, confirm_info(...))` covers the repo id, whether
  it exists, its visibility, a new repo's visibility, the files and their sizes, and the card's fingerprint
  (`card_fingerprint`: card.json's bytes, each uploaded file's name and size, its content for files up to 8 MB, its
  change time for larger ones).
  - `upload_card` checks all of it again under the lock, uploads in one commit and never retries.
  - A repo the plan said was new is created with `exist_ok=False` and read back before the commit: a 409 (it appeared
    after the plan, its visibility never confirmed) or a refusal stops with nothing uploaded; a created repo that
    reads back missing or with another visibility than confirmed gets no commit.
  - A failure raises `UploadFailed` with an outcome from the phase reached: `failed_nothing_uploaded` (before the repo
    was created or the commit began, including the 409 above), `repo_created_nothing_uploaded` (the repo was made and
    nothing was committed: the commit was refused with a 4xx other than 408/409/425/429, the read-back failed or
    disagreed, or a create that got no clear answer is found there afterwards), `repo_may_exist_nothing_uploaded`
    (creating the repo got no clear answer and it could not be looked up: look at the repo and its visibility first),
    `may_have_uploaded` (the commit failed any other way: look at the repo first).
  - `repo_info` has a 30 s timeout (`modelcard.HUB_TIMEOUT`); huggingface_hub's `create_repo` and `create_commit` take
    none, so the card lock is held until the hub answers or the connection fails.
- The hub is reached only through `hooks.hf_api_factory(token or None)` (webui wires `huggingface_hub.HfApi`). Without
  it the upload routes answer 503 `unavailable`; there is never a fallback client. `hooks.hf_saved_login()` answers
  only whether a saved login exists (webui: `modelcard.hub_token() is not None`).
- Score sample folders is `rulztrainer.score_folders`, run as a process of its own
  (`python -m rulztrainer.score_folders ... --status <status.json> --stop-file <STOP>`): the CLI's new `--status` keeps
  a status file current (`StatusFile`) and `--stop-file` stops it between pictures (nothing saved, exit 3).

### The token

A typed token travels only in the body of the plan call and of the confirmed upload call. It is not stored (no module
state, file, job record or kept answer), is left out of the upload key's fingerprint, and is taken out of every error
text literally (`<token>`) before the text is redacted. The upload thread holds it in its closure until the upload ends.
No saved login and no token → 400 `token_needed`.

### Card routes

- `GET /api/v1/runs/{id}/card?file=<saved file name>` (default: the final file) → `{"file", "step", "files": [{"name",
  "step", "final", "size"}], "defaults": {"title", "repo_file", "trigger_word", "description", "license_id",
  "license_name", "license_link", "widget_prompt", "include_scores", "images"}, "licenses": [{"id", "label"}],
  "pictures": [{"key", "step", "url"}], "pictures_at_step", "scores", "card": {"exists", "ready"}, "job_name_warning",
  "saved_login", "live"}`.
  - Pictures are the probe renders of the file's step (else of every step); a key is the path below the run's
    `probes/` folder, the url the run file route's thumbnail.
  - 404 `file` for a name that is not one of the run's LoRA files; 409 `state` without a job folder here or a LoRA
    file.
- `POST /api/v1/runs/{id}/card {"file", <the defaults' fields>, "images": [keys], "include_scores", "allow_job_name",
  "replace_existing", "confirm": true}` → `{"files": [{"name", "size"}], "readme", "readme_body", "civitai",
  "manifest_hash", "card", "file_url", "never_uploaded"}` (manifest_hash: the card's fingerprint).
  - A picture key the GET did not offer → 400.
  - The run running → 409 `state`; the lock held → 409 `busy`; a card there without `replace_existing` → 409 `exists`;
    the privacy scan → 400 `{"error": "privacy", "message", "problems": [{"level", "where", "message"}] (redacted),
    "only_job_name"}` (only the job name: send `allow_job_name: true`).
- `GET /api/v1/runs/{id}/card/files/{name}`: a file inside the run's `card/` folder only (404 otherwise); README and
  civitai.txt as text, pictures inline, other files as downloads, `nosniff`, sandboxed.

### Upload routes

- `POST /api/v1/runs/{id}/card/upload/plan {"repo_id", "private", "allow_job_name"?, "token"?}` → `{"repo_id",
  "exists", "visibility": "private" | "public" | null, "will_create", "private" (a new repo's), "files": [{"name",
  "size"}], "readme_replaced", "public_warning", "manifest_hash"}`.
  - Looks at the repo only; creates nothing.
  - 409 `no_card` (write the card first, or a card file that cannot be read: local errors are never 502), 400
    `privacy`, 409 `busy`, 502 `hub` (the hub or the connection only; redacted, raised with no exception chain to the
    hub's error).
- `POST /api/v1/runs/{id}/card/upload {"repo_id", "private", "allow_job_name"?, "manifest_hash", "upload_key",
  "confirm": true, "token"?}` → 202 `{"job": {"id", "run", "repo_id", "state": "uploading", ...}, "repeat": false}`.
  - Under the card lock (held by the route, then by the upload thread until it ends) the plan is made again; another
    hash → 409 `changed` (nothing uploaded).
  - Idempotent by `upload_key` (8 to 80 of `A-Za-z0-9_-`): the same key and body → the first answer with
    `repeat: true`; another body → 409 `upload_key_reused`; still on its way → 409 `in_progress`.
  - Answers (here, and for the score, soup-run and 4c test starts: `testroutes.StartKeys` with `ANSWERS_KEPT_FOR`) are
    never dropped within 24 hours; older ones down to the last 200 (30 upload jobs).
  - An upload whose thread cannot be started ends its job as `failed_nothing_uploaded` (500, not kept: the same key
    may try again); a thread torn down mid-upload ends it as `may_have_uploaded`.
- `GET /api/v1/runs/{id}/card/upload/jobs/{job}` → `{"job": {"id", "run", "repo_id", "state": "uploading" | "done" |
  "failed", "outcome": null | "done" | "failed_nothing_uploaded" | "repo_created_nothing_uploaded" |
  "repo_may_exist_nothing_uploaded" | "may_have_uploaded", "url", "message", "started", "ended"}}` (the uploads of
  this server process, as kept above); a job of another run → 404.

### Score sample folders

- `POST /api/v1/compare/score-folders/check {"runs": [ids], "folders": [{"path", "name"?}], "refs"?: {"from": id} |
  {"face": [paths], "body": [paths]}, "baseline"?: path, "gpu": "cpu" | "cuda:N", "face_weight": 0-100}` → `{"ok",
  "runs": [{"name", "source": "run" | "folder", "id", "path" (as typed; null for a picked run), "ok", "reason",
  "pictures", "face", "body", "both", "steps"}], "baseline", "refs": {"from", "face", "body", "missing", "typed"},
  "pictures", "face_pictures", "body_pictures", "estimate_s", "gpu": {"device", "free", "held_by"}, "refusals",
  "notes", "face_weight"}`.
  - A picked run contributes its `probes/` folder (pictures named by step and face / body).
  - References default to the `face_refs` / `body_refs` of the first picked run that can be scored; a `refs.from` that
    is not a run here → 400; more than 200 references in all → refused.
  - Typed paths must be absolute (400 otherwise); a folder is resolved once (links followed at the folder itself) and
    that path is checked, counted and scored; it is refused when it is not there, not a folder, has no pictures, has
    more than 50,000 entries under it (the walk stops there), belongs to the training run that is running, or is the
    scoring results folder.
  - Pictures are counted with the walk the scoring does (`score_folders.picture_files`: sub-folders included, no link
    or junction below the folder followed; the classic page's scoring walks the same way now). Folders are only read.
    UNC paths are not refused (the classic page refuses none). At most 8 runs and folders.
- `POST /api/v1/compare/score-folders {... as check, "start_key", "confirm": true}` → `{"id", "message", "repeat"}`;
  409 `refused` `{"error", "message", "check"}` when it was refused (also under the start lock: the GPU, a picked run
  that started running, a folder or reference that went away, a command line over 24,000 characters) or the process
  could not be launched (its folder is marked failed); neither is kept, so the same key may try again.
  - A launch that broke in a way that may have left a process running → 502
    `{"error": "unknown", "id", "message", "repeat"}`, kept. Idempotent by `start_key` as above.
- `GET /api/v1/compare/score-folders` →
  `{"runs": [{"id", "state", "created", "device", "names", "text", "frac"}], "live"}`;
  `GET /api/v1/compare/score-folders/{id}` adds `"sources", "baseline", "face_weight", "summary" [lines], "error",
  "workbook" (url), "by_step": [{"run", "step", "face", "gold", "body", "n_face", "n_body"}], "pictures"`;
  `GET .../{id}/workbook` (xlsx download); `POST .../{id}/stop {"confirm": true}` (STOP in its folder; 409 `state`
  when ended).
  - States: `queued`, `loading`, `scoring`, `saving`, `done`, `failed`, `stopped`.
  - Each run answer has `"stopping"` (STOP asked, not ended): its `text` is then "Stopping after loading..." while
    queued or loading (the CLI looks for STOP before it loads anything and at each progress report; a model load in
    hand finishes first) or "Stopping...".
  - A run id whose folder is a link or junction out of `output/_compare` is no run (404; not listed).
- Each run is `output/_compare/<sfYYYYmmdd-HHMMSS-xxxx>/`: `run.json` (what was asked, the pid and its create time),
  `status.json`, `STOP`, `run.log`, `likeness_runs.xlsx` and `.json`. Nothing else is written.

### The GPU a scoring run holds

`rulztrainer/scoreruns.py` is the one source: a run holds its device from the moment its folder exists, and so does
the classic page's in-process scoring while it runs (`scoreruns.claim` / `release(token)`, an owner token). A run is
live while not final and its process runs: the pid from `run.json`, else the one the process writes itself into
`status.json` (with its create time); a pid another process has now is not the run.

With no pid yet it is live for 120 s after the folder was made. A `run.json` or `status.json` that cannot be read is
read once more, then counts as live (never failed); a run whose `run.json` cannot be read (or is not written yet)
holds every GPU.

When the process cannot be told from another with its pid (no create time recorded or readable, or no psutil on
Windows), the run counts as failed after 30 minutes with no change (`STALE_AFTER`).

A process confirmed by its create time stays live however quiet (a first model download can be long): Stop it, or end
its process, to free the GPU. webui reads it in training's Start checks (`start_checks`), the queue's tick (start and
the queue-empty message), out-of-memory recovery, the LoRA tester's busy GPUs (`lt_local_busy`, which the classic
tester's GPU list now uses too), intruder reduction's held GPUs (`it_held_gpus`) and the power blockers (the PC does
not sleep under a scoring run).

A scoring start (`webui.sf_start`, under the model cleanup lock and the start lock) asks again: one scoring at a time
(any device), and a GPU held by the training job, a LoRA test or an intruder reduction run is refused.

The classic Score and export button now claims its device the same way (`webui.sf_claim`) and is refused beside a run
that holds it: the claim, the scoring and the workbook run in one thread of their own (`webui.sf_classic_score`), off
the event loop, and the claim is let go when the scoring has really ended, even when the tab is closed meanwhile.

### The demo

The first experiment run (`demo.json` `card_run`) is the card's run. The hub is `demo_runs.DemoHub` (repo
`demo/existing-repo` exists, private; calls are recorded, nothing is sent); `modelcard.HfApi` and
`modelcard.hub_token` are raisers, `HF_HUB_OFFLINE=1` (env_for) and `huggingface_hub.constants.HF_HUB_OFFLINE` is on;
there is no saved login.

`demo.json` `score_run` is a finished scoring of two experiment runs (made-up scores, a real workbook). A scoring
start runs nothing (`demo_score_launch`: the run ends as failed, saying so). `tests/test_demo_isolation.py` calls
every route with the network closed (name lookups and non-loopback connects raise) and `webui.ROOT` replaced by a
raiser.

## Phase 4, release 4e: race configurations as Compare columns (server slice 1)

Code: `rulztrainer/app/subruns.py`. Tests: `tests/test_race_columns.py`.

### Ids

A race configuration's id is `<race canonical>~<name>`, e.g. `history:race-lowdrop-20261129-210000~lr_low`. The page
URL-encodes it like any id (`+` becomes `%2B`). A name is race.py's `NAME_RE` (`[A-Za-z0-9_.+-]{1,40}`). It may not be
only dots, end in a dot, or be a Windows device name (`CON`, `nul.txt`, `COM1` ...).

A name given twice in one race, or two names that differ only in case (`A` and `a`), are dropped (all copies). Plain
run ids never hold `~`, so an id is split on its last `~`, and its parent must be a plain id. The parent part is the
canonical id the Runs list uses (`history:` when a record exists). An id built from a `local:` id resolves too, and
answers the `history:` canonical.

The known names come from the held status's `race.names`, else `race.json`, else the record's `probe_raw.names`, else
the config's `race_configs`. An unknown name, a parent that is not a race, a Fleet or queue parent, or any data the
code cannot read answers 404 `run`.

### The gate

`Resolver.resolve(id)` gives None for a configuration id. Only `resolve(id, allow_subrun=True)` builds one.

`Resolver.refuses(id)` and `Resolver.get(id, allow_subrun)` turn "a real configuration on a route that does not take
one" into **409 `race_config`**, "Not for a race configuration: open the race itself." The routes that take one are
`GET /runs/{id}`, `/status`, `/pictures`, `/config`, `/saved`, `/files/...` and `/kept/...`, plus
`POST /runs/{id}/comfyui`, `GET /compare/scale`, `GET /compare/settings` and `GET /compare/race-parts`.

Every other route refuses one. Routes in runroutes, runactions and actions answer 409: stop, kill, race drop and pick,
rename, trim, report, log, maps, zips, likeness.xlsx, race-configs, to-draft, remove, and queue-again (refused per
id). Routes in other files answer their own 404. The live run topics answer "missing". Slice 2 (below) opens the
Compare tools to configurations; the routes that take one there are listed in "Slice 2: the Compare tools".

### What a configuration shows

- **`GET /runs/{id}`**: the parent's summary with `id` set to the configuration id, `step` set to its own step (null
  when unknown, never the race's), `state` set to its own state, and `race_config` added. All actions are false.
  - The state is mapped from `race_config.state`: alive -> `running`, dropped -> `stopped`, stopped -> `stopped`,
    finished -> `finished`, winner and unknown -> the race's own state. `/status` answers the same `state`; the
    guards still use the race's live state.
- **`/status`**: `canonical` is the configuration id, and `race_config` is
  `{parent, name, key, state, dropped_at, winner, after_race}`.
  - `status` keeps only `stage`, `total`, `done`, `error`, `run_id`, `stage_since` and the resolution fields.
  - Its `step` is the configuration's own step.
  - `probes`, `samples`, `face_scores` and `saved` keep only the configuration's own entries.
  - `clock` is `clock_racers[name]`.
  - It has no `race`, losses, grad norms, step times or lr, and no activity line.
  - `record` is made per request and never written anywhere. Its `id` is the parent's, because the kept folder,
    the status match and the label look it up by id; the configuration's own key is `race_config.key`.
  - `record.label` is `<race label>: <name>`. `probes` and `probe_raw` are this configuration's, with
    `probe_raw.names` set to `[]` and `racer` removed.
  - `record.probe_images` is the configuration's kept pictures. `clock` is its clock. `identity` and `sweeps` are
    empty, and `maps` is dropped.
  - `config_all` holds its settings. Without settings (an old record, or settings that cannot be made), `config`
    keeps only the race's scoring fields (`probe_ema`, `body_score`, the scale spans, curves and face weight), so
    `/compare/scale` rescores it as the race was scored.
  - The record and the settings are made only when a route needs them: `/files` and `/kept` use the attribution
    alone. A failure while making the settings leaves the configuration open with no settings.
- **`/pictures`**: only its pictures, `racer` removed.
- **`/files`**: only the files attributed to it: its pictures under `probes/` and `samples/`, and its top-level
  `.safetensors` files. No log, status, config, maps or race.json.
- **`/kept`**: only the files in its own `probe_images`.
- **`/saved`**: only its LoRA files. `states` is `[]` and every ZIP is null.
- **`/comfyui`**: a row is copied only when every one of its files is attributed to the configuration.
- **`/config`** and **`/compare/settings`**: its settings, made the way `trainer._race_finish` makes the winner's
  `<job>_winner.yaml`. The steps:
  1. Take `race.variant_configs(TrainConfig(record config_all or the held config.yaml))`.
  2. Find its row, then set `race=False`, `race_configs=[]`, `race_warmup_probes=0`, `race_patience_drop=False` and
     `race_drop_lowest=True`.
  3. A config without `race_configs` (an older race) takes the row from the race block's settings text.
  4. Nothing else changes (the experiment fields stay, as in `<job>_winner.yaml`).
  5. A record that keeps only a subset of the config and has no folder gives no settings (`/config` 404).

### Network paths

A record's `job_dir` (or, without one, its job name) is checked by its text before anything is resolved, stat'ed or
read (`runs.network_path`, the 4d rule): on Windows only a drive path (`C:\...`) is looked up, never UNC (`\\host`,
`//host`), device or NT forms (`\\?\`, `\\.\`, `\??\`), rooted (`\x`) or relative text. This holds for plain runs
too (`Resolver.history_index`, `webui.history_job_dir`).

### Attribution

Attribution follows the names trainer.py writes:

- **Pictures** are `<name>_stepNNNNNN_...` while the race runs, and `stepNNNNNN_...` after it.
- **Adapter files** are named `<job>_<name>` plus an optional tail: `_dropped`, `_final`, `_NNNNNN[_rK]` or
  `_best[_face|_body][_<key>]`. After the race they are `<job>`, `<job>_NNNNNN` or `<job>_best...`. An expert file has
  `_high_noise` or `_low_noise` at the end.
- **A file that can be read more than one way belongs to nobody.** Examples: names `a` and `a_000300`; a name `000300`
  next to the run's step 300; a name `dropped` or `final`.

The after-race files and pictures **join the winner** (`after_race: "joined:<name>"`) only when all of these hold in
the persisted race state (status.json `race`, or race.json):

- `winner` is a known name;
- `follow` is present and false;
- `drop_lowest` is true and `patience` is present and the integer 0;
- `alive` is `[winner]`;
- `last` is the winner when given;
- the record, if any, has per-configuration series.

Anything else is `"unattributed"`: a relay, keep-all (no-drop or patience), a race stopped before its decision, a
record whose folder is gone, or an old import. A shared relay best file is nobody's.

### New routes

- **`GET /runs/{id}/race-configs`** answers
  `{"configs": [{"id", "name", "state", "dropped_at", "winner"}], "after_race": "joined:<name>" | "unattributed",
  "note"}`. For a run that is not a race it answers 404 `not_race`. `state` is one of:
  - `winner`;
  - `finished` (a relay's or a no-drop race's configuration that trained all its steps);
  - `dropped` (`dropped_at` is its own step);
  - `alive` (live);
  - `stopped`;
  - `unknown` (no race state kept: a record without its folder).

  `note` is "After the race: not split per configuration" when the after-race data exists but is unattributed.
- **`GET /compare/race-parts?run=<id>`** answers `{"group", "split", "ids", "missing": [{"part", "why": "not
  downloaded"}]}`. The run may be a part, or a configuration of a part. For a run that is not a part of a Fleet split
  it answers 404 `not_split`.
  - In `ids`, a part with two or more configurations gives its configuration ids, and a one-row part gives its plain
    id.
  - Parts are joined on the split id. `rulz_fleet.plan(split=N)` writes `split: {"id": "<job>-<12 hex>", "parts":
    [...]}` on each entry and its pending record. `history.import_fleet_runs` copies it as `fleet_group` and
    `fleet_split`.
  - `VAST_IMPORT_VERSION` is unchanged, so a record imported before this release has no split id. It is joined only
    through its Fleet record (`source.key`), with the Fleet records of the same group that have no split id either.

### Demo

`demo.json` `races` has three entries:

- `lowdrop`: a finished lowest-drop race. `lr_high` is dropped at 100 and `lr_mid` at 200. `lr_low` wins and trains
  on to 400 with the run's own names.
- `relay`: a finished relay. `a_fast` finishes, `b_slow` wins, and there is no after-race data.
- `split`: group `split-race` with two downloaded vast.ai parts. `split-race_hi` is a plain run. `split-race_part2`
  is a race of `lo` (dropped) and `mid` (the winner).

All three come with pictures, probes, clocks and LoRA files in the trainer's names.

### Slice 2: the Compare tools

Tests: `tests/test_race_tools.py`. Each tool below takes a configuration id and uses only what is attributed to the
configuration, both in its listing and again when it runs (a key, file or picture of another configuration, of the
race's unattributed data, or of the after-race data of a configuration that did not join it answers as a file that
is not there). A dropped configuration's `_dropped` file is its own. The joined winner also owns the after-race files.

Routes that take a configuration id: `GET /compare/blind/options`, `POST /compare/blind`, `GET /compare/votes`,
`GET /compare/average/options`, `POST /compare/soup`, `POST /runs/{id}/ema`, `POST /compare/soup-run/check`,
`POST /compare/soup-run`, `POST /compare/score-folders/check`, `POST /compare/score-folders`,
`GET`/`POST /runs/{id}/card`, `GET /runs/{id}/card/files/...`, `POST /runs/{id}/card/upload/plan`,
`POST /runs/{id}/card/upload`, `GET /runs/{id}/card/upload/jobs/{jid}`, `GET /tests/options`, `POST /tests/check` and
`POST /tests`. A bad name (`..`, `CON`, an unknown name) answers 404 `run`, as in slice 1.

- **Blind compare and votes.** A configuration's pairs are made from its own kept pictures.
  - Its vote key, the `run` of `votes.probe_item`, is `<race record id>~<name>` (e.g.
    `race-lowdrop-20261129-210000~lr_low`): a namespace of its own, so the race's old votes (its record id) stay the
    race's and two configurations of one race at one step are two sides.
  - `GET /compare/votes?runs=<configuration id>` lists the votes under that key. A vote row of such a key is named
    `<race label>: <name> step N` (on the classic panel too).
  - No vote is ever pruned for having no record of its own: the only way votes go is `POST /compare/votes/clear`.
- **Average now.** `GET /compare/average/options` lists the configuration's own files and, under `checkpoints`, its
  own step saves (`<job>_<name>_NNNNNN`, plus the run's `<job>_NNNNNN` for the joined winner). Keys are
  `<configuration id>::<file>`. Where the soup goes:
  - All files of ONE configuration: the race's folder as `<job>_<name>_soup_plain.safetensors` (the next free name,
    `-2`, `-3`, ...), with the configuration ids in its provenance. It is then the configuration's own file (its result
    URL is under the configuration id).
  - Files mixing configurations of one race (or a configuration and the race's own files): the race's own soup,
    `<job>_soup_plain[-N].safetensors`, in no column (its URL and `rulztrainer_soup_owner` are the race's). The 202
    answer has `"note": "This soup mixes configurations, so it is in the race's own files, not in a column."`, and the
    finished job's `result.note` is the same text, also first in `result.text`.
  - A configuration's file first with files of other runs: the 4d rule (the first file's run folder: the race's), under
    the race's own name, never a configuration's (`note` says it is in the race's own files). Any other first file:
    the 4d rule as before (`note` null).
  - The race's own `<job>_soup_plain` and `<job>_posthoc_ema_...` files are nobody's.
  - **Names read one way.** In a race's folder an output takes only a name that `subruns.adapter_owner` reads one way,
    as its configuration's (or, for the race's own output, as nobody's): with configurations `a` and `a_soup_plain`,
    `<job>_a_soup_plain` reads as both, so `a`'s soup is `<job>_a_soup_plain-2`.
    - When none of the names (up to `-1000`) reads one way the request answers 409 `refused` with the reason, and
      nothing is written. The same holds for post-hoc EMA names and for the race's own soup and EMA.
- **Post-hoc EMA** (`POST /runs/{configuration id}/ema`) averages only the configuration's step saves, written as
  `<job>_<name>_posthoc_ema_<tag>.safetensors` (the next free name read one way; nothing is replaced). A picked file of
  another configuration answers 409 `refused`; one step save is too few (409).
- **The soup run.** Built from the first file's run's settings (the 4d rule): for a configuration its settings (slice
  1's `/config`: a plain run, race keys off), with the job name `<job>_<name>-soup` unless a name is given when every
  file is that configuration's. When the files are not all the first configuration's (other configurations, the race's
  own files, other runs), the settings are still the first configuration's but the job name is the race's
  `<job>-soup`, and the check answer's `notes` say whose settings are used ("These files are not all <label>'s: the
  soup run uses its settings (the first file's), under the race's name.").
  - Refused with a reason in the answer's `refusal` when any file is a relay race's configuration ("A relay race's
    configuration shares one line of training ..."), or when the configuration's settings cannot be made. The race's
    `config.yaml` is never used for a configuration.
- **A race that is running now.** Its configurations are refused by Average now, post-hoc EMA, the soup run (409
  `state`, as for any running run), the model card (409) and Score sample folders (the row's reason "This run is
  running now."; the start is refused). Test LoRAs is the exception, as it is for an ordinary run: it takes the saved
  files of a run training now (below).
- **Score sample folders.** A configuration's row counts and scores only its own pictures of the race's `probes/`.
  - The spec gets `"racers": {"<row name>": {"racer": "<name>", "names": [every known name], "after": <joined
    winner>}}` (only when a configuration is scored), and the scorer is called with
    `--racer=<row name>=<name>|<names>|<0 or 1>`.
  - The scorer itself keeps the pictures of that name by slice 1's rule (a name read two ways is nobody's) and takes
    the `<name>_` prefix off before it reads the kind and the step.
  - Its settings and references come from the configuration's settings; `refs.from` may be a configuration id.
    References are still looked up only as plain drive paths (`C:\...`) on Windows.
- **The model card.** A configuration's card is `card/_configs/<name>/` in the race's folder (a namespace of its own:
  no name, `images` or `IMAGES` or `README.md` included, can land on the race card's own entries), with a lock of its
  own per (job folder, name); on Windows the name part of the lock ignores case, as the folder does.
  - Its files, pictures, scores (its own `likeness.jsonl` rows) and starting values (the trigger word from its
    settings) are its own. The race's own card never deletes, lists, serves or uploads `card/_configs/` (only its own
    files and `images/`). An upload job of a configuration is found only under its id.
- **Test LoRAs.** A configuration's row offers its own files with keys `cfg:<name>|run:<race record id>::<file>` (on
  an instance `cfg:<name>|job:<job>::<file>`).
  - On this PC its config is its settings, written once per content to
    `<tests folder>/_race_configs/<name>-<hash>.yaml` (presets and the LoRA's layout follow it).
  - The file is written only when a test is checked or started; `GET /tests/options` names it and writes nothing (its
    presets come from the settings in memory).
  - Pick this file labels the race's record for a `<race record id>~<name>` contestant, with the configuration's label
    (`<race label>: <name>`) when the contestant has none.
  - The contestant also gets `scale_dir`, the race's folder: its settings file is not in it, and `loratest` reads the
    likeness scale (`likeness.jsonl`) from `scale_dir` when given, else from the config's folder.
  - On an instance the test reads the race's settings (the job's `config.yaml` there), so a configuration that differs
    from the race in anything a test may read is refused with a reason ("test its files on this PC"): only the race's
    own `race*` keys and the race groups that shape training alone (LR & optimizer, Timesteps & loss, LoRA start, Data
    & augmentation, LoRA Isolation, Self-training, Seed, plus `lora_dropout`; never a field
    `remoterender.RECIPE_FIELDS` names as changing a render: `subruns.test_ignores`) may differ; any other key
    (`int8_backward`, `nvfp4_backward`, `fused_lora`, one added later ...) refuses.
  - The picked file is checked again when a test is checked or started. Its contestant `run_id` is
    `<race record id>~<name>`.
  - A race training now is offered as any run training now is (Test LoRAs has no running check: it takes the saved
    files), and its configuration is found again at the check and the start by the race's record, or by its job folder
    when the race has no record yet (`dir:<job>`).
- **Experiments.** Configuration ids never enter the pooled history or `_experiments.json`: a race tagged as an
  experiment arm is one run of it (`history:<id>`), never its configurations, and a configuration id is no
  experiment name (404).

## Phase 5: Datasets

The Datasets pages of the new UI. Slice 1 is the server: `rulztrainer/app/datasetroutes.py` (the routes),
`rulztrainer/app/datasets.py` (the work: ids, names, locks, plans), `rulztrainer/app/dsjobs.py` (the jobs), over one
hook, `Hooks.datasets`, which `webui.new_ui_hooks` sets to `webui.ds_api()`. The routes answer 503 `unavailable` while
it is None.

Every route needs the session token (401 without it) like the rest of `/api/v1`, and every body is read with
`json_body` (raw JSON, 256 KB cap: 400 `bad_request` for a body that is not JSON, never a 422 that echoes it).

### One path with the classic page

`webui.ds_api(root=None, dispose=None, fetch=None, hf_check=True)` is a namespace of the classic functions, bound to
one datasets folder (`root`, default `webui.DATASETS_ROOT`, looked up on each call): the list (`dataset_list`,
`registered_datasets`, `known_datasets`' stats), create (`create_dataset`), add (`add_picked_dataset_folder`), unlist
(`unregister_dataset`), the delete checks and the delete (`dataset_can_delete`, `dataset_delete_refusal`,
`dataset_delete_info`, `delete_dataset`), the copy (`copy_into_dataset`), the upload pieces (`write_upload_piece`,
`clean_upload_parts`), the caption target and write (`caption_target`, `write_caption`, `JSON_CAPTION_ARCHS`), the
thumbnails (`make_thumbs`), the pairs (`dataset_edit_pairs`), the picture lists (`list_dataset_images`) and the
Hugging Face zips (`hfzip.list_sources`, `add_source`, `set_password`, `remove_source`, `fetch_here`, with `root`
passed explicitly).

`dispose(folder) -> bool` replaces the Recycle Bin move in a test or the demo; `fetch` replaces the zip download;
`hf_check=False` skips add_source's network look-up.

The small classic changes for this: `delete_dataset` takes `dispose`; `copy_into_dataset` takes `progress(i, n)` and
`cancel()` (the classic page passes neither: same as before); `list_dataset_images` takes `exts`; the upload's refusal
while a folder is deleted moved into `webui.dataset_write_guard(folder, inside=None)`, which both the classic upload
and the new UI's writes use.

Review fixes added:

- `write_caption` takes `newline` (the classic tab: None, as before; the new UI: "").
- `dataset_edit_pairs` takes the picture list it would make (`images`).
- `webui._ds_media` lists pictures, clips, recordings and the pictures of a type that is not read in one walk.
- `caption_text.encode_like` writes a text in a caption's own form.
- `write_caption` takes `writer` (the new UI's atomic write of the typed text's UTF-8 bytes; the classic tab passes
  none).
- In `lookfilter`:
  - `shed_frames` (a failed scan's traceback dropped, so its frames do not keep the model alive);
  - `safe_name` (saved names checked before any file call, in `load_scores`);
  - finite scores only (`save_scores` drops NaN);
  - numbered names whose caption names are free (`_move`);
  - caption errors reported and pictures counted as moved once their file moved (`move_out`, `move_back`);
  - Move all back refusing a linked `excluded_by_look` and links inside it;
  - `drop_body`.

### Ids, sources and trust

- A dataset's id is the first 16 hex characters of the sha256 of its normalized absolute path (`os.path.abspath`,
  links and junctions resolved with `os.path.realpath` when it is a plain drive path, then `os.path.normcase`: the
  same id for `C:\X`, `c:/x` and a junction to it on Windows, so they share one lock; a network path is never
  resolved, never opened to make an id).
  - An id holds no path. A route that takes an id works it out again from the list on each request: an id that is not
    in today's list is 404 `dataset` "No such dataset." (also for an id that is not 16 lower-case hex characters).
  - Only the read-only routes (the list, pictures, thumbnails, images, `GET look`, `GET check`, `GET captions/undo`)
    may use the list kept for up to 2 s (while the datasets folder's change time holds); every route that writes or
    starts something (a caption, a bulk change or undo, an upload piece, a move, a mark, a scan, a check, a delete, a
    copy, a download, a forget, an unlist) reads it fresh, so a folder that left the list a moment ago is refused at
    once.
- `source` is `folder` (a folder in the datasets folder), `registry` (added with Add a folder: `.rulz_datasets.json`),
  `hf` (a Hugging Face zip source, downloaded or not) or `draft` (a row of the Train draft that is none of these, for
  example from a loaded config).
  - The first three are `owned`; a `draft` row is read-only: every route that reads its files or changes anything
    answers 409 `not_added` "Add this folder to the list first." (`POST /datasets/add` makes it owned; its id stays
    the same).
- On Windows a draft row whose path does not start with a drive letter (`^[A-Za-z]:[\\/]`: a `\\server\share` path, a
  relative path) is never looked at: no stat, no listing, no link resolution. It is listed with `network: true`,
  `exists: false`, counts null and `note` "Network folder: add it to use it.". Owned network folders are used as the
  classic page uses them.
- An owned dataset whose folder is gone (a zip not downloaded yet) is listed with `exists: false`; its file routes
  answer 404 `missing` "This dataset's folder is not on this PC.".
- A file name inside a dataset (`{name:path}` in a URL, `name` in a body) is relative with `/`, and is refused with 400
  `name` "Not a file name in this dataset." when it is empty, absolute, has a drive, a backslash, an empty, `.` or
  `..` part, a part starting with a dot, a part ending in a space or dot, a Windows device name as any part's stem
  (`CON`, `nul.txt`, `LPT1.x.png`), a NUL, a part `.rulz_cache`, a first part `excluded_by_look` (both compared in
  any case; except where a route says so: none in slice 1), a part with `~` followed by a digit (an 8.3 short name
  such as `EXCLUD~1` could name either: `photo~1.png` is refused too), or when the resolved file is outside the
  dataset's resolved folder (a link or junction out of it).
- A control folder named on a draft row (`control_dir`) is ignored, before anything looks at it, when it is absolute,
  has a drive or a `:`, or starts with a separator (a UNC folder is never opened); the pictures answer then says so in
  `control_note`.

### Locks and what runs on a dataset

The order is always: the classic big lock (`_upload_slots_lock`) for a moment, then the new UI's dict lock, then the
dataset's own write lock; the classic lock is never taken twice.

"What runs on a dataset" (`in_use`) is read outside the write lock: the new UI's own marks (`bulk`, `delete`, `move`,
`marks`, and every running job's kind: `copy`, `hf`, `check`, `look`), its running jobs, a classic copy into the
folder, a classic delete of it and a classic Hugging Face download of it. It is shown in the list as `in_use` ("A
copy", "A Hugging Face download", "Deleting", "A bulk caption change"). A refusal for it is 409 `busy` "<what> is
running on this dataset.".

- A caption save, a bulk apply, an undo and an upload piece are refused while the dataset is deleted or its zip is
  downloaded; they take the write guard (the classic lock checks that the folder is not being deleted and has not
  gone, then the dataset's lock) for one file's write only: a bulk apply or an undo takes it once per caption, under
  its `bulk` mark, so uploads and the list are never held up by a long pass.
- Every caption write of the new UI (a save, a bulk apply, an undo) is atomic: the bytes go to a temporary file in the
  same folder, flushed and synced to disk, which then replaces the caption (`os.replace`; a caption that is a link
  inside the dataset has the file it points to replaced). A write that fails leaves the old caption whole and no
  temporary file.
- A delete is refused while anything runs on the dataset; while it runs (`delete` mark, and the classic mark taken
  under the classic lock) every write above is refused, and nothing recreates the folder.
- A bulk apply or an undo is refused while anything else runs on the dataset; a copy is refused during a delete, a
  download or another copy; a download is refused while anything runs on it, and while the run going on this PC
  trains on it.
- What may run together is one rule (`datasets.clash`): `delete`, `hf`, `move` and `bulk` run alone; two of one kind
  never run together, except two writes of the look marks (the write guard puts them one after the other); a copy and
  a check never run together; a look scan never runs beside a write of the look marks (`marks`, "Saving the look
  marks"), and runs beside a copy or a check.
  - Every start takes its mark first, under one lock (two starts can never both pass), then checks the classic side
    under it: a job's mark is taken before its thread starts and let go when its work ends.
  - A delete, a forget with its folder, a bulk apply, an undo and a move take their mark first, then let the writes
    already under way finish (the write guard taken once), then check everything and compare the plan's token under
    the mark, then act.
  - A write checks the `delete` / `hf` marks again under the write guard, so no write lands after a delete took its
    mark.

### Jobs

A copy and a zip download run as jobs (one running per dataset and kind). A job is
`{"id", "dataset_id", "kind": "copy" | "hf", "state": "running" | "done" | "failed" | "cancelled", "progress": 0..1 |
null, "text", "result"?, "error"?}`; a finished job is answered for 10 minutes. Errors are the classic texts, scrubbed
(no token, no signed address, no password).

- `GET /api/v1/datasets/jobs/{job_id}` -> `{"job"}`; 404 `job`.
- `POST /api/v1/datasets/jobs/{job_id}/cancel` -> `{"job"}` (text "Stopping..."; the work stops at its next file);
  404 `job`. A cancelled copy keeps what it copied (`result.cancelled: true`); a cancelled download changes nothing.

### The list, create, add, unlist

- `GET /api/v1/datasets` -> `{"datasets": [row...], "root"}`. A row: `{"id", "name", "path"` (as the classic list
  writes it: relative to the app folder when inside it, `/`), `"source", "owned", "deletable"` (a `folder` dataset the
  classic check would let go), `"network", "exists", "images", "captions", "videos", "thumbs"` (up to 4 picture names
  spread over the dataset, kept while the folder's stamp holds), `"training"` (ticked in the draft), `"draft_rows"`
  (the indexes in the draft's `datasets` list of the rows the server counts as this dataset: the same match as
  `training`, by the one spelling of the path; `[]` when none; the page unticks by these indexes), `"check"` (the
  saved Check dataset report, `{"warnings", "stale"}` or null), `"hf": {"name", "has_password", "downloaded", "link",
  "save_cache", "cache"} | null, "in_use", "note"}`.
  - The password itself is never in it.
- `POST /api/v1/datasets` `{"name"}` -> `{"id", "datasets"}`: `create_dataset`'s rules; 400 `name` with its reason
  (taken, a device name, bad characters).
- `POST /api/v1/datasets/add` `{"path"}` -> `{"id", "datasets"}`: the same work as `POST /train/datasets` (the
  path gate `dataset`, then `add_picked_dataset_folder`); 400 with the gate's code, or `dataset` with the classic
  reason.
- `POST /api/v1/datasets/{id}/unlist` -> `{"draft_rev", "datasets"}`: a `registry` folder leaves the list (its files
  stay) and is unticked in the draft (`draft_rev` is the draft's new rev, null when it was not ticked); 409
  `not_registered` for any other source, `not_added` for a draft row, `registry` with the classic reason.

### Delete (plan, then apply)

The plan's token covers every file of the folder (its relative name, size and change time in nanoseconds;
`.rulz_cache` left out; a link counts as one entry, never followed): any edit, add or remove after the plan is 409
`changed`.

`POST /api/v1/datasets/{id}/delete` `{"apply": false}` -> the plan
`{"images", "captions", "bytes", "disposal": "recycle" | "permanent", "why", "token"}` (`bytes` counted from the
folder's absolute path, whatever the current folder; `why` says where the folder goes: the Recycle Bin of the machine
running the Trainer, or deleted for good on a network drive, Linux, Docker or vast.ai).

`{"apply": true, "token"}` -> `{"deleted": true, "disposal", "draft_rev", "datasets"}`: deleted with the classic
delete, unticked in the draft.

Refusals: 409 `refused` (not a `folder` dataset: a registry folder only leaves the list, a zip has Forget; or the
classic refusal: a run, a waiting run, a Fleet run or a queued run whose settings cannot be read uses it), 409 `busy`,
409 `changed` (the folder's files changed since the plan: plan again), 404 `dataset` / `missing`, 500 `delete` (some
files may be gone).

### Copy from a folder

`POST /api/v1/datasets/{id}/copy-from` `{"path"}` -> `{"job"}`: `copy_into_dataset` from a folder on the machine
running the Trainer (pictures, videos, their captions and ignored areas; control pictures for an edit dataset). The
masks of a dataset that lies in a sub-folder of it are put into this dataset's own `ignore_masks`. The result is
`{"copied", "kept"` (already there, left alone), `"skipped"` (not pictures), `"control_copied"?, "cancelled"?}`.

The classic refusals (the dataset itself or a folder inside it, not a folder) come back as the job's `error`. 400
`bad_request`, 409 `busy` / `not_added`.

### Pictures, thumbnails, full-size pictures

- `GET /api/v1/datasets/{id}/pictures?offset=0&limit=24&q=&show=all` (limit 1 to 96; 400 `bad_request` otherwise) ->
  `{"total", "matching", "offset", "pictures": [{"flags", "moved"?, "name", "bytes", "caption": {"file", "kind": "txt" | "json", "text", "stamp"}, "refs":
  {"face", "body"}, "look": {...} | null, "ignored": 0..1 | null, "ignored_problem"?}], "pairs": {"control_dir", "missing", "duplicates"} | null, "videos",
  "json_captions", "family", "control_note"?, "left_out"?}`.
  - `left_out`: a sentence with the count per type and a few names of the pictures of a type that is not read (.heic,
    .tif ...), from `pictures.left_out_note`; absent when there are none. The dataset page shows it as a warning.
  - A `.jfif` or `.jpe` beside a picture of the same name and another type is that picture's original
    (`pictures.originals`): it is not in `pictures`, not in `total` and not in `left_out`.
  - A caption that is a link out of the dataset (its resolved file is elsewhere) or cannot be read (locked, no right)
    is not read: that picture's `caption` has `"error"` (a sentence), `text` "" and `stamp` "none"; the rest of the
    page answers as usual.
  - `caption.file` is the caption file a save writes today: `.json` first for the draft's JSON-caption families
    (`fibo2`, `ideogram4`, `ideogram46`), else `.txt`.
  - `stamp` is the first 16 hex characters of the sha256 of the caption file's bytes, or `"none"` when there is none.
    `refs` says whether the picture is one of the draft's face or body likeness references.
  - `look` is `{"score", "marked", "baseline"}` from the saved look scan and marks (slice 2), or null. A first page
    (offset 0) also cleans upload parts left over 6 hours, as the classic tab does.
- The filter covers the whole list before the page is cut. `q`: pictures whose caption text holds it, any case.
  `show`: `all`, `no_caption` (no caption file, or only blank text), `flagged` (in a finding of the saved check report,
  near-identical groups included) or `moved` (the pictures in `excluded_by_look`); anything else is 400 `bad_request`.
  With both, a picture must pass both. `total` stays the dataset's picture count, `matching` is how many pass (the pages
  are of these). `flags` are the finding kinds of the picture (`near_duplicate` for a group), `[]` with no report.
  With `show=moved` each picture has `"moved": true` and `name` is its path inside `excluded_by_look`.
- `GET /api/v1/datasets/{id}/thumb/{name}` -> a JPEG thumbnail (`make_thumbs`, kept in the dataset's
  `.rulz_cache/thumbs`). `GET /api/v1/datasets/{id}/image/{name}` -> the picture. Both: `nosniff`, ETag / 304 as the
  other file routes; 400 `name`, 404 `name` (no such picture, not a picture type). With `?moved=1` the name is inside
  `excluded_by_look` (a set aside picture); without it a name in that folder stays 400. No write route takes one.

### Caption save

`PUT /api/v1/datasets/{id}/caption/{name}` `{"text", "stamp", "file", "force"?}` -> `{"stamp", "warning"?}` (the new
stamp, of the bytes written: the text is written as UTF-8 exactly as sent, line ends untranslated, so a typed `\r\n`
is written once; the classic tab's save is unchanged; `warning` when the JSON caption saved is not valid JSON, as the
classic editor warns). Refusals:
- 400 `name`: the caption file is a link out of the dataset (never written).
- 409 `unreadable`: the caption on disk cannot be read now (locked, no right): it is not overwritten.
- 409 `changed` `{"error", "message", "theirs", "stamp"}`: the caption on disk is not the one the page read (`stamp`
  differs; `"none"` and a caption made meanwhile differ too). `force: true` writes over it.
- 409 `target` "The caption file for this picture changed. Reload the dataset.": `file` is not today's target (a
  `.json` appeared, or the draft's family changed between `.txt` and `.json`). `force` does not pass it.
- 409 `busy`, `not_added`; 400 `bad_request` (extra keys, wrong types), `name`; 404 `name`, `missing`; 500 `write`.

### Ignored areas (painting over parts of a photo)

`rulztrainer/ignoremask.py`. A painted part of a photo adds nothing to the training loss; the photo is never changed.
- The file: `<dataset>/ignore_masks/<the picture's path in the dataset, with its ending>.mask`, for example
  `ignore_masks/sub/a.png.mask`. It is a 1-bit PNG, white trains and black is ignored, exactly as large as the photo
  seen upright (after its EXIF turn). Its PNG text holds the photo's file size, width and height: a mask of another
  version of the photo is not used. The ending keeps masks out of every list of pictures. At most 8 MiB.
- `GET /api/v1/datasets/{id}/mask/{name}` -> `{"width", "height", "photo", "stamp", "png", "ignored", "problem"?}`.
  `width` and `height` are the upright photo's: the size to paint at. `png` is the mask in base64, null when there is
  none. `ignored` is the share painted over (0..1), or null. `stamp` as a caption's (`"none"` without a file). `photo`
  tells which version of the photo this is about (opaque). `problem` (a sentence) comes with a mask that is not used:
  the photo was changed since, or the file is broken; `png` is then null and saving with the `stamp` replaces it.
- `PUT /api/v1/datasets/{id}/mask/{name}?stamp=<the one read>&photo=<the one read>` with a PNG as the raw body ->
  `{"stamp", "ignored"}`. Any kind of PNG of exactly `width` x `height` is taken: a pixel darker than half grey is
  ignored, a see-through one trains. A PNG with nothing painted removes the file (`stamp` `"none"`, `ignored` null).
- `DELETE /api/v1/datasets/{id}/mask/{name}?stamp=<the one read>&photo=<the one read>` -> the same answer; the file is
  removed, and `ignore_masks` with it when it is empty.
- Refusals: 409 `changed` with the new `stamp` (the mask on disk is not the one read; there is no `force`: read it
  again), 409 `picture` (another photo is there than the one `photo` names: read it again), 409 `unreadable`, 409
  `busy`, `not_added`; 400 `mask` (not a PNG, another size, more than fits), `name` (also when `ignore_masks` is a
  link out of the dataset), `bad_request` (no `stamp` or `photo`); 404 `name`, `dataset`, `missing`; 408 `partial`;
  413 `too_large`; 500 `write`. Both write routes need the page token. A picture in `excluded_by_look` has no editor
  (400 `name`).
- The pictures route gives each picture's `ignored` (set aside ones too), and `ignored_problem` with a mask that is not
  used.
- Setting aside and bringing back take the mask along, under the name the picture gets; a mask that cannot follow is
  treated as a caption that cannot. An upload named `<picture>.mask` goes into `ignore_masks` (so for a picture at the
  top of the dataset); more than 8 MiB, or not a picture's name, is 400 `upload`.
- In a run a mask follows its photo through crops, mirroring, every training size and `background_kept`, in the
  trainer and in a parallel race. The region watch and the region sweeps leave the ignored cells out. The identity
  loss, the element boost and the Isolation pairs leave a masked photo out, and the run's log says so. A photo that is
  painted over completely is left out of the run. Masks of video clips, edit pictures and regularisation pictures are
  not used, and the log says that too. Masks belong to the dataset folder itself: a run on a sub-folder does not see
  the parent's.

### Bulk caption change and undo

`POST /api/v1/datasets/{id}/captions/bulk` `{"find", "replace", "match_case", "whole_word", "trigger", "where": "start"
| "end", "apply"?, "token"?}`. Find and replace is literal text (never a pattern; `\1` stays `\1`); whole word means no
letter, digit or `_` either side. A trigger word is added (", " joined) where it is not already a whole word, in any
case. Only `.txt` captions change: a picture whose caption target is `.json` is counted in `json_skipped`, one without a
caption in `no_caption`.
- Each caption keeps its own form: its byte-order mark and encoding (UTF-8, UTF-8 with a mark, UTF-16 / UTF-32 with
  a mark, Windows-1252) and its line ends, byte for byte except the change. A caption that is a link out of the
  dataset, cannot be read, does not read back to the same bytes (a byte Windows-1252 has no character for) or cannot
  hold the new text in its encoding is left alone and counted in `unreadable`.
- Preview (`apply` false or left out) -> `{"count", "changes": [{"name", "before", "after"}]` (the first 20), `"json_skipped",
  "no_caption", "unreadable", "token", "note"?}` (`note` when the draft's row for this dataset already adds that trigger word at
  training time).
- Apply (`apply: true, "token"`) ->
  `{"count", "undo": {"available", "count"}, "skipped"?: [file...], "failed"?: [file...]}` (`failed`: a caption whose
  write failed, left as it was; the pass goes on); 409 `changed` when the preview's token no longer matches (another
  caption changed meanwhile: preview again).
  - A caption another program changes during the pass (its stamp is checked again just before its write) is left alone
    and named in `skipped`.
  - The undo copy (every caption's bytes before, base64, and the stamp each will have after) is written before the
    first caption, under the `bulk` mark: when it cannot be written the apply is 500 `undo` and no caption changes; it
    never makes the dataset folder again (a deleted dataset stays deleted).
  - A new apply replaces the last undo. The captions written before a failure (a classic delete that starts meanwhile:
    409 `busy`) are kept and can be undone. 400 `empty` (nothing to find and no trigger), `bad_request`; 409 `busy`,
    `not_added`.
- `GET /api/v1/datasets/{id}/captions/undo` -> `{"available", "count", "time"}`.
  - `POST` -> `{"restored", "skipped": [file...], "failed"?: [file...]}`: each caption the last apply wrote goes back
    to its exact bytes, except a file changed since (its stamp is no longer the one the apply wrote): it is left as it
    is and named in `skipped`.
  - The undo snapshot (`.rulz_cache/caption_undo.json` in the dataset) is then removed, unless a restore failed
    (`failed`: the write failed, the caption is as it was): then the snapshot is kept with only those files, for
    another undo; 409 `no_undo` when there is none.

### Upload in pieces

`PUT /api/v1/datasets/{id}/upload?name=&offset=&total=&uid=` with the piece as the raw body (up to 16 MiB: 413
`too_large`; a piece that did not arrive whole: 408 `partial`) -> `{"done", "have"}`, and `"replaced"` when done (a
file of that name was there before this upload's first piece; decided at offset 0 and kept by the server for that
upload id, so a file made meanwhile by something else does not count).

The classic `write_upload_piece` writes it: the name only (a folder in it is dropped), picture, video and caption
types only (400 `upload` with the classic reason), into a hidden part file renamed into place when the last piece
arrives.

Refusals: 409 `offset` `{"error", "message", "have"}` when the piece does not continue the part file (the page resends
from `have`); 400 `name` for a Windows device name; 400 `upload`; 409 `busy` (being deleted, its zip downloading),
`not_added`; 500 `write` `{"error", "message", "fatal"}` (`fatal`: a lasting error such as a full disk; the page
stops). A query that is not a number is 422 `bad_request` without the value.

Deviation from the plan: `uid` (6 to 40 letters and digits, optional) is the page's own id for the file; without it
the server derives one from the dataset, the name, `total` and the size and change time of the file being replaced, so
the same file sent again after it finished is a new upload; a last piece sent again after the upload finished answers
409 `offset` with `have: 0` (the page starts that file again). The no-`uid` id stays as it is: the page always sends a
`uid`.

### Hugging Face zips (the password never leaves the request)

A zip password is only ever in a request body. It is not in any answer (body or header), job record, log line, error
or 422 (a validation error under `/api/v1` answers `{"error": "bad_request", "message": "<where>: <what>"}` without
the input), and is kept only in the classic password file (`hfzip.PASSWORDS`). An error text from a hook that quotes
it answers `<password>` in its place.

Off the local viewer (a proxied or remote page), every answer of these routes adds `remote_note`
(`webui.HF_REMOTE_PAGE_NOTE`) to its successful answers (an error answer is the plain `{"error", "message"}`).

- `GET /api/v1/datasets/hf` -> `{"sources": [{"name", "id", "path", "link", "repo_id", "file", "size",
  "has_password", "here", "changed_here", "downloaded", "save_cache", "cache"}]}`. `"save_cache"` is the source's
  "Save cache for reuse" switch (docs/vast-send-contract.md section 13); `"cache"` is `{"size"` (bytes), `"commit"`,
  `"saved"` (unix time or null)`}` for the cache saved next to its zip on Hugging Face, or null when none.
- `POST /api/v1/datasets/hf` `{"rows": [{"link", "name", "password"}] (1 to 50), "download"?}` -> `{"added": [{"name",
  "id"}], "failed": [{"row", "name", "message"}], "jobs": [job...], "datasets"}`: each row with `add_source`'s rules
  (a row that fails does not stop the others); with `download: true` each added zip starts its download job.
- `POST /api/v1/datasets/hf/{name}/download` `{"apply": false}` -> `{"name", "id", "changed", "message", "token"}`
  (`changed`: files changed here since it was unzipped; downloading replaces them).
  - `{"apply": true, "token"}` -> `{"job"}`; 409 `changed` (a stale token: it covers the files of the folder as the
    delete's does, so any edit after the plan; it is worked out again and compared under the download's `hf` mark,
    after the writes already under way have finished (none to wait for when the zip was never unzipped), so an edit
    just before the start is caught and no file is touched), 409 `busy` (anything runs on it, or the run going on this
    PC trains on it), 404 `hf`.
  - A download that meets files changed here after the plan fails with the classic "kept" text.
- `PUT /api/v1/datasets/hf/{name}/save_cache` `{"on": true | false}` -> `{"name", "save_cache", "cache"}` (off keeps a
  cache already saved: it is still put back on the next Send); 404 `hf`, 400 `bad_request`.
- `PUT /api/v1/datasets/hf/{name}/password` `{"password"}` (empty removes it) -> `{"name", "has_password"}`; 404 `hf`,
  400 `hf` (scrubbed reason), 400 `bad_request`.
- `POST /api/v1/datasets/hf/{name}/forget` `{"delete_folder"?, "apply": false}` ->
  `{"name", "id", "folder", "can_delete_folder", "images", "captions", "message", "token"}`;
  `{"apply": true, "token", "delete_folder"?}` -> `{"name", "deleted_folder", "draft_rev", "datasets"}` (unticked in
  the draft when its folder went).
  - Only a folder this zip unzipped can go with it (400 `bad_request`); 409 `changed`, `busy`, `hf`.
  - The plan also says `"disposal": "permanent"` (a forgotten zip's folder is deleted for good, never to the Recycle
    Bin), `"bytes"` (the folder's) and `"warning"` (a sentence) when its folder has files changed here since it was
    unzipped; with `delete_folder` its token covers the folder's files (as the delete's).
- `POST /api/v1/datasets/hf` with `download: true` runs the same checks as Download here before each job (the run
  going on this PC trains on it, anything runs on it); a refused one is a `failed` row with the reason.

### The demo

`scripts/demo_datasets.py` (called from `demo_runs.build` and `make_hooks`): three small made-up datasets in
`DIR/datasets` (`demo-anna` with captions, `demo-pairs` with a near-duplicate pair, a JSON caption and four more
photos, the outside folder `DIR/elsewhere/street` added to the list) and one zip source `demo-zip` never downloaded.

`h.datasets` is bound to `DIR/datasets`; `hfzip.DATASETS_ROOT`, `PASSWORDS` (`DIR/home/zip_passwords.json`) and
`OPENER` (a raiser: no network) are patched; a download is a fake that unpacks two made-up pictures; a delete removes
the folder inside DIR (never the Recycle Bin); Fleet records are not read.

The demo's waiting runs have settings the classic check cannot read, so a delete is refused until the demo queue is
emptied, as on the classic page. `tests/test_demo_datasets.py` calls the routes and checks the real datasets folder
and the real zip password file are untouched.

### Slice 2: Check dataset, near-identical photos, the look filter

`rulztrainer/app/dsscan.py` (the work) over the same service, routes in `datasetroutes.py`. The rules are the classic
ones: `rulztrainer.datacheck` for the check and its saved report (`<dataset>/.rulz_cache/check.json`),
`rulztrainer.lookfilter` for the scores (`look_scores.json`, `look_scores_body.json` in the dataset), the fence,
suggest and the moves.

The models come through `Hooks.datasets`: `check_run(folder, control_dir, resolutions, progress, cancel)` (default
`webui.run_dataset_check` on the CPU, the control folder left out as the classic check does),
`check_load(folder, control_dir)` (`webui.load_dataset_check`), `look_face_embedder(progress)` (the trainer's face
model, CPU), `look_body_embedder(device, progress)` and `gpu_claim(device)` / `gpu_release(token)`
(`webui.look_gpu_claim` / `look_gpu_release`).

Tests and the demo hand in fakes: nothing loads a model or touches a GPU there. Every route resolves the id again
(draft-only rows: 409 `not_added`) and checks every name (400 `name`). A job start answers `{"job": <job>}` as in
slice 1 (the page reads `job.id`).

**The GPU of a Body scan.** `webui.look_gpu_claim(device)` is the classic Score and export claim: on a `cuda` device
`sf_claim` (the start lock, `sf_refusal`, then `scoreruns.claim`), nothing on the CPU. While a scan holds it,
training's Start checks, the queue, the LoRA tester and intruder reduction see the GPU held.

The classic Dataset tab's look Body scan now takes the same claim and lets it go in a `finally` (it says "Look scan
failed: Not started: ..." when refused).

- `POST /api/v1/datasets/{id}/check` (no body, or `{}`) -> `{"job"}` (kind `check`, CPU). The resolutions are the
  draft's Training resolutions (`[1.0]` when none can be read, as the classic check). Cancel stops it between pictures;
  what it read stays cached for the next check (the job ends `cancelled`). Refused (409 `busy`) while the dataset is
  deleted, downloaded, copied into or moved, or another check runs.
- `GET /api/v1/datasets/{id}/check` -> `{"report": <the saved report> | null, "stale", "findings": [{"kind", "text",
  "pictures": [names]}], "resolutions": {"buckets", "sizes", "target_mp", "upscaled"} | null, "near_dups":
  [{"pictures": [names], "score"}]}`.
  - `findings` kinds: `no_face`, `ambiguous`, `too_small`, `cut_off`, `upscaled`, `unreadable` (each naming its
    pictures), then each of the classic warning sentences as `warning` (no pictures). The report's `shared_captions`
    is the sentence about pictures that share one caption file (`a.jpg` and `a.png`; "" for none), which is one of them.
  - `buckets` is the number of aspect buckets, `sizes` `{"<w>x<h>": count}` at the largest resolution. A picture moved
    out since the check is left out of the lists and groups; `stale` says the pictures changed since.
- `POST /api/v1/datasets/{id}/near-dups/move` `{"groups": [{"keep", "others": [names]}], "apply": false}` -> the plan
  `{"count", "images", "captions", "bytes", "text", "names", "token"}`; `{"groups", "apply": true, "token"}` ->
  `{"moved": [names], "errors", "draft_rev", "datasets"}`: the others move to `excluded_by_look/` with their captions
  (`lookfilter.move_out`), and their Face / Body references leave the draft (its own apply: `draft_rev`).
  - Refusals: 400 `bad_request` (the kept picture among the others, a picture kept in one group and moved in another,
    a bad shape), 400 `name`, 400 `empty`, 409 `changed` (not a group of the saved check; "The pictures changed since
    the check: run it again." when any named picture's size or change time is not the one the saved report holds; or
    the plan's token, which covers the groups and the kept pictures too, no longer matches), 409 `busy` (anything runs
    on the dataset), 409 `refused` (see `excluded_by_look` below).
- `GET /api/v1/datasets/{id}/look?mode=face|body` -> `{"mode": "face" | "body" | null, "scores": {name: number |
  null}, "marks": [names], "baselines": [names], "median", "cutoff", "device", "excluded", "suggested"?}`.
  - Without `mode`: the kind last scanned or marked, else the one with a saved scan (face first). `device` is `cpu`
    for faces, the draft's Body score device for bodies.
  - A picture replaced since its score scores null; `suggested` is `lookfilter.suggest` (under the fence: 4 scored
    pictures at least, median - 1.5 x IQR, floor 0.25 for faces; never a baseline).
  - `baselines` leaves out pictures no longer there (set aside, deleted); the saved scan keeps them, so they are
    answered again once they are back.
  - The pictures route fills each picture's `look` `{"score", "marked", "baseline"}` from the same kind.
- `POST /api/v1/datasets/{id}/look/scan` `{"mode": "face" | "body", "baselines": [names]}` -> `{"job"}` (kind `look`).
  - Faces on the CPU; bodies on the draft's Body score device, claimed as above when it is asked for: 409 `gpu_busy`
    with the classic refusal text while training, a LoRA test, intruder reduction or a scoring holds it.
  - The claim is let go when the job ends, however it ends. Cancel stops between pictures and saves nothing. The
    scores are saved as the classic scan saves them, and the kind's marks are cleared.
  - 400 `bad_request`, 400 `baselines` (none), 404 `name` (a baseline that is not a picture), 409 `busy` (deleted,
    downloaded, moved, or another scan runs). A baseline without a face fails the job with the classic text.
- `PUT /api/v1/datasets/{id}/look/marks` `{"marked": [names], "mode"?}` -> `{"mode", "marks"}`.
  - The marks are kept in `<dataset>/.rulz_cache/look_marks.json` (per kind).
  - Only pictures (the gallery's image types) can be marked: 400 `name` for another file, 404 `name` for a picture
    that is not there; 409 `busy` while a move or a look scan runs on the dataset (or another marks write, a delete, a
    download or a bulk change).
  - The write takes the `marks` mark under the lock every job and move takes theirs under, so a scan or a move cannot
    start between the check and the write.
- `POST /api/v1/datasets/{id}/look/suggest` (no body, `{}` or `{"mode"}`) -> `{"mode", "marks", "cutoff", "note"?}`:
  the marks become the suggestion (the page reads `GET look` again). 409 `no_scan` before any scan; 409 `busy` while
  a move or a look scan runs on the dataset (as `PUT look/marks`, under the same mark; the scan is read under it).
- `POST /api/v1/datasets/{id}/look/move-out` `{"apply": false, "mode"?}` -> the plan (as near-dups; its `text` names
  the kind: "3 picture(s) marked in the Face scan move to ..."); `{"apply": true, "token", "mode"?}` ->
  `{"moved", "errors", "draft_rev", "datasets"}`: the pictures marked in that kind (default: the kind `GET look`
  shows; the page always sends `mode`) move out, their references leave the draft, their marks are cleared.
  - Only picture files are ever moved. 400 `empty` (nothing marked), 400 `bad_request` (a `mode` that is not `face` /
    `body`), 409 `changed` (the token covers the kind too), 409 `busy`, 409 `refused`.
- `POST /api/v1/datasets/{id}/look/move-back` `{}` (or no body) -> `{"moved": [names], "kept": [names], "errors",
  "excluded", "root", "datasets"}`: everything in `excluded_by_look/` goes back where it was (`lookfilter.move_back`;
  a name taken since gets a numbered name beside it: `blue_2.png`); `kept` is what is still in `excluded_by_look/`.
  409 `busy`, 409 `refused`.

**`excluded_by_look`, partial moves, saved files (review fixes).**
- `excluded_by_look` must be a real folder of the dataset (or not there yet): when it is a link, a junction, a file or
  a folder whose resolved place is outside the dataset, every move (near-dups, move out, move back) is 409 `refused`
  "excluded_by_look in this dataset is a link or not a folder of the dataset: nothing is moved. Fix it on disk
  first.", plan and apply.
  - Move all back takes only files whose resolved place is inside it (a link inside it is left and named in `errors`).
- A numbered name (`a_2.png`) is picked so that the picture and every caption name under its stem (`.txt`, `.json`)
  are free: a picture moved in or back never reads a caption that was there before.
  - A caption that cannot follow its picture is named in `errors`, never skipped silently; a picture whose file moved
    counts as moved even then.
  - A pass that stops half-way (a write refused: 409 `busy`) still takes the references of what it moved out of the
    draft and clears their marks.
- `GET look?mode=` is read-only: it writes nothing (no marks, no mode). `median`, `cutoff` and `suggested` come from
  one fence over the scores answered (a stale score is null and left out), so every suggested picture is under the
  `cutoff` answered.
- The saved look and check files are not trusted: every name in them passes a pure-string check (no drive, no UNC, no
  leading separator, no `..`, no dot part, no `:`, no backslash) before any file call, and is dropped otherwise; wrong
  types are ignored (every structure of a check report, `duplicates.groups` and each group's `files` and `pairs`
  included, is checked by type before it is looped over: a wrong shape is left out, never a 500; a near-identical
  score that is not a finite number is 0, and NaN or an infinity anywhere in the report answered is null); scores,
  median and cutoff are finite numbers or null (NaN is never written).
  - `unreadable` and `resolutions.upscaled` leave out pictures no longer there, as the other findings.
- A scan stops on Cancel between pictures, after the last picture (nothing saved, the job ends `cancelled`) and as
  soon as the model has loaded.
  - After a Body scan on a GPU (here and on the classic tab), the body model is dropped and its memory given back
    (`lookfilter.drop_body`, through the hook `look_body_drop(device)`) before the claim is let go: a free claim is a
    free GPU.
  - The scan lets go of every reference to the model first (its embedder and the job's locals; on a failure the
    error's traceback too, `lookfilter.shed_frames`), then `drop_body` collects and empties the CUDA cache, then the
    claim goes.

**Setting single pictures aside** (`dsscan.pictures_move_out` / `pictures_move_back`).
- `POST /api/v1/datasets/{id}/pictures/move-out` `{"names": [names], "apply": false}` -> the plan (as near-dups);
  `{"names", "apply": true, "token"}` -> `{"moved": [names], "places": {name: path inside excluded_by_look}, "errors",
  "draft_rev", "datasets"}`. Only pictures of the dataset's own list: 400 `name`, 404 `name`, 409 `refused` (a link),
  409 `changed` (the token), 409 `busy`, 409 `not_added`. Their references leave the draft and their look marks are
  cleared. Its `.jfif` or `.jpe` original moves with it, uncounted, both ways. A picture whose caption, ignored areas
  or original cannot follow is moved back and reported in `errors`, so a pair is never split.
- `POST /api/v1/datasets/{id}/pictures/move-back` `{"names": [paths inside excluded_by_look]}` -> `{"moved":
  [restored names], "errors", "gone": [names asked that were not set aside any more], "excluded", "datasets"}`. The
  others still come back; 404 `name` only when none of the names is set aside. 400 `bad_request` / `name`, 409 `busy`,
  `refused`. Nothing is overwritten: a name taken meanwhile gets a numbered one. References are not ticked again.
- A picture that had to be numbered inside `excluded_by_look` has its own name kept in
  `<dataset>/.rulz_cache/set_aside.json` (`{"from": {place: original}}`), so bringing it back (here or Move all back)
  restores that name when it is free. The file is not trusted: an entry that is not the numbered form of the original,
  in the same folder, is ignored.
- A caption shared with another picture, clip or recording of the same stem is copied, not moved.

`GET /api/v1/datasets/{id}/check` also answers `"captions": {"limit", "repeated": [{"text", "pictures"}],
"too_long": [{"name", "tokens"}], "common": [{"word", "count", "of", "pictures"}]}` (`rulztrainer/captioncheck.py`).
It is worked out from the caption files at every read, with or without a saved report, and is not stored in
`check.json` (its version stays). `limit` is how many tokens of a caption the draft's model reads (null when the model
is not known); token counts are estimates. JSON captions are only compared for repeats. `common` needs at least 10
captions and lists words in 90% or more, without the trigger word, class words and everyday words.

The pictures route's `flags` come from the saved report alone and are kept until `check.json` changes: they do not
work out whether the report is stale, which stats the whole dataset.

Moves take the `move` mark (refused while anything runs on the dataset); a move out takes the write guard per picture,
Move all back one guard for the classic `move_back` (a few file renames). The page sends single-picture moves one after
another, so a second click never answers 409 `busy`.

The demo (`scripts/demo_datasets.py`): the check's copy detector is `DemoChecker` (pixels; its face and pose models
are refused, which the report says), the look embedders are `demo_embed` (mean colour) and the Body scan claim is a
no-op. `seed()` saves a check of `demo-pairs` (one near-identical group, 7 pictures) and a face scan of `demo-anna`.

## Phase 7: Help and the keys on Settings (server)

Routes in `rulztrainer/app/helproutes.py` (help) and `rulztrainer/app/keyroutes.py` (keys), registered by `api.mount`
before the catch-all. The classic `webui.HELP` is untouched; the new help is new files only.

### The help content

- `rulztrainer/app/help/topics/<id>.md`: one file per topic; the file name is its id (`[a-z0-9][a-z0-9-]{0,63}`).
  - It starts with front matter between two `---` lines (YAML): `id`, `title`, `group` (one of Getting started, Train,
    Models, Datasets, Runs, Compare, vast.ai, Reference), `families` (`all` or a list of family names), `settings`
    (setting keys it explains), `replaces` (the classic manual headings it covers: a `##` heading's text as written,
    the FIBO subsection as `FIBO 2.0 (Bria) / Edit training (since 4.22.0)`), `dropped` (a list of `{item, reason}`:
    what of a replaced section is left out on purpose), `summary` (two or three lines), and optionally `order` (a
    whole number; topics sort by group, order, title). Then the body.
- `rulztrainer/app/help/settings.json`: `{key: {"long": markdown, "topics": [topic ids]}}` for every schema setting.
- The Markdown is restricted: no HTML (a `<placeholder>` inside a code span or block is fine), no images; links are
  `[text](topic:<id>)`, `[text](setting:<key>)` or one of the two addresses the classic manual has
  (`https://cloud.vast.ai/manage-keys/`, `https://github.com/Lightricks/LTX-2/blob/main/LICENSE-2_x`); nothing
  token-like (`hf_...`, 32 or more hex digits, a long mixed-case run of letters and digits).
- Rules that keep prose free: `<` followed by a space (`rank < min(in, out)`) is not HTML; the loss test matches whole
  items (`5 GB` is not found in `15 GB`, `60 s` not in `60 steps`).
- Loading: a topic file that holds token-like text (scanned first, before anything is parsed or printed), does not
  parse, breaks the restricted Markdown, or whose id is not its file name is left out, and so is a `settings.json`
  entry that holds token-like text or breaks the Markdown.
  - Reference-style link definitions (`[name]: target`) and any link scheme other than `topic:`, `setting:` and the
    two allowed addresses are refused.
  - The reason is printed as `[help] ...`, naming the file, the field or the line, never a value found there. The
    content is read again when a file under `help/` changes.
- Checks (`tests/test_help_content.py`): the format always; the coverage (every classic heading in some `replaces`,
  every schema key with a `long` and existing `topics`, and the loss test: every backticked name, number with a unit
  and address of a replaced classic section appears in the topics replacing it or in their `dropped`) skips with a is
  enforced (`STRICT_DEFAULT = True`; `RULZ_HELP_STRICT=1` does the same).
  - `scripts/help_sources.py OUT` writes the writers' source packs (per classic section and per setting).
- Shipping: the Trainer ships as source (the `app/rulz-trainer` branch, a subtree split of `apps/RulzTrainer`, fetched
  as GitHub's zipball; a rental fetches the same branch, and `rulz_remote`'s code sync takes what git lists under
  `rulztrainer/`), so the files ship because git tracks them; a test checks every one is tracked and none is ignored or
  export-ignored.
- `Hooks.help_dir` replaces the folder (tests); `None` is `rulztrainer/app/help`.

### Help routes (read-only, any device)

- `GET /api/v1/help/topics` → `{"groups": [...], "topics": [{"id", "title", "group", "families", "summary"}]}`, in group
  order (`families` null for a topic of every family, else a list); with an `ETag` (304 on `If-None-Match`).
- `GET /api/v1/help/topics/{id}` → `{"id", "title", "group", "families", "summary", "settings", "markdown"}`; 404
  `help` for an unknown or malformed id (an id is looked up among the loaded topics, never joined to a path).
- `GET /api/v1/help/settings/{key}` → `{"key", "long", "topics": [topic ids]}` (only topics that exist); 404 `help`
  when the setting has no long text.
- `GET /api/v1/help/index` → `{"rev", "topics": [{"id", "title", "group", "families", "summary", "headings", "words"}]}`
  for search (`words`: one text, the topic's lower-case words, unique, space-separated, nothing token-like); with an
  `ETag`. Settings are searched
  on the page from `GET /api/v1/schema`.

### Keys (Settings page)

Three stores in `Hooks.key_stores` (`{"hf", "civitai", "vast"}`, each with `status()`, `save(value)`, `clear()`;
`rulztrainer/app/keystores.py`): webui gives the real ones, tests and the demo their own. None of them contacts the
network, touches git's credentials, or returns, logs or raises a value. While SaladCloud is switched on there is a fourth
one, `salad` (`SALAD_API_KEY`, then `~/.rulz_salad/api_key`): it cannot be removed (409 `open`) while a machine there still
needs the app. Without it, no answer below names it.

| Key | Status read from (first found wins) | Save writes | Remove |
|---|---|---|---|
| `hf` | `HF_TOKEN`, `HUGGING_FACE_HUB_TOKEN`, then huggingface_hub's token file (`huggingface_hub.constants.HF_TOKEN_PATH`, normally `~/.cache/huggingface/token`) | that file, the token alone (what `login()` leaves, without its online `whoami` check or git credential); not checked online | deletes that file (its other saved logins, `stored_tokens`, are left) |
| `civitai` | `CIVITAI_TOKEN`, then `~/.rulztrainer/civitai_token.json` (modellink) | through `webui.save_civitai_token_action` (its format check) | through `webui.clear_civitai_token_action` |
| `vast` | `VAST_API_KEY`, `~/.config/vastai/vast_api_key`, `~/.vast_api_key` (rulz_market's order; `XDG_CONFIG_HOME` is ignored on purpose, as rulz_market and the other RulZ apps ignore it) | `~/.config/vastai/vast_api_key` (as `vastai set api-key`) | deletes that file; says when `~/.vast_api_key` still holds one; the other RulZ apps and the CLI lose it too |

- `GET /api/v1/settings/keys` (any device) → `{"keys": {"hf" | "civitai" | "vast": {"set", "from": "env" | "saved" |
  null, "line", "local", "available"}}}`. `line` is a status line (never the value); `local` whether this browser may
  change keys; `available` false when the store is missing (then `set` and `from` are null). A store whose status
  fails reads `set` null with a fixed line.
- `PUT /api/v1/settings/keys/{name}` `{"token"}` and `DELETE /api/v1/settings/keys/{name}`: only from a browser on this
  PC (403 `local_only`, "Only from a browser on this PC."; the loopback addresses, `::ffff:127.0.0.1` included, with no
  proxy header), and never on a vast.ai instance (403 `instance`: its portal's proxy may connect from 127.0.0.1 without
  proxy headers; GET still answers there, `local` false); the page token as for every change.
  - Key files are written whole (an owner-only temporary file replaced over the file); a key file that is a symbolic
    link is written through (the link stays) and on removal only the link is removed (the message says so). A folder
    is made owner-only only when the write made it. Answer:
  `{"message", "key", "set", "from", "line", "available"}`.
  - The value is trimmed; empty, longer than 512 characters, holding a line break, a space or anything outside
    printable ASCII: 400 `invalid` (fixed texts). A body that is not `{"token": <text>}`: 400 `bad_request` (fixed text,
    never echoed). Civitai's own format check: 400 `invalid` with webui's text.
  - A key that comes from the environment cannot be removed: 409 `env`, naming the variable. A save while the
    environment has one works, and says the environment's is still used.
  - A file that cannot be written or removed: 409 `save`. An unknown name: 404. A missing store: 503 `unavailable`.
  - A value never appears in an answer, an error, a log line, the help index or an exception chain (an error is raised
    after the store's exception is dropped; a store's text quoting the value is replaced).
- The demo (`scripts/demo_runs.py`) points the stores at `DIR/home` (Hugging Face `DIR/home/huggingface/token`, vast.ai
  `DIR/home/.config/vastai/vast_api_key`, Civitai `DIR/home/civitai_token.json`) with an environment of its own in
  which `VAST_API_KEY` is a made-up value (the "from the environment, cannot be removed" case); `env_for` empties
  `CIVITAI_TOKEN`, `HF_TOKEN`, `HUGGING_FACE_HUB_TOKEN` and `VAST_API_KEY` in the process, so the real environment and
  home are never read.

## Parity release: Intruder reduction (Compare > Test LoRAs)

Routes in `rulztrainer/app/intruderroutes.py`, registered by `api.mount` before the catch-all. The classic Test LoRAs
tab's "Intruder reduction" section, as a collapsible section of the Test LoRAs panel on Compare
(`web/src/IntruderPanel.tsx`, `web/src/intruderModel.ts`, `web/src/intruder.css`), below the test form and above
Earlier tests.

### One path with the classic section

- Every action calls webui.py's own module-level functions through `Hooks.classic` (fixed names in the route module):
  `it_parse_lambdas`, `it_parse_top_k`, `it_parse_threshold` (the refusal texts), `it_local_options`, `it_local_gpus`,
  `it_held_gpus`, `it_device_options`, `it_start`, `it_stop`, `it_state`, `it_latest_run`, `it_status_text`,
  `it_fail_text`, `it_log_tail`, `it_done_lines`, `it_stopped_text`, `it_option_for`, `it_prefill`, `it_root`,
  `lt_read_json` and the constants `IT_EXPLAIN`, `IT_REMOTE_HINT`, `IT_DEFAULT_LAMBDAS`, `IT_ACTIVE_STATES`.
  - No hook or no such name: 503 `unavailable`, "Intruder reduction is not available here." (the panel shows that line
    inside the section and nothing else).
  - The run options are `Hooks.tester.run_options()` (the list the classic section takes); no tester: 503 `tester`.
- Start is `it_start(path, lambdas, top_k, threshold, lowrank, device, {}, held_fn=...)`, exactly the classic call: the
  model cleanup guard and the start lock, one run at a time ("Not started: a run is still going (...)"), the busy GPUs
  asked again inside the lock (`it_held_gpus` over `it_local_gpus`: the training job's or a queue run's GPUs, a live
  LoRA test's devices, a Score sample folders run's), the tool's file check, no `config.yaml`, and an output that
  already exists ("Not started: <name> already exists. ..."): a new output never replaces a file.
- The run is the classic detached process in `output/_intruders/<YYYYmmdd-HHMMSS>-<stem>/` (`status.json` the tool's,
  `run.json` and `log.txt` ours). It outlives a page reload and a restart, so it is not a `jobs.py` job: the page reads
  `GET /intruders` again (every 2 s while a run is going, every 5 s while the section is open, not at all otherwise).
  A live run is found by `it_latest_run` after a reload; a LoRA test refuses the GPU it uses (`lt_local_busy`).

### Ids and what an answer carries

- Run option keys and file keys are the tester's: `<option key>` (`run:<record id>` or `dir:<folder>`) and
  `<option key>::<file name>`, the same keys `GET /tests/options` gives, so the hand-off's picks go straight into a
  test draft. A file to reduce is named by its key and looked up again in the run options at Start; a path never comes
  from a request.
- A run id is the run folder's name (`^\d{8}-\d{6}-[A-Za-z0-9._-]{1,80}$`), found with `contained` inside `it_root()`
  (links followed, nothing outside); anything else is 404 `intruder_run`.
- No answer holds an absolute path: the run's file is its name; a failed run's error and log lines, the tool's status
  line and a refusal from the tool have the install folder, the runs folder, the run's folder and the LoRA's folder
  (either slash) and any quoted absolute path (a traceback's `File "C:\Program Files\..."`) replaced by `<path>`, then
  go through `testroutes.redact` (whose path patterns stop at a space); error and log cut at 4000 characters.

### Routes

- The reduction run's id is called `reduction` (query) and `rid` (path), never `run` / `run_id`: it is a folder of
  `output/_intruders`, not a training run, so the race configuration gate (tests/test_race_columns.py) does not
  take it for one.
- `GET /api/v1/intruders?target=pc&reduction=<id>` (any device) -> `{"available": true, "local", "target", "explain",
  "remote_hint", "defaults": {"lambdas": "0.75, 0.5", "top_k": "10", "threshold": "0.5", "lowrank": true, "device":
  "cpu"}, "runs": [{"key", "label", "files": [{"key", "label", "name"}]}], "devices": [{"id", "label", "busy"}],
  "live": run id or null, "run": a run view or null}`.
  - `runs` is empty unless `target` is `pc` (the classic `it_local_options`: an instance's files are not here).
  - `devices`: `cpu` ("CPU (slow)") first, then this PC's GPUs (`it_local_gpus`: none when none is found), `busy` the
    reason a GPU is held now (`it_held_gpus`), else null.
  - `run`: the run named by `run` (the id the page started, also after it ended; an unknown id is ignored), else the
    live run. A live run always wins (one started from the classic page or another tab is shown, with Stop). `local`:
    whether this browser may start and stop.
- Run view: `{"id", "state" (checking, loading, running, saving, done, failed, stopped), "word" (IT_STATE_WORDS),
  "progress" (0 to 1), "line", "eta", "active", "can_stop", "error" (a failed run's error and last log lines, or the
  stopped text "Stopped. Already saved: ..." / "Stopped. Nothing was saved."), "done" (it_done_lines: layers with
  intruders, directions turned down, the layers with the most, time taken, the new files' names), "can_test" (done),
  "file" (the reduced file's name), "lambdas", "device"}`.
- `GET /api/v1/intruders/{rid}` -> a run view.
- `POST /api/v1/intruders` (this PC only: 403 `local_only`) `{"confirm": true, "target", "file" (a file key),
  "lambdas", "top_k", "threshold" (the fields' texts as typed), "lowrank", "device" ("cpu" or "cuda:N")}` -> 200
  `{"started", "message", "run"}` (`started` false with a run view when the run was saved but the process did not
  start).
  - Every refusal is 409 `{"error": "not_started", "message"}`, in the classic order and words: no file ("Pick a run
    and a LoRA file first"), the numbers (it_parse_*), Run on not This PC (IT_REMOTE_HINT), a file key no longer
    listed ("That run or file is not in the list any more: pick it again."), a device that is not CPU or one of this
    PC's GPUs, then every `it_start` refusal. A missing `confirm` or a field of the wrong type: 400.
- `POST /api/v1/intruders/{rid}/stop` (this PC only) `{"confirm": true}` -> `{"stopped": true, "message" (the classic
  stopped text), "run"}`; a run whose process is gone: 409 `not_stopped` "That run is not going any more." with the run.
- `GET /api/v1/intruders/{rid}/handoff` (any device; it changes nothing) -> for a finished run, `{"error": null,
  "option": <run option key>, "picks": [{"key", "label"}] (the original, then each new file, labelled as the classic
  "<run> · <file> · original" / "· lambda 0.75"), "strengths": "1.0", "prompts": [{"text", "kind"}] (the first face
  and body presets with the run's trigger word)}`, from `it_option_for` and `it_prefill` over the run options read
  again now.
  - `error` (with empty picks) in the classic words: "That run or file is not in the tester's list any more.", "The
    new files are not in the run's folder, so the tester cannot list them.", or the run option's own problem. A run
    that is not done: 409 `not_done`.

### The page

- "Intruder reduction" (collapsed; opens by itself once per running reduction, stays closed when closed by hand, keeps
  asking after a failed read, and says "(finding intruders)" etc. in its title):
  - the classic explanation, Run and LoRA file (the tester's first picked file that the section lists is chosen first,
    until a run is chosen by hand), Lambdas (with the classic tooltip), Top k, Threshold, Low-rank pre-filter, Device
    (a busy GPU disabled, "GPU 0 (busy: a LoRA test uses it)"), Start, Stop while a run is going, then the run: state
    word and id, the progress bar, the live line and ETA, the error or stopped text (monospace, wrapped), the result
    lines and "Test in LoRA tester".
- Test in LoRA tester:
  - the hand-off is held while the panel reads `GET /tests/options` again (so the new files are listed), then fills
    the form as the classic `it_apply_prefill`: the picks are replaced by the original and the new files (a run that
    is not compared comes in as a file from another run), soups and ticks cleared, the prompts replaced, Strengths
    "1.0";
  - the note "The tester's form is filled: the original and the new files at strength 1.0, a face and a body prompt.
    Press Start when ready." Run on an instance: "Set Run on to This PC first: these files are on this PC." (and Start
    shows IT_REMOTE_HINT, the run list is empty).
- A phone or any browser not on this PC: Start and Stop greyed with "Only from a browser on this PC.", the run still
  shown. The run id the page started is kept in sessionStorage, so a finished run is still shown after a reload of
  that tab.

### Feature map

- Row "Test LoRAs W:15915 | Intruder reduction": new place "Compare > Test LoRAs (Intruder reduction section)" (was
  "Run page Files": the owner chose the tester's panel), status `done`.

## Parity release 4.105.0, slices B, H, I: Hugging Face buckets in Send, the GPUs key text, the instance's WebUI

No API route of the Hugging Face flow is new: `GET /sends/hf/state?buckets=1`, `POST /sends/hf/login` (this PC only),
`POST /sends/hf/bucket` (check, optional save as default) and `POST /sends/hf/buckets` (create, private, this PC only)
were built in phase 6 slice S4 and are now used by the Send dialog. One route is new (slice I).

### Slice B: sign-in and buckets in the Send dialog (front end only)

Where a model file is sent "Via a Hugging Face bucket", the dialog's bucket box (`SendDialog.tsx` BucketBox) shows:

- the bucket name box (owner/name) and, once signed in, "Your buckets" (a pick list from `GET /sends/hf/state?buckets=1`;
  a public one is marked "(public)");
- not signed in, on this PC: "Not signed in to Hugging Face. Paste an access token with write access: it is used once
  and not kept by this page." with a password box and Sign in.
  - The token is cleared from the box the moment Sign in is pressed, travels only in the body of
    `POST /sends/hf/login` (the server answers a fixed sentence on a refusal and never echoes it), and the state is
    read again after it.
  - On another device the box is not drawn: "Signing in to Hugging Face needs a browser on this PC."
- both cases: "You can also add the token under Settings, Keys" (a link to `/app/settings` in a new tab,
  `target=_blank rel="noopener noreferrer"`) and a "look again" button that reads the state again. Settings > Keys writes
  the same token file `rulz_files.hf_token()` reads (keystores.HfStore), so a token added there counts as signed in at
  the next read;
- "Use this bucket" (`POST /sends/hf/bucket` with `save_default` from the box "Save as my default bucket", ticked when
  no default was saved when the box opened): says "Using owner/name." (plus "Saved as your default bucket."), or warns
  for a public bucket ("It is a public bucket: anyone with the link can download your model files."), or says it does
  not exist yet and shows "Create it (private)" (this PC only; greyed with "Only from a browser on this PC."
  elsewhere, and not drawn after a check on another device).
  - Create posts `{bucket, confirm: true}`, then checks the bucket again;
- the existing "This is the right bucket" confirmation stays and is still required to send; the send checks the bucket
  again itself (409 `bucket` / `confirm_bucket`). Picking or typing another bucket forgets the earlier check and
  unticks the confirmation.

`sendBlocked` now also says "A bucket is named owner/name." for a name that is not owner/name (same pattern as the
server's `BUCKET_RE`).

### Slice H: the GPUs page

With no vast.ai key the note reads "This PC has no vast.ai key yet. Add it under Settings, Keys." (link to
`/app/settings`); on another device "Adding it needs a browser on this PC: open Settings, Keys there."

### Slice I: Open the instance's WebUI

`POST /api/v1/fleet/instances/{iid}/webui` (no body; plain def, so it runs in the worker pool; the call asks the
instance over ssh): `{"instance", "url", "signed_in", "https", "webui_running"}`.

- Fleet.webui_link, asked at each press, never kept, no-store. The address carries the Instance Portal's token so the new
  tab is signed in: the classic Fleet card's "Open WebUI" does exactly the same (`fleet_tab_js` puts the same address in
  the tab), so this is no new exposure; the page never prints, stores or logs it, and the route never logs it.
- Only a browser on this PC: the route refuses another device with 403 `local_only` inside its body. It is NOT
  registered in `security.LOCAL_ONLY_ROUTES` and has no `local_only` dependency, because
  `tests/test_app_fleet_routes.py` asserts that no fleet route has one (that test would have to change to register it).
- 404 for an id that is not a plain positive whole number; 409 `refused` (the Fleet's own sentence, addresses and tokens
  redacted; also when the answer is not an http(s) address); 502 `unreachable`; 503 when the fleet is not available.
- Not mounted on a vast.ai instance (the fleet routes are not).
- Page: each instance card of a running Fleet instance (`in_fleet`, up, not stopped, stopping or a placeholder) has
  "Open the instance's WebUI" (greyed with "Only from a browser on this PC." on another device).
  - The press opens a blank tab itself (so a pop-up blocker allows it), cuts its opener, asks the route, and points
    the tab at the address; a failure closes the blank tab and shows the sentence in a toast.
  - A toast says "Instance N's WebUI is not running at the moment: its page may not answer." or, with no portal token,
    "The instance did not give its portal token: the page asks for a login (user vastai, password the instance's
    OPEN_BUTTON_TOKEN)." (the classic page's words). If the blank tab was blocked, a new tab is opened with
    `noopener,noreferrer`.

### Feature map

- Row `Fleet | Open WebUI (second browser tab) | Run page through the relay | 6 |` : replace the new-UI column with
  "GPUs > instance card: Open the instance's WebUI" and add to the last column "done 4.105.0 (this PC only)".
- Row `Send dialog V:2717 ...`: add "HF sign-in, bucket pick, create and default: done 4.105.0".
- Settings keys / GPUs: "vast.ai key text on GPUs points to Settings > Keys: 4.105.0".

## Parity 4.105.0, slices C, D, G: Queue again on the Fleet, Import old runs, a live vast.ai run with no relay

Routes in `rulztrainer/app/runactions.py` (registered by `api.mount` as before, no new module). The classic page's
functions come through `Hooks.classic(name)` with fixed names written in the code; a name that answers None is "not
available here" (503 `unavailable`). `rulztrainer/app/runroutes.py`, `remoterun.py`, `runview.py` and `webui.py` are
unchanged.

### Queue again on the Fleet (the classic Queue again dialog's "Fleet" choice)

The classic dialog offers This PC or Fleet when a Fleet with instances exists, and for the Fleet it plans each run
(`again_runs`, `again_variant(..., fleet=True)`, `Fleet.plan(job, config, local="refuse", take_known=True)`), asks
about the files of this PC it would upload (`rulz_fleet.uploads_of`) run by run, then runs the instance's checks
(`rulz_fleet.check_entries`) and `Fleet.enqueue(entries=...)`.

The new UI does the same in two calls, with one confirm for the whole plan. Planning and committing are local-only
(`security.register_local_only`): they may upload files of this PC.

- `GET /api/v1/runs/queue-again/targets` (any device) -> `{"fleet": a Fleet with instances is here, "local": this
  browser is on this PC}`. The dialog shows the This PC / Fleet choice only when `fleet`; the Fleet option is greyed with
  "Only from a browser on this PC." when not `local`. Default: the Fleet when a ticked run is a vast.ai run, else This PC.
- `POST /api/v1/runs/queue-again/plan` (local-only) `{"ids", "seeds", "experiment"}` -> `{"plan": id | null,
  "uploads_hash": hash | null, "runs": [{"id", "name", "job", "uploads": [{"path", "size", "kind"}], "upload_text"}],
  "refused": [{"id", "message"}], "upload_bytes", "upload_text", "needs_confirm"}`.
  - Nothing is queued or written. One entry per run and seed (the classic names and tags, a second run of a name gets
    the next free one, a name the Fleet queue holds is busy).
  - Refused, with the classic texts: a run whose settings were not all recorded, an id that is no run, a run the Fleet
    plan refuses (a path of this PC in a past run's settings, an invalid setting, an unreachable instance; the text of
    an instance is redacted).
  - `plan` is null when every run was refused. 400 for a body or Seeds text that is not one (the words of
    `parse_again_seeds`); 503 with no Fleet (an instance) or no classic page.
- `POST /api/v1/runs/queue-again/fleet` (local-only)
  `{"plan", "uploads_hash"?, "confirm_uploads"?: true, "start_key"}` -> `{"queued": n, "refused": [{"id", "message"}],
  "message": the classic notice ("Queued 2 runs in the Fleet queue. 1 not queued: ...")}`.
  - Queues exactly the planned entries (never planned again), each run after `check_entries`; a refused run (the
    instance's check, a name the queue took meanwhile) does not stop the others and is listed with the plan's own
    refusals.
  - With files of this PC to upload, `confirm_uploads: true` and the plan's `uploads_hash` are needed (409
    `confirm_uploads`), and the files must still be what the plan listed (path, size, kind: 409 `plan_changed`, the
    plan is dropped, plan again).
  - 409 `plan_changed` also for an `uploads_hash` that is not the plan's; 409 `plan_gone` for a plan that expired (30
    minutes), was used or never existed.
  - Idempotent by `start_key` (the Fleet routes' rule: a repeat gets the first answer with `"repeat": true`, one still
    on its way 409 `in_progress`, the same key for another plan 409 `start_key_reused`). One commit at a time.
- `POST /api/v1/runs/queue-again` (This PC) is unchanged and still not local-only (it uploads nothing).

The dialog: Seeds, Experiment name, and (Fleet offered) "Queue on". "Plan on the Fleet" shows "Nothing is queued yet":
how many runs, each run's job name with the run it came from, the distinct files of this PC with their kind and size
and the total, a checkbox "Upload these files", the refused runs with their reasons ("Not queued"). Back returns to
the form.

"Upload and queue" (or "Queue on the Fleet" with no uploads) is enabled after the checkbox; a used or changed plan
returns to the form with the server's words and "Nothing was queued."; a lost answer keeps the same start key for the
next press. Phone: the same dialog.

### Import old runs

- `POST /api/v1/runs/import-old` (local-only), no body -> 202 `{"job": {"id", "state": "running" | "done" | "failed",
  "message", "result": {"local", "fleet"} | null, "started", "ended"}}`.
  - The classic `import_old`: `history.import_jobs()` in a background thread while webui's `_history_importing` lock
    is held (the start-up import's too: the two never overlap), then the Fleet's runs into the history
    (`history.import_fleet_runs()`; a failure there counts as 0).
  - A job that is still going is returned as it is (202, no second import). The start-up import going: 200 `{"job":
    {"id": null, "state": "busy", "message": "The earlier runs are being imported already; they show up here when it
    is done."}}`.
  - Messages as the classic notice ("Imported 3 earlier run(s) from the output folder and 2 from vast.ai", "Imported 1
    earlier run(s) from the output folder", "Nothing new to import: every job folder with scores already has a saved
    run, and so does every run of the Fleet."); a failure: state `failed`, "The earlier runs could not be imported:
    ..." (redacted).
- `GET /api/v1/runs/import-old/jobs` -> `{"busy": the lock is held, "jobs": [the last 20, newest first]}` (a reloaded Runs
  page finds a running job here and follows it); `GET /api/v1/runs/import-old/jobs/{jid}` -> `{"job"}`, 404 `job`.
- Runs page: an "Import old runs" button in the bar (any screen width), greyed with "Only from a browser on this PC." on
  another device and while it runs ("Importing"); it follows the job, says the message as a notice (an error notice for a
  failure) and reads the list again after a `done`.
- Finding: opening only the new UI never starts the start-up import.
  - Classic's `start_history_import()` is called only when the Previous Runs tab is built (webui.py ~18219).
  - Smallest fix (not made here: it is webui.py's `__main__` block, or a route the other routes' tests would then run
    against the real history): call `start_history_import()` once after `api.mount` in the `__main__` block, or on the
    first `GET /api/v1/runs` through `hooks.classic("start_history_import")`.

### A live vast.ai run with no relay (run page)

The run page's old line "Runs on vast.ai: stop it on the classic Fleet tab for now. Open the classic UI" showed when
the run is live, on vast.ai and the status answer has no `remote` block. Only a `fleet:` run has `remote` (the Fleet's
record, the relay, `POST /runs/{id}/fleet/stop`).

The records without one: a Previous Runs record imported from a Fleet run (`history:<id>`, source `vast`) whose state
still says running and whose key the Fleet has no record of (forgotten, another PC's history, no Fleet here); and, for
one moment, the same record's own address before the page moves to its canonical `fleet:<key>` (the Fleet knows it:
the answer's `canonical` says so).

A record's `source.instance` is what an instance wrote, so no instance is ever guessed from it. The page now:
- shows nothing while `canonical` starts with `fleet:` (it is moving to the run's Fleet address, which has Stop run);
- otherwise says: "This run is on vast.ai, but this PC's Fleet has no record of it, so it cannot be stopped from here. Look
  for its instance on the GPUs page." with a link to `/app/gpus`, no link to the classic UI. No server change.

### Feature map

- Previous Runs > Queue again: "Run again done (4.84.0)" row, add: Queue again to the Fleet (plan, upload confirm, commit):
  done (4.105.0).
- Previous Runs > Import old runs (W: import_old): Runs list button: done (4.105.0).
- New row: Run page, a live vast.ai run with no Fleet record: honest line and GPUs link, no classic UI link: done (4.105.0).

## Parity release 4.105.0, slices E and F: the Train page's helper buttons

The classic Train tab's helper buttons, each beside the settings it checks (All settings), and Scan dataset also in
Guided's photo step. Server: `rulztrainer/app/helperroutes.py`. Web: `TrainHelpers.tsx`, `trainHelpersModel.ts`,
`trainHelpers.css`.

Every button runs the classic page's own function, reached through `Hooks.classic` by a fixed name
(`analyse_and_preview`, `face_preview`, `body_preview`, `scan_dataset`, `download_model`, `download_files`,
`load_probe_presets`, `save_probe_presets`, `look_gpu_claim`, `look_gpu_release`, `hf_scrub`, `_task_progress`,
`ROOT`), on the settings the draft holds **at the click** (`Draft.config()`; a setting that is not valid is 409
`invalid`, "A setting is invalid: ...").

None of them is stopped by the classic page, so the jobs have no Stop. A name the hook does not give is 503
`unavailable` ("<what> is not available here.").

### Who may call what

Every start (POST of a preview, scan, download, preset save and delete) is **this PC only**: 403 `local_only`, "Only
from a browser on this PC." (they write caches, preview pictures, model files and `configs/probe_presets.json`;
registered with `register_local_only`). The reads (the jobs, their pictures, the preset list, filling a preset in) are
for any device.

The page greys the buttons and gives the reason when `GET /train/checks/jobs` says `local: false`, or after a start
answers 403.

### Jobs

`{"id", "kind": "crops" | "regions" | "faces" | "body" | "scan" | "model" | "files", "state": "running" | "done" |
"failed", "progress": 0..1, "text", "result"?: {"text", "pictures": [{"n", "caption", "has"}], "ok"}, "error"?}`. One
running job per kind; a second start is 409 `busy` with `{"error", "message", "job"}` (the page follows that job). A
finished job is answered for 10 minutes (404 `job` after).

A failed job's `error` is `"Error: <the classic text>"` (through `hf_scrub`: no token, no signed address). While a job
runs, its `text` and `progress` follow what the classic function reports in webui's `_task_progress` (read only, every
0.4 s).

- `GET /api/v1/train/checks/jobs` -> `{"jobs": [job...] (running first, then newest), "local": bool}`. The page reads it
  once on open, so a reload finds a running or finished job again.
- `GET /api/v1/train/checks/jobs/{job_id}` -> `{"job"}`; 404 `job`.
- `GET /api/v1/train/checks/jobs/{job_id}/picture/{n}` -> a JPEG, 404 `picture`.
  - By job id and number, never by a path.
  - A preview picture is served only from the app's `output/` folder (the classic functions write `_crops/crop_N.jpg`,
    `_regions/region_N.jpg`, `_face_refs/ref_N.jpg` there; a picture outside it has `has: false`, and the older files
    of the same names a shorter run leaves behind are removed when the job ends).
  - A scan picture is the dataset's own photo, sent as a 256 px thumbnail made on the way; a file that is not a
    picture (`pictures.MEDIA_TYPES`) or cannot be read is 404.

### The buttons (all `POST`, body `{}`, answer `{"job"}`, this PC only)

| Route | Classic button | Settings used | Result text |
| --- | --- | --- | --- |
| `/train/checks/previews/crops` | Analyse faces & preview crops | the whole config (`analyse_and_preview(cfg_dict, "crops")`) | the classic line; up to 24 crop pictures |
| `/train/checks/previews/regions` | Preview region maps | the whole config (`"regions"`) | the classic line; up to 12 overlays |
| `/train/checks/previews/faces` | Preview reference faces | `face_refs`, `face_provider`, `face_det_size`, `face_model` | the classic line; one crop (or "NO FACE FOUND") per reference |
| `/train/checks/previews/body` | Check body references | `body_refs`, `body_backend`, `sam3_model`, `body_device`, `body_score`, `nlf_model` | the classic diagnostic text |
| `/train/checks/scan` | Scan dataset | the config's datasets (`scan_dataset(cfg)`) | images, buckets, captions missing; the first 24 photos with captions |
| `/train/checks/download/model` | Download / verify model | `model_path`, the family (`cfg.arch_name()`) | `Ready: ...` / `Failed: ...` as classic |
| `/train/checks/download/files` | Download now | the config (the single files and turbo LoRA) | `Ready: ...` / `Nothing to download...` / `Download failed: ...` |

`result.ok` is false only for a download whose classic text is not `Ready...` / `Nothing to download...`; the previews
and the scan always set it true (their text says what was found, a missing face package included).

Refusals before a job starts: `faces` / `body` with no references listed are 409 `nothing` ("No reference images
listed." / "No body reference images listed."); `download/model` for a run that uses single files, and
`download/files` for one that uses a repo or folder, are 409 `source` (the classic page hides the other button); both
answers name the right button.

### GPU

A face model on a GPU provider (`face_provider` "cuda" is cuda:0; "cuda:N") and a body model whose score and backend
run on the chosen device (appearance, anchored, smplx, smplx_ratio, or any 2D score with SAM 3; never the 3D skeleton
or MediaPipe alone) take the classic Score claim first: `look_gpu_claim(device)` (the start lock, the training / queue
/ tester / reduction refusals), as the Datasets look scan does.

A refusal is 409 `gpu_busy` with the classic text and nothing runs; with no claim function the start is 503 (never an
unchecked GPU). The claim is made after the busy check, so a refused start never holds the GPU, and is let go when the
job ends (`gc` and torch's cache emptied first, only if torch is already loaded), whatever the job's end. The CPU
needs no claim. No test loads a model.

### Probe prompt presets (the built in ones from `promptcheck`, yours from `configs/probe_presets.json`)

- `GET /api/v1/train/checks/probe-presets` -> `{"presets": {"face": [{"key", "label", "mine"}], "body": [...]}}`. A key of
  yours is `my:<kind>:<name>`.
- `POST /api/v1/train/checks/probe-presets/apply` `{"kind", "key"}` -> `{"prompt", "expect"}` (any device): the preset with
  the draft's trigger word and subject filled in; the page puts them in `probe_<kind>_prompt` and `probe_<kind>_expect`
  with two ordinary draft changes. 404 `preset` for one deleted meanwhile; 400 for a preset of the other kind.
- `POST /api/v1/train/checks/probe-presets` `{"kind", "name"}` (this PC only) -> the list with `{"key", "replaced",
  "template", "message"}`: saves the draft's prompt of that kind, its trigger word and subject kept as placeholders; a
  name already used is replaced ("Replaced the face probe preset 'x'" / "Saved ..."). 409 `empty` with no prompt written,
  409 `save` when the file cannot be written, 400 for an empty name or one over 80 characters.
- `POST /api/v1/train/checks/probe-presets/delete` `{"kind", "key"}` (this PC only) -> the list with `{"message"}`; only a
  preset of yours (400 otherwise). The prompt it wrote stays in the draft.

### What the page shows

Under the setting it checks, a full-width row: the button (outline, small), a line saying what it checks, then while
it runs a progress bar or spinner with the classic status text, then the result line, a grid of small pictures with
their captions, and Clear. A refusal (an invalid setting, a busy GPU, no references) is a red line under the button.
On a phone the button is full width and the pictures are 96 px tiles.

Positions (the first of the anchors the card shows): Scan dataset after Trigger word (and in Guided's photo step);
Analyse faces & preview crops after Auto crops; Preview reference faces after Face score model (else the detector
size, provider, or the reference list); Check body references after SAM 3 / NLF device (else the backend, score or
list); Preview region maps after Background weight (else the other loss weights or the switch); Download / verify
model after Model path (a repo or folder); Download now after the download format (single files); the preset select,
with Save and Delete, under each probe prompt.

### After the review (also 4.105.0)

- One running job per slot, not per kind: the previews (crops, regions, faces, body) and the scan share the slot
  `check` (they write the same face cache and report through webui's one progress dict); the two downloads share the
  slot `download`. A start in a held slot answers 409 `busy` with the holding job, and its message names that job's
  kind; the page shows the holder running on its own card.
- A new preview of crops, regions or faces writes the same picture names, so the earlier jobs of that kind lose their
  pictures: `result.pictures` becomes `[]`, `result.note` is "A newer preview replaced these pictures.", and their
  picture route answers 404.
- No absolute path leaves the server: every job text, progress text, error, result text and picture caption goes
  through `hf_scrub`, then `scrub_paths` (a path inside the app folder becomes relative to it, any other absolute path
  becomes `<path>`; an unquoted Windows or UNC path is cut to the end of its line, since folder names may hold spaces).
- Saving and deleting a probe preset hold one module lock around the read, change and write of the presets file.

### Feature map rows this ticks

Train > Dataset > Scan dataset; Train > Dataset > Analyse faces & preview crops; Train > Likeness > Preview reference
faces; Train > Likeness > Check body references; Train > Likeness > Preview region maps; Train > Model > Download /
verify model and Download now; Train > Likeness > Probe prompt presets (pick, save, replace, delete); Wizard > Check my
photos (Scan dataset in Guided's photo step: the Dataset tab's scan with thumbnails; the Wizard's own summary, photos / captioned / typical size, is Guided's existing "Photos" fact line).

## Parity release 4.105.0, slice J: block boxes and Browse for paths (Train)

### Draft: the block count
`GET /draft` and every draft answer: `fields.lora_blocks.blocks` (int, only on that field) is the number of blocks of the
model the form names, the classic page's `n_blocks` (`rules.family_blocks(preset, model_path, effective family)`: the
family's `N_BLOCKS`, 40 for an Anima 2.9B path). It follows the preset and a custom path. Left out when it cannot be
told. The page draws one tick box per block (0 .. blocks-1) under the Blocks text box, and nothing without it.

### The block boxes (web only)
Presets All, None, First half, Second half, Middle, Even, Odd, Invert (the classic's), and one tick box per block,
two-way with `lora_blocks`: a tick writes the compact text (`6-13`, `0-5,8`, `none`; every block ticked: empty), a
preset writes the same text, except All, which writes `all` (classic `set_blocks`); typing moves the ticks (empty and
`all` = every box); a text the trainer cannot read leaves the boxes as they were. `still_lora_blocks` has no boxes in
classic: none here.

### Browse routes (`rulztrainer/app/browseroutes.py`, `register(api, ui, json_body=, no_store=)`)
All plain defs (worker pool). Classic functions through `Hooks.classic` (fixed names `list_folder`, `file_suffixes`,
`browse_shortcuts`, `dialog_start_dir`, `_relative`, `ROOT`, `BROWSE_LIMIT`); missing: 503 `unavailable`. Paths in
answers use forward slashes.
- `POST /browse/pick` {kind: "file"|"dir", initial?}: native dialog (`Hooks.tk_dialog`). Local only (403 `local_only`).
  503 `no_dialog` (no desktop or the dialog failed: the page opens its own browser), 409 `busy` (one dialog at a time).
  Answer {picked, path, value}; cancelled: {picked: false, path: "", value: ""}.
- `POST /browse/list` {kind, path?, initial?, all?}: any device. {path, parent|null, folders[{name,path}],
  files[{name,path,size}], error, limit, limited, types (".safetensors" for a file pick, else null), all, shortcuts}.
  - Same reach as the classic in-page browser: any folder the server can read, dot names hidden, at most BROWSE_LIMIT
    (2000) of each kind, files filtered to `.safetensors` unless `all`.
  - The classic browser has no further limit, so neither has this one; it is a POST, so the page token is needed. 404
    `not_found` for a path that is not a folder.
- `POST /browse/choose` {kind, path}: checks the pick exists (file or folder) and answers {path, value}; `value` is
  what goes in the box (`webui._relative`: relative to the app folder when inside it).

### What the page shows
A Browse icon button beside every `file` / `folder` control of the settings (the classic `path_field` set: output
folder, diffusion model / low-noise expert / text encoder / VAE files, tokenizer folder, training adapter, resume
weights and state folder, Turbo LoRAs, sampling model and LoRA, regularisation folder), beside each LoRA file of Merge
LoRAs, and beside the dataset "Add a folder" box (picks and adds).

Viewer on this PC with a desktop: native dialog; otherwise (phone, vast.ai page, no display): a dialog with Up, a
Folder box, place buttons, folders, files (All files switch), Cancel and Select. The value goes into the box and the
draft is saved like a typed value.

### Feature-map rows ticked
Train > Blocks: preset buttons and per-block boxes; Train > path settings: Browse button (file / folder).

## Parity release: Train readouts (slice K)

The classic Train tab prints a few readouts under settings and puts a few shortcut buttons beside them. The new UI now
has them all (parity items 2 to 7). Source: `rulztrainer/app/extrasroutes.py`, `web/src/SettingExtras.tsx`,
`settingExtrasModel.ts`, `settingExtras.css`.

`TrainHelpers.HelpersAfter` makes the one call (`<SettingExtras itemId shown />`); where each extra sits uses the
helper buttons' rule: after the first of its anchor settings that the card shows, so it is drawn once.

### `GET /api/v1/train/extras?parts=steps,alpha,clean,sample`

Read-only, any device, no token, plain `def`. No route of this slice is local-only: a shortcut changes the draft, which
any device may. Answer:

```json
{"id": "...", "rev": 12, "family": "krea2",
 "steps": "About 6.5 epochs: 124 photos per epoch (repeats counted), 8 per step.",
 "alpha": {"text": "LoRA alpha 8 at rank 32 scales each update by 8/32 ...", "warn": false},
 "clean": "These timestep settings put 38% of steps at the clean end on their own.",
 "sample": "= 4096 x 4096, saved at 2048 x 2048",
 "presets": {"clean": [{"id": "slide", "label": "Slide", "value": "60:7:30:8:3", "tip": "..."}],
             "h3_likeness": {"label", "tip", "note", "family": "minimax_h3_image", "set": {"clean_share": "...", ...}} | null,
             "still": {"targets": ["ffn_up_gate", "ffn_down"], "tip": "..."}}}
```

- `parts` (comma list of `steps`, `alpha`, `clean`, `sample`; default all four) picks the readouts worked out; the others
  are left out of the answer. Another word is 400 `bad_request`. `presets` is in every answer.
- Every number is the classic function's, read through `Hooks.classic` (fixed names; a missing one gives `""` / null,
  and no preset button): `steps_readout`, `dataset_counts`, `aspect_size`, `clean_share_hint`,
  `wizard_recommendations` (falls back to `guide.wizard_recommendations`), `CLEAN_SLIDE`, `CLEAN_SLIDE_MUON`,
  `CLEAN_SLIDE_FT`, `CLEAN_H3_IMAGE`, `H3_LIKENESS_RECIPE`.
  - `config.alpha_lr_note` and `config.STILL_FFN_TARGETS` are imported (they never needed the page). Tests compare
    each text with the classic function's answer for the same values.
- `steps`: from the draft's ticked dataset rows (repeats, "samples per epoch"), batch size, gradient accumulation, the
  devices (counted only while Multi-GPU is `data_parallel`) and Auto crops (says "automatic crops are not counted").
  - A ticked folder that cannot be counted makes it `""`, as the classic page waits. The summary panel already prints
    the same text (`notes.steps`), so the new UI shows it in both places, as the classic page does. A folder's picture
    count is kept 8 s. No path is in the answer.
- `alpha`: null while alpha equals rank (and Scale LR is off); `warn` is true when the equivalent learning rate is far from
  the recommended one (the classic `rz-warn`).
- `clean`: the classic hint, including "Check the clean-end share: ..." (a schedule that cannot be read) and "This model has
  no reference timestep recipe: pick another timestep sampling." Kept per config (the solve is not cheap).
- `sample`: `= W x H` from Sample aspect ratio and Sample resolution, plus `, saved at w x h` when Save samples at 1/n size
  is above 1.
- `family`: the config's `arch_name()` (null when the form holds no config), used for the MiniMax-H3-Image button when the
  draft has no Guide family.

### What the page shows

| After the setting | Extra | Where the classic page has it |
| --- | --- | --- |
| Steps | the steps-to-epochs line | under the steps row (and in the summary) |
| Scale LR to alpha = rank (else Learning rate) | the alpha note, as a warning when far from the recommendation | above the checkbox |
| Clean-end share | Slide, Slide Muon, Slide FT, H3 Image 40, and H3 Image likeness for MiniMax-H3-Image; the readout under them | the row of buttons and the hint |
| Save samples at 1/n size (else Sample aspect ratio) | "Sample size = 1024 x 1024, saved at 512 x 512" | the label after the choices |
| Blocks photos train (else Layers photos train) | Feed-forward only, Clear | the two buttons in "Photos in a video dataset" |

- A button writes through `draftStore.set` like a typed value (one PATCH after the other, in the recipe's order).
  - Slide etc. write `clean_share`; Feed-forward only writes `still_lora_targets`; Clear writes
    `still_lora_targets: []` and `still_lora_blocks: ""`; H3 Image likeness writes the classic recipe (`clean_share`,
    `optimizer`, `learning_rate`, `automagic_max_lr`, `resolutions`, `timestep_sampling`) and toasts the classic note.
  - A button whose setting is greyed out is disabled; one whose value is in force is `aria-pressed`. The photo
    shortcuts show only where the setting shows (video families), by the draft's visibility table.
- The readouts follow the draft: asked once at mount, again 350 ms after the draft's rev changes, the old text kept until
  the new one is in. A server without the route (404, 503) shows nothing.
- Phone: the same rows at full width; the preset buttons share the width two to a line.

### Registering the route

`api.py`, next to the other routers (before the catch-all): `extrasroutes.register(api, ui, no_store=NO_STORE)` (and add
`extrasroutes` to the `from . import (...)` list).

### Feature-map rows this ticks

Parity items 2 (photo-training layer shortcuts), 3 (clean-end presets), 4 (clean-end readout and checks), 5 (steps to
epochs), 6 (alpha vs rank note), 7 (sample size readout).

## Parity release 4.105.0, slice L: Suggest prompts, the racer grid and the race summary

Server module `rulztrainer/app/raceextrasroutes.py` (registered from api.py: `raceextrasroutes.register(api, ui, json_body=json_body, no_store=NO_STORE)`). Both routes only read and change no draft or file, so neither is local-only; the writes that follow (the sample prompts, the race rows) go through the draft's PATCH as every other edit.

### POST /api/v1/suggested-prompts
Body `{"goal"?, "trigger"?, "focus"?}`: goal is one of the Guide's goals or null, trigger is text (at most 400
characters, trimmed; without one, the draft's: its trigger word, else the first one set on a dataset), focus is one of
the five focuses (default `face_focus`). Answer
`{"prompts": [...], "text": "a\nb\nc"}`: exactly what the classic Wizard's Suggest prompts writes
(`guide.suggested_prompts`, the function webui imports; the classic joins it with newlines). 400 `bad_request` for a
wrong type, an unknown goal or focus, or a key it does not take.

### GET /api/v1/race/summary
Query `rows` (0 to 64) and `steps`, `probe_every`, `race_warmup_probes`, `race_patience` (whole numbers),
`race_drop_lowest`, `race_follow`, `race_pick`, `race_patience_drop`, `race_patience_rising` (`true` / `false`). A
missing number is 0 and a missing switch is off.

Answer `{"text"}`: `webui.race_summary_text` (reached through `Hooks.classic("race_summary_text")`), the classic Train
tab's live line on how long the race runs ("Add at least two configurations.", "Set 'Probe every N steps'...", the
relay, drop-lowest and no-drop texts, the patience tail, "Steps must be ..."). 400 for a value of the wrong type, 503
`unavailable` when the hook is absent. A GET so a page that polls it adds no POST to the draft's write traffic.

### The page
- **Guided view**: in the step that holds Sample prompts, a Suggest prompts button (lightbulb) with one line of text.
  - It sends the Guide's goal and focus and the run's trigger word (the Trigger word box, else the first one set on a
    dataset).
  - A box that is empty is written at once. One that already holds the suggestions is left alone (a write would make
    the app's text the owner's, and it would stop following the trigger word). A box with other text asks "Replace
    your sample prompts?" showing the suggestions, with Keep mine / Replace them (the classic replaced without
    asking). The write is the draft's ordinary change to `sample_prompts` (a note says what was done).
- **Race editor** (Train, Experiment, Race configurations): a Fill a grid button beside Add configuration opens a
  small form: Racers (2 to 8), a find box and the settings the editor offers in their groups, with a tick for each.
  - Create the racers makes that many configurations, each holding a pair for every ticked setting with the draft's
    base value, named base, r2, r3 (as the classic; a taken name is skipped). Needs at least one setting.
  - With configurations already in the editor it asks: Keep mine, no grid / Add after mine / Replace mine; nothing is
    removed unless Replace. The rows are written as the editor writes them (one change, to `race_configs`).
- **Race length**: under the editor the classic's line, kept live (asked 250 ms after the configuration count or a race setting changes). Shown with a remote browser too; nothing is shown when the server has no text.
- Phone: the form and its buttons take the full width; the settings list is one column.

### Feature-map rows ticked
Wizard: Suggest prompts; Wizard: racer count and "what differs" grid; Train tab: race-length summary.

## Parity 4.105.0, the owner's test round: pages keep what they showed, and smaller fixes

- **Tabs remember where you were** (`router.ts` `rememberAddress` / `tabHref`, `nav.ts`): each place's tab goes back to
  the last address seen inside it (path and query: an open run and its view, an open dataset, Compare's picks, a Train
  section). Clicking the tab of the place you are in goes to its start. Kept in memory until the browser page reloads.
- **Pages keep their data and choices** (`kept.ts`): `KeptCache<T>` keeps the last answer per key (bounded, 20 keys by
  default) with a per-key generation, so only the newest read of a key may write it, a live update outranks a read in
  flight, and a late 404 never deletes a newer answer (`dropIf`).
  - `useKept(key, init)` keeps an on-screen choice per key (200 keys, least recently used dropped).
  - Used by the runs list and Fleet queue, the run page's status, pictures, log, maps, files and settings, Compare and
    the LoRA tests, Train's schema, options and datasets list, GPUs routes, the Datasets list, a dataset's pictures
    and look scores, and Settings.
  - A page draws the kept answer at once and reads again behind it. Hidden pages are still unmounted (live topics cost
    nothing for them).
  - Not kept on purpose: caption edits and uploads (their own stores), unsaved Train settings, rent dialogs and search
    offers, the sends list, keys.
- **The GPUs bar** (`GpuBar.tsx`): every GPU's VRAM and load and the PC's memory on every page, from the live `gpus`
  topic; nothing until the first reading. Since 4.130.0 they are the meters in the left rail ("The frame" above), and
  the bar itself shows only on a phone, wrapped under the top bar. The run Overview keeps only its second-GPU note.
- **Save as a config file** (`TrainConfigMenu.tsx` `configSavePath`): a bare name is saved as `configs/<name>.yaml`; a
  typed folder or `.yaml` / `.yml` ending is kept; empty still means `configs/<job name>.yaml`.
- **Switch names** (`train.css` `.tf--inline`): a switch's name keeps room for whole words in a narrow column; the
  badges, marks and the switch move to the next line instead.
- **Review fixes:** `/api/v1/train/extras` reads the values, config, id and revision in one snapshot under the draft's
  lock; Suggest prompts asks about text typed while the suggestions were on their way; the Browse dialog and Suggest
  prompts survive React StrictMode.

## Clarity score, 4.106.0: the core (fields, sidecar, route, API)

Logged only: no decision (combined, best, race drop/winner, lr control) reads it. Missing = null, shown "-".

### Record fields (likeness.jsonl rows, status.json probes, remote probes, per-person `people.<key>` records)
- `face_clarity`, `body_clarity`: number | null. Mean index over that probe's measured face / body pictures.
- `clarity_seeds`: `{"face": [index|null, ...], "body": [...]}` | null. One per picture, seed order (null = unreadable/missing).
- `clarity_detail`: `{"face": [[raw, contrast, area]|null, ...], "body": [...]}` | null. area = pixels measured (w*h after
  shrink to <= 1024*1024 area, never enlarged).
- Multi-person: each `people[key]` has its own; the flat row has the mean over people (seeds/detail = people concatenated).
- No combined clarity field. index = 1000 * Laplacian variance / grayscale variance (higher = crisper).

### Sidecar: `<run folder>/clarity.jsonl`
One JSON row per probe: `{"step", "racer" ("" or the race configuration name from the `<name>_stepNNNNNN_` picture
prefix), "face_clarity", "body_clarity", "clarity_seeds", "clarity_detail", "source": "measured"[, "people": {key: the
four fields}], "names": [picture file names of the record]}`.

Written atomically (a uniquely named temp file + replace, retried on Windows, under a per-folder lock) by
`measure_run`; `likeness.jsonl` is never rewritten. A re-measure merges with the earlier file: a picture gone since
keeps its earlier value and the means are recomputed; rows of records with no picture left stay as they were; nothing
is written when nothing was measured.

### Python (rulztrainer/clarity.py)
- `measure(path) -> {"index","raw","contrast","area"} | None`
- `step_summary(per_picture: dict[kind, list[dict|None]]) -> dict` (the four fields; all None if nothing looked at)
- `same_area(a, b) -> bool`: both areas known (> 0) and within `AREA_TOLERANCE = 0.05` of the larger. `area_groups({key:
  area})` groups keys by it (areas ascending, each key joins the first group whose first area matches). Every "same area"
  below means this.
- `soft_flags(values: dict[key, float|None], areas: dict[key, int]) -> dict[key, bool]` (True when value < SOFT_RATIO=0.70 x
  best among keys at the same area; None value / None area / unique area never flagged). `soft_below(values, areas) ->
  {key: percent_below_best}` for the flagged ones.
- `run_softer(records) -> {"face": {step: pct}, "body": {...}}`: a run's own checkpoints; step 0 (the no-LoRA picture) is
  never a candidate nor the best. Races and Compare compare at each step, step 0 included.
- `record_holds(record, status) -> bool`: a folder's status.json belongs to the record (its run_id; a downloaded vast.ai run
  holds its own download folder). Used by the route and by Compare.
- `measure_run(run_dir) -> {"steps_measured","pictures_measured","pictures_missing"}`
- `merged_records(run_dir, records: list[dict]) -> list[dict]`: copies of the probe rows with the four fields filled from
  clarity.jsonl where a row has none (matched by step, racer and picture names; a record whose names are a subset of a
  row's, after missing files were dropped, still matches; a sidecar row without names matches by step + racer); also
  fills `people[key]`. Readers merge before missing pictures are dropped from the lists.
- `series_of(records) -> {"face_clarity": [[step, v]], "body_clarity": [...], "clarity_area": {"face": [[step, area]], "body": [...]}}`
- `compare_sets({key: records}) -> {"soft": {kind: {"<step>": {key: percent_below}}}, "mixed": {kind: [steps]}}`
  ("mixed": two or more keys measured at different areas at that step: show "not comparable")
- `picture_of(record, file_name, person=None) -> (index, area) | None` (per picture: by position when the record still lists
  every picture, else by the seed number in the file name, `..._face_<i>.png`); `picture_named` is the older form.
  `run_records(run_dir)`, `racer_of(images)`.
- Constants: `SOFT_RATIO = 0.70`, `MAX_AREA = 1024*1024` (the shrunk size is floored, never above it), `AREA_TOLERANCE = 0.05`.

### Route
`POST /api/v1/runs/{run_id}/clarity` (no body; same token guard as /report). 200
`{"ok": true, "steps_measured": n, "pictures_measured": n, "pictures_missing": n}`. 409 `state` for a run that is
running, a run whose folder is gone or holds a later run (`record_holds`: a downloaded vast.ai run is measured in its
download folder), a fleet run still on a rental, or a race configuration (sub-run id). 404 for an unknown run.

Measures pictures still in `<run folder>/probes/` (by file name); nothing written when a run has no probe pictures
(all zeros).

### Where the API carries it
- `GET /runs/{id}/status`: `status.probes[i].face_clarity|body_clarity|clarity_seeds|clarity_detail` (sidecar merged in for a
  finished run measured later); `record.probes.face_clarity` / `body_clarity` = `[[step, value]]` (history series; only
  present when measured; also in `record.probes.racers.<name>`); `record.probe_raw.records[i]` carry the same four fields.
- `GET /runs/{id}/pictures`: each probe image (`probes[].images[]`) has `clarity` (index, 1 decimal) and `clarity_area` when
  measured (kept pictures too, from `probe_images` entries `clarity`, `clarity_area`).
- `GET /compare/scale?runs=...`: new top-level `clarity`: `{"runs": {id: {"face_clarity": [[step, v]], "body_clarity": [...],
  "clarity_area": {"face": [[step, area]], "body": [...]}}}, "soft": {"face": {"<step>": {id: percent_below}}, "body": {...}},
  "mixed": {"face": [steps], "body": [steps]}}`. Only runs that have values are in `runs`. A race parent contributes
  nothing (its configurations, sub-run ids, do).
- Race table: `status.race.clarity` = `{"rows": {name: {"face","body","step"}}, "soft": {kind: {"<step>": {name: pct}}}, "mixed":
  {kind: [steps]}}`; `race.json` configs[i] gain `clarity_face`, `clarity_body`, `clarity_step` and `softer: {kind: pct}`.
- Fleet: `PROBE_COLUMNS` / `PROBE_METRICS` carry `face_clarity`, `body_clarity` (watch metrics; `last_probe`; remote
  `summary.last_probe` and `summary.probes[]`). An older rental agent drops them: null.
- Run report PDF: Clarity page (chart with step-0 dashed + amber rings) and clarity columns; likeness workbook: raw sheet columns D, E
  and "Clarity face / body" on the Updated sheet.

### Classic UI: what to call
- history series: `record["probes"]["face_clarity"]`, `["body_clarity"]` (same shape as face/body series; absent when not measured).
- `clarity.merged_records(folder, probes)` for a run folder's probes; `clarity.series_of(records)`; `clarity.compare_sets(...)`
  for the softer marker; `clarity.soft_below`; `clarity.measure_run(folder)` (or the route) for "Measure clarity";
  `runroutes.clarity_records(run)` / `runroutes.clarity_answer({id: records})` build the Compare block from Run objects.

## 4.109.0: the audit fixes

- **Dataset answer `control_hint`** (GET /api/v1/datasets/{id}/pictures): the warning text when the dataset has a
  `control` folder that is not its configured control folder (its pictures would train as ordinary pictures), from
  `webui.unset_control_hint(folder, control_dir)`; absent otherwise. The dataset page shows it as a warning.
- **Train extras part `edit`** (GET /api/v1/train/extras?parts=...,edit): `{text, warn}` from
  `webui.edit_training_note(ticked datasets, family)` when a ticked dataset has a control folder (warn: the model is not
  FIBO 2.0), `null` when none has, `{error}` when it could not be worked out (logged; the other parts still answer).
  Shown under the datasets on Train and refetched on every draft revision.
- **Guided GPU notice:** only when a GPU reading was applied before (an empty reading counts) and the totals differ:
  "This PC's GPUs changed, so the recommendations changed too. Press Use on one to take it."
- **Wording:** "Previous Runs" is "run records" / Runs in the new UI and the server's messages; "Fleet tab" is gone.
- **GPUs page:** the This PC card leaves GPU rows and memory to the GPU bar (it says "Reading the GPUs." or "No GPU was
  found." when the bar has nothing); no "Back to the classic UI" button on the page. Guided's GPU list says
  "Recommendations are for:". A run's Settings view titles the summary group "Job and output folder".
- **Phone:** the GPU bar wraps with short GPU names; the Datasets folder path wraps.

## Send to (docs/send-to-contract.md): folders from other RulZ apps, and a LoRA to RulZ Render

The suite's launcher hands things between apps through files (`docs/send-to-contract.md`). This app **receives** a
`folder` (`rulz-receive.json` at the app root: `{"version": 1, "kinds": ["folder"]}`) and **sends** a `lora` to
`rulz-studio`.

Both live in `rulztrainer/sendto.py` (`SendTo`, one per WebUI process) on top of the shared module
`rulztrainer/rulz_sendto.py` (a byte-identical copy; `scripts/vast/rulz_send.py` is Send to vast.ai and is not part of
it). The route module is `rulztrainer/app/sendtoroutes.py` (named so because `sendroutes.py` / `/api/v1/sends` are
Send to vast.ai).

`Hooks.sendto` is the service, or `None`: the `__main__` block makes one only on Windows and not on a vast.ai
instance, so nothing of Send to is imported anywhere else.

- **Poller.** One thread of the server (`rulz-sendto`), started by `app.on_startup` and stopped by `app.on_shutdown`
  (never at import, never in `mount`, never per page), looks in `<send>\inbox\rulz-trainer` every 2 s and takes the
  files at once into an in-memory inbox: at most 10 entries, equal folders merged.
  - It is off the event loop; a look stuck on a dead drive blocks nothing else and `stop()` gives up after 1 s.
    Without the launcher's send folder it finds nothing, quietly.
  - The inbox is kept while a training runs, and a page opened later still sees an unanswered entry.
- **`GET /api/v1/sendto`** (no token; always 200): `{"local": bool, "receiving": bool, "inbox": [{"id", "sender", "from",
  "path", "problem"}], "version": int}`. `path` is the folder, or null for a hand-over that failed its check (then
  `problem` is the message to show). A page that is not on this PC (a Tailscale device, a proxy header) gets
  `local: false` and an **empty** inbox: it sees neither the path nor an id. Without Send to: `receiving: false`.
- **`POST /api/v1/sendto/inbox/{id}/use`** (token, local only, `register_local_only`; body `{}`): the entry is **taken
  out of the inbox first** (so two tabs at once add the folder once), the folder goes through the same gate and the
  same `add_dataset_folder` as `POST /train/datasets`, and the answer is `{"ok": true, "added": <the folder as the
  dataset list keeps it>, "message": "Added <added> to the datasets ticked for the next run. Your other datasets and
  settings are unchanged."}`.
  - 400 `dataset` with the app's own refusal text (for example the datasets folder itself) or an error of the add: the
    entry **comes back** unchanged, to be dismissed (also when the inbox is full: a restored entry stays, and the
    inbox may then hold more than 10 until the next arrival drops its oldest).
  - 409 `gone` when another window answered first.
  - The route changes no draft value: the **page ticks** the folder itself (`tickDataset` on the draft's `datasets`,
    flushed, then Train is shown), so the other ticked datasets and every other setting stay as they are.
  - When the folder is in the server's list but the draft's change was not saved (the PATCH failed, or the setting is
    greyed out), the page says "<folder> is in the dataset list, but it could not be ticked for the next run. Tick it
    on the Train page." and still shows Train; it never says the folder could not be added once the server added it.
- **`POST /api/v1/sendto/inbox/{id}/dismiss`** (token, local only): `{"ok": true, "already": bool}`; 200 also when it was gone.
- **`POST /api/v1/runs/{id}/send-to-studio`** `{"name", "how"?: "replace"|"both"}` (token, local only): refuse first,
  then the same copy as `POST /runs/{id}/comfyui` (same settings, same 409 `exists` / `comfyui_folder`), then the
  request to the launcher.
  - Answer: the copy's `{"result", "targets", "copied", "note"}` plus `"sent": true`, `"lora"` (the path of the copy
    relative to the folder called `loras` in the configured ComfyUI folder, with `/`; the configured folder when none
    is called loras; "Keep both" sends the new name) and
    `"message": "Asked the launcher to open this in RulZ Render"`.
  - The request's `paths` is the run's own file (an absolute local path), not the copy.
  - 409 `refused` (nothing was copied) for more or fewer than one file or one file of an expert pair ("needs both
    files"), the families `comfycopy.family_note` names (fibo2, pan2) with what to do instead, a fine-tune delta file
    (suffix `_finetune`, metadata `rulztrainer_finetune` = `deltas`, or `.delta` tensors; an *extracted* LoRA of a
    fine-tune is a LoRA and goes), a file with no tensors or no LoRA layers, a file that cannot be read (also one
    shorter than its header's largest data offset says: a half-written copy; only the header is read), and a folder
    the contract cannot name.
  - The name in `lora` comes from the ComfyUI folder this copy really used (not from settings read again afterwards);
    the public `/comfyui` answer has no field for it.
  - 409 `send_to` when the launcher is not set up, or when the request failed **after** the copy ("<name> was copied
    to ComfyUI, but it was not sent to RulZ Render. ...").
  - A page that is not on this PC gets 403 `local_only`; the route is in `LOCAL_ONLY_ROUTES`. Files of a vast.ai run
    must be downloaded first.
- **Pages.** The shell shows each entry on every page of the app: "Folder sent from <app>: <path>" with the secondary
  "Use as dataset" and the ghost "Dismiss" (no primary button); an entry with a `problem` shows that text and Dismiss.
  - The inbox is read every 2 s while the page is in view (an answer that lands after a newer read's answer is
    dropped; a server that says `receiving: false` is asked again only when the page comes back into view).
  - The Files list shows "Send to RulZ Render" (secondary) beside Copy to ComfyUI when `saved.send_studio` is true; on
    a file of an expert pair (a group of the server's own with several files, not the page's merged "LoRA files" list)
    it is disabled with the reason.
  - After Replace or Keep both, a 409 `send_to` (the copy is there, only the request failed) closes the question and
    shows the error.
  - The classic page does the same from `webui.py` (`build_sent_folders`, `JobFiles.send_to_studio`; the file, the
    model family and the ComfyUI folder the click named are the ones checked, copied and sent).

## 4.138.0: page size, picture size, folding cards, elapsed time, the step of a send

Seven changes the owner asked for while testing the new UI. Two answers gained a field (above: `run.elapsed_seconds`
in the status answer, `likeness_of` in a saved file); no route was added.

### What the browser keeps (localStorage, per browser, never sent to the server)

| Key | Value | Used by |
| --- | --- | --- |
| `rulz.zoom` | 75 to 110 in steps of 5 (since 4.150.0; a size under 75 kept from before reads as 75); the key is absent at the default, 90 (since 4.142.0; before, 50 to 95 and absent at 100). The page has no zoom style at 100 | Settings > Display > Page size (`web/src/zoom.ts`). |
| `rulz.picsize` | 100 to 640 in steps of 20 (px, the least width of a tile); 280 when absent | The Picture size slider of a run's Pictures tab (`PicturesView.tsx`). `rulz.samplecols` ("Pictures per row") is no longer read. |
| `rulz.folded` | a JSON list of card ids, at most 400 | The folded cards of a run's page (`FoldCard.tsx`). |

### Page size

The size is the browser's `zoom` on the page's root element (`document.documentElement.style.zoom = "0.7"`), which
acts like the browser's own zoom: the layout still fills the window.

`web/index.html` sets it in an inline script before the app's script, from the same key and range, so the page is
never drawn at full size first; `applyZoom` sets it later and sends a `resize` event so the pages that measure the
window measure again.

The Display card (`DisplayCard` in `SettingsPage.tsx`) shows the number while the slider is dragged and redraws the
page when the pointer or the key is let go, on blur, or 600 ms after the last change (a redraw under the pointer would
move the slider away from it). A distance measured with `getBoundingClientRect` and written back into a style is
divided by `scaleOf(el)` (the Train page's `--tp-off`).

The narrow-window layouts (the phone's bar, the folded rail) come at the same window width as before: the size does
not change the width the style sheets' window rules see.

Since 4.142.0 the size is 90 until one is chosen (`ZOOM_DEFAULT`): an absent, empty or unreadable key reads as 90, in
`zoom.ts` and in the inline script alike (a test runs the script against `cleanZoom` for the same stored values), 100
is stored like any other size, choosing 90 takes the key away, and the card's button is *Back to 90%*. A browser
that had no key before (the earlier default, or 100 chosen, which took the key away) is drawn at 90 from then on.

Charts under a page size (4.142.0): the browser gives a mouse event's `offsetX`/`offsetY` in screen pixels, and the
chart code (zrender) reads them as the chart's own, which are bigger below 100%, so the hover line and the tooltip
landed left of the mouse and above it.

`fixChartPointer` (`web/src/chartPointer.ts`, mounted by `Chart.tsx` on the chart's host, capture phase) writes the
place in the chart's own pixels onto each mouse and pointer event before the chart code sees it:
`(clientX - target's left edge) / scaleOf(host)`. At 100% the event is left alone. Touch events are not changed: the
chart code works their place out from the element's own box.

### A run's page

- **The viewer of the Overview** keeps the picture that was opened, and its step's set, when a newer step arrives. A
  `Viewer` whose picture is gone closes itself (the page behind is inert while it is open).
- **Pictures.** The grids use `--pv-size` (`repeat(auto-fill, minmax(min(var(--pv-size, 280px), 100%), 1fr))`); a
  picture is drawn with `object-fit: contain`, so one that is not square is shown whole on the tile's own background.
- **Folding.** Every card of Overview, Charts, Pictures, LoRA files and Settings is a `FoldCard`: a chevron button
  ("Fold <title>" / "Show <title>", `aria-expanded`) before the title; folded, only the title is drawn and the card
  has `data-folded`. A card's id is its view and its kind (`charts:loss`, `files:lora-files`, `overview:likeness`),
  never the run, so a fold holds on every run. The progress band and the tabs do not fold.
- **Elapsed time.** The band says "<time> elapsed" before the time left while the run trains (not in the setup, not
  while a stage counts its own work, not once the run ended): from `run.elapsed_seconds` for a run on this PC, from
  the run summary's `elapsed` for a run on a vast.ai instance.
- **LoRA files.** On a phone a file is three rows of the table: its name over the full width, its numbers, its buttons;
  a name may break after each `-` and `_`. A best file's badge names which best it is (Best, Best face, Best body, Best
  held-out) and its likeness cell says what was scored when that is not the probe likeness. For a run on a vast.ai instance the files
  are on the instance and no header is read: a step file's likeness comes from the run's probe records, and the
  `best` file's step and score from the newest probe record (`best_step`, `best`); its other best files stay empty.

### Timestep switches

The eight `keel_lookahead_switch*` / `keel_lookahead_stage*` settings have `"subgroup": "Timesteps and noise"` in
`settings_schema.json` (it was Optimizer); their keys, values and rules did not change.

Their block (`timestep-switches` in `cardBlocks.ts`) has `needs: {control: "keel_lookahead", ...}`: the block's first
line says that the settings need Lookahead (the pull back) in Training > Optimizer and whether it is on in the draft,
and the folded line is "Needs Lookahead on" while it is off. The block still shows only with a Keel optimizer (the
schema's own rule).

### The step of a send on the GPUs page

`InstancesPanel` reads the sends that are going (`useSends`) and draws the Send strip above the cards. A card whose
instance has a send on its way (`sendFor`: the send the instance's `send` names, else the one whose `instance` is this
one) shows "Sending <job> here", "Step N of M: <label>" (skipped steps not counted), the step's own text and its
share, in place of "No run going."; a failed or interrupted send shows its reason.

Nothing is shown once the send's state is `running`, `done` or `cancelled` (the run line says how far the run is).

## 4.140.0: a taken job name is numbered

Until 4.140.0 a new run whose job name was taken was refused: by Start and Add to queue ("Job name 'x' already has an
earlier run's files ... ('x_2' is free)", "Job name 'x' is already running or queued ..."), by a send's `create` ("A
run called x is already being sent or queued.") and by the instance's dry run in a send's `check` step ("The instance
refused the run: [refused] output/x already exists and holds an earlier run's files ..."), which left a rented
instance billing with nothing on it.

Now the run takes the next free name. No route and no answer's shape changed: the texts did, and what was a 409 is a 200.

- **The numbering (`runplan.numbered`, the one rule).** `x_001`, `x_002`, ...; a name that already ends in `_N` counts
  on from N with as many digits as it has (`x_007` -> `x_008`, `x_2` -> `x_3`, `x_999` -> `x_1000`).
  - `next_free_name(name, busy, output_dir)` is the first of them that no name in `busy` uses and whose folder holds
    no output (`output_dir=None`: no folder is looked at). Before 4.140.0 a name without a number went to `x_2`,
    `x_3`.
  - Run sets, Run again, Queue again and the check runs already took a free name: theirs follow the same numbering
    now.
- **Local runs (`runplan.settle_job_name(cfg, busy, in_use)`).** Called under the start lock by Start
  (`_start_run_checked`) and under the start lock and the queue's lock by Add to queue (`_queue_add_locked`), before
  their other checks: a name whose folder holds an earlier run's output (`HAS_FILES`), or a name in use (`IN_USE`: for
  Add to queue the running job's and the waiting runs', for Start the waiting runs', as Start is refused anyway while
  a job runs), is replaced on the config that runs.
  - The queue's OWN start of a waiting run (`_start_queued`, `queued=True`) settles nothing: the run is looked for
    under the name it was queued with (the queue's lines, a Fleet's `found_there` on an instance), so a folder that
    filled since the add refuses it as before ("Not started: Job name 'x' already has an earlier run's files ...
    ('x_001' is free)").
  - A run that carries an earlier run on from one of that run's own states keeps its name (`carries_on`), and so does
    out-of-memory recovery's restart; Add to queue still refuses the first while that name runs or waits ("Job name
    'x' is already running or queued; ... ('x_001' is free).").
  - A refused start or add gives the config its name back. The draft is never changed: it keeps the name that was
    typed.
- **What the answers say.** `POST /draft/start` and `/draft/queue`: `message` ends with "It is named 'x_001' because
  'x' already has an earlier run's files." (or "... because 'x' is already running or queued."); `run` / `entry` are
  the renamed run's. `GET /draft/summary`: a taken name is no longer in `start` / `queue` (it blocked both); it is one
  `issues` row of level `warning` that blocks nothing: "This run will be named 'x_001': 'x' already has an earlier
  run's files, and a new run never writes into an earlier run's folder. Give it another job name if you want one of
  your own." (Add to queue's name when the two would differ.)
  - Two adds of one name at once are both queued, under two names; they can never share one.
- **vast.ai (`rulz_fleet.check_entries`, `rulz_send`).** The name is settled on this PC, before anything is queued,
  so the run is looked for under the name it has (`found_there`, `landed`, the run record):
  - `SendManager.create`: a name a Fleet queue entry uses, or a live send whose run is queued (`queued` set),
    compared without regard to case -> the next free name; the send's `job` and `config_in.job_name` carry it,
    `renamed_from` the name it came with, and `warnings` gets "This run is named x_001: a run called x is already
    queued or running." A live send of that name that has NOT queued its run yet is still refused, before anything
    is rented ("A run called x is already being sent: wait until its run is queued (or cancel that send), then send
    again."): the name is what stops a second try from renting a second instance while the first waits.
  - A send's `check` step gives `check_entries` the other live sends' names (`taken=`), which no new name may be.
  - `check_entries(fleet, entries)` renames an entry IN PLACE (`job`, `config.job_name` when the config has one,
    `renamed_from`) and says so in its plan (`renamed_from`, and `note`: "named x_001: x already has an earlier run's
    files on instance 7"), which the Add answers already show as notes.
    - First against the Fleet queue's own names (`enqueue` refuses a name twice), then at the dry run on the ONE
      instance the run can go to: on a refusal that is about the name (`name_taken_refusal`: "is already running or
      queued", "already exists: ...", "already exists and holds ...") the entry takes the instance's own free name
      when it is one of the numbering's (`free_name_hint`: an instance on 4.140.0 or later names it, which skips every
      taken folder at once), else the next of the numbering, and the instance is asked again, at most `NAME_TRIES`
      (30) times.
    - A refusal for another reason, or the last one of those tries, is raised as before and the entry gets the name it
      came with back.
  - A send's `check` step then moves the send to the entry's name (`job`, `config_in.job_name`, `renamed_from`,
    `warnings.renamed`: "This run is named x_001, not x: named x_001: x already has an earlier run's files on
    instance 7.") and its step text ends ", named x_001".
  - Not renamed (`may_be_renamed`): an entry with `overwrite` (the earlier run's folder is moved aside, as before),
    a part of a split race (`group` / `split`: its name joins it to the other parts), and a run whose settings have a
    `resume_state`. A run that several instances could take is left for the dispatch as before ("already exists" is
    fine for later: another instance may have the name free; refused by all, it is set aside).
  - `rulz_agent.py start` itself still refuses a taken name; its free name follows the numbering.

## 4.139.0: what stays put on a phone

Below 700 px the top bar, the GPUs and memory, the Start bar and the places are always on the screen. With two GPUs
they and the Train page's head took all but a quarter of a phone's screen. No route and no answer changed.

- **GPUs and memory (`GpuBarView`).** One line until it is tapped: a button (`.rz-gpubar__fold`, `aria-expanded`,
  named "Show the GPUs and memory: <line>") with `gpuBarShort`'s text: each GPU's VRAM for one or two GPUs ("VRAM
  0.0/16 · 1.2/16 GB"), the count and the sum for more ("4 GPUs · VRAM 3.5/96 GB"), then "Mem 20/96 GB"; cut short
  with an ellipsis, never scrolled sideways.
  - Open, the chips are drawn under it as before. `localStorage["rulz.gpubar"]` is `"open"` while it is open and
    absent otherwise.
- **Train, All settings.** On a phone (`PHONE_QUERY`) the head (title, Guided / All settings, Find a setting) is the
  first child of the part that scrolls (`.tp-cols--all`), as Guided's always was; in a wider window it stays above the
  columns, which scroll on their own. An opened section is scrolled to its own top ("All sections" and its title),
  not to the head above it.
- **The Start bar** is at least 60 px high with a 48 px Start (72 px and the large button from 700 to 1239 px).
- **Runs.** The list's root (`.rn.rn--list`) is what scrolls on a phone, so the filters go with the runs; in a wider
  window `.rn-scroll` scrolls under the filters as before. Compare and the Tests page keep their heads.

## 4.149.0: a Steps / Epochs choice for each interval, vast.ai runs on Remove

### The settings

- `every_unit` is gone. Each interval has its own unit, `steps` (default) or `epochs`: `save_every_unit`,
  `save_state_every_unit`, `sample_every_unit`, `probe_every_unit` (`config.EVERY_KEYS`), and
  `training_maps_every_unit` (outside EVERY_KEYS: 0 is "each epoch" in either unit, and the old `every_unit` never
  counted the training maps) and `region_sweep_every_unit` (default `epochs`, what the sweeps always counted;
  `TrainConfig.region_sweep_steps` / `region_sweep_text`).
  - The trainer turns an epochs interval into steps from the first batcher (`Trainer._every_to_steps`,
    `TrainConfig.training_maps_steps`). A race needs `probe_every_unit: steps`.
- **What came before** goes through `TrainConfig.upgrade` in one place: `from_dict` and `parse_report` / `load_report`
  give each of the four units the old `every_unit` where the data does not hold that unit already, and drop
  `every_unit`.
  - The draft does the same for a saved draft's form and origins (`draft.upgrade_controls`, `draft.upgrade_origins`:
    whoever owned `every_unit` owns each unit) and for a recipe's settings (`apply_recipe_checked`).
  - A run record or config of an older version is read the same way by the estimates (`estimates.value`) and the OOM
    recovery (`oom_recovery.state_interval`).
- An instance's Trainer older than 4.149.0 drops the new names of a sent config. So the Fleet sends each unit that
  differs from what such a Trainer would count as `--set <key>=<value>` too (`rulz_fleet.unit_overrides`, in
  `Fleet.start_args`): a new Trainer takes it either way, an older one refuses it ("A setting is invalid"), and
  `check_entries` words that refusal as "too old to read (before 4.149.0): update it first".

### The new UI

- `buildLayout` puts a unit setting into its interval's item: `item.unit` names it, and it is one of `item.controls`
  (after the interval), so the counts, a tile's reset, a jump, the changed lists and the yours mark take it in as any
  control. `trainModel.EVERY_UNIT` maps each interval to its unit. Only when the interval's item is drawn with that one
  control; otherwise the unit is a setting of its own.
- `ItemView` draws the interval's box and, beside it, `UnitToggle`: a `gv-seg` group (`aria-label "<label>: counted
  in"`, `data-key` the unit) of two buttons, the one in use `aria-pressed`; a press sends `draftStore.set(unit, value)`
  at once. Guided cards and All settings tiles alike.

### Runs: vast.ai runs can be ticked

- `runsModel.tickable` is every row with a record (not a queued entry). `removeItem(item)` gives the Remove dialog
  `{id, name, running, fleet?}`: `fleet` is the Fleet record key of a `fleet:` row; `staysRunning(item)` is false for a
  vast.ai run whose instance is gone, whatever its record says (`Fleet.forget_run` settles it).
- The Remove dialog sends the saved runs to `POST /runs/remove` as before (never a `fleet:` id) and the vast.ai runs to
  `POST /fleet/runs/forget` 50 keys at a time, each call with its own start key (docs/new-ui-contract-p6-fleet.md).
  With *Also delete the files* ticked it reads `POST /fleet/runs/remove-plan` per 50 too, shows the downloaded folders
  and MB, and confirms each batch with `POST /fleet/runs/remove` and that batch's `plan_hash`.
- Compare reads runs saved on this PC: with a vast.ai run ticked it is off and says to untick it.
- `POST /fleet/runs/forget` also puts each forgotten run on the run records' hidden list (`history.delete_runs` of
  `vast-<key>`), and `runlist.fleet_rows` leaves out the Fleet row of an ended run on that list: a run removed on Runs
  (its downloaded record, or its Fleet row) stays out of the list when the Fleet records it again.

### A vast.ai run's page

- The "next look" line (`queuedLine`) keeps its place while the instance can be looked at (`.rm-wait`, empty and
  `visibility: hidden` between looks, one line with an ellipsis); none once the instance is gone.

## 5.1.0: Google Colab

`rulztrainer/app/colabroutes.py`; every route is for a browser on this PC only (403 `local_only` elsewhere), and a vast.ai
instance has none of them. The work is `rulztrainer/colab.py`; the notebook's side is `scripts/colab/rulz_colab.py`.

- `GET /colab`: `{folder, on_drive, drive_found, runs, notebook, results, task}`. `results`: the runs the notebook saved in
  `<folder>/output`, newest first: `{job, step, total, state: done | error | unfinished, updated, here, blocked}` (`here`: this
  run was copied back whole, as it is on Drive now; `blocked`: another run on this PC has the name).
- `POST /colab/preview {id, rev}`: what goes into the package; nothing is written. 409 `changed`, 409 `seeds`, 400 `invalid`.
- `POST /colab/pack {id, rev, folder, choices?: {f0: include | standard}}`: 202 with the task. 409 `folder`, `busy`.
- `POST /colab/results {folder}`, `POST /colab/bring {folder, job}` (202; 404 `run`, 409 `taken`, `busy`).
- `GET /colab/task`: `{state: idle | going | done | cancelled | failed, kind: pack | bring, job, done, total, path?, error?}`;
  `POST /colab/cancel`. One task at a time, shared with the classic page.

`ColabDialog.tsx` is the window, opened by the fourth button of `.sp-pair` outside `sendGate`: a run
can be brought back whatever the draft holds, and the preview says what stops packing.
