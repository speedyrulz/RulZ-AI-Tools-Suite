# Phase 6, slice S3: the Fleet queue and its automation (API contract)

`rulztrainer/app/fleetroutes.py`, mounted by `fleetroutes.register(api, ui, json_body=..., no_store=...)` (not on a
vast.ai instance). Every route is under `/api/v1`, a plain `def` (worker pool), JSON with `Cache-Control: no-store`.
Every route that is not a GET needs the page token (as everywhere). Errors are `{"error": code, "message"}`.

The routes read the Fleet's files (no ssh on a GET) or call one `Fleet` method (`scripts/vast/rulz_fleet.py`, from
`Hooks.fleet()`): nothing of the Fleet is re-implemented. The API never holds the Fleet's ticker: `webui.fleet_loop`
(started in `webui.py`'s `__main__` block on startup, whichever page is open) advances the queue, the downloads and
the watches; so do `vastui.start_loops` (AccountWatch, the sends' beat).

## Rules

- **Start keys**: adds and removes (`queue/clear`, `queue/entries/{id}/move|remove`, `queue/add`, `watches`,
  `watches/{id}/remove`, `runs/{key}/forget|download|report`, `runs/forget`, `runs/remove`) need `"start_key"` (8 to
  80 of `A-Za-z0-9_-`, one per press; 400 without).
  - Within 24 hours a repeat gets the first answer plus `"repeat": true`; a repeat while the first is on its way is
    409 `in_progress`; the same key for something else 409 `start_key_reused`. A clean refusal is not kept, so the
    same key may try again.
  - Pause, resume, accept, render and the downloads rules are setters (a repeat does the same thing again) and take
    none.
- **Confirms**: clear queue needs `confirm: true` and `expect` (the waiting count the person saw; 409 `changed`
  otherwise); queued runs that upload files of this PC need `confirm_uploads: true` and the plan's `uploads_hash`;
  Render on this PC needs `confirm: true` to turn on; removing runs with their files needs `confirm: true` and the
  `plan_hash` of a plan the server reads again (409 `changed`, nothing removed). Stop-the-instance style actions are not
  in this slice.
- **Redaction**: an instance's or vast.ai's text (event errors, the queue's recent errors, refusals carrying an
  instance message, job messages) goes through `testroutes.redact` (web addresses, keys and tokens, addresses,
  absolute paths) before it leaves; a Fleet refusal about this PC's own files (`Not found here: <path>`) keeps its
  paths but loses addresses, keys and tokens (`fleetroutes.scrub`). No API key is ever read here.
- **Hostile input**: record keys `[A-Za-z0-9._-]{1,200}`, entry and watch ids `[A-Za-z0-9_-]{1,40}`; a run is looked
  up with `Fleet.load_run(key)` only (never `find_run`, which also takes a job name); a report is served only from
  `<run folder>/report` (inside the downloads root, `Fleet.run_folder`), as a download with `nosniff` and a sandbox CSP,
  never as a page.
- **No route takes a `run_id`** and none opens a `fleet:` run: S1's run routes stay the only ones that do.

## Local-only today in the classic UI (and here)

In the classic Fleet tab (`webui.py` `build_fleet_tab`) **no** action of this slice is gated to a local page: queue
edits, Add, accept, Render on this PC, the download rules, watches, forget and Remove all work from any page,
including one opened over Tailscale.

Only the folder buttons (Open downloads folder, Change save folder) and the native file and folder pickers need a page
on this PC (`_native_dialogs`); they are not part of this slice (typed paths are used). So no route here uses
`security.local_only` and none is in `LOCAL_ONLY_ROUTES` (the set stays exactly today's).

Where the classic page lets a typed path through (a config file, a dataset folder to send, a sampling model), these
routes do the same, through `Hooks.config_path_guard` (kinds `load` and `dataset`) like `draft/load`.

Kept as the classic page has it, flagged for the owner's call: a phone can turn on Render on this PC (it uses the
picked GPUs of this PC until turned off) and can name a dataset folder of this PC to upload (the inventory is listed
and confirmed first).

## The queue

- `GET /fleet/queue` -> `{"paused", "waiting": [{"id", "job", "instance" (pinned), "group", "race_rows", "steps",
  "preset", "set", "push", "label", "refused_by", "sent_to", "uncertain_on", "send", "position"}], "starting",
  "recent" (errors redacted), "instances": [{"id", "label", "gpu", "dph", "state", "accept", "own_queue",
  "queue_stopped": null | {"job", "error"} (the run that could not start and paused the instance's own queue)}],
  "by_instance": {"any": [ids], "<instance id>": [ids]}, "looking", "looked"}`.
- `POST /fleet/queue/pause`, `POST /fleet/queue/resume` -> the queue again (`Fleet.queue_edit`).
- `POST /fleet/queue/clear` `{"confirm": true, "expect": n, "start_key"}` -> `{"cleared": n, ...queue}`. Runs already
  sent keep going.
- `POST /fleet/queue/entries/{id}/move` `{"delta": n != 0, "start_key"}`; `.../remove` `{"start_key"}` -> the queue.
  409 `refused` when the run is not waiting any more.
- **Add, step 1** `POST /fleet/queue/plan` `{"source": "draft" | "run" | "file", ...}` writes nothing:
  - `draft`: `{"id", "rev"}` of the settings draft (`Draft.config_checked`; 409 `changed` for another rev);
  - `run`: `{"run": <Fleet record key>}`, the settings on record (planned with `local="refuse"`: an instance wrote them,
    so a path of this PC in them is refused with the classic text, 409 `refused`; type it under `set`);
  - `file`: `{"path"}` a config file (YAML or JSON, `rulz_fleet.load_config`; 400 `config`);
  - common: `"job"?` (default: the draft's or file's job name), `"set"?` (list of `KEY=VALUE`, or one text), `"instance"?`
    (pin to one instance that is in the fleet), `"push"?` (up to 8 dataset folders of this PC to send first), `"split"?`
    true with `"parts"?` (0: one per enabled instance, as the classic Add) for a race (`Fleet.plan` refuses a
    non-race, a relay, repeated names, fewer than two parts).
  - Answer `{"plan", "entries": [{"id", "job", "instance", "group", "race_rows", "steps", "set", "push", "uploads"}],
    "uploads": [{"path", "size", "kind"}], "upload_bytes", "upload_text", "needs_confirm", "uploads_hash"}`. The
    uploads are `rulz_fleet.uploads_of`: the files and folders of this PC the settings name beyond the folders the person
    named to send. The plan is kept 30 minutes (16 at most) in memory.
- **Add, step 2** `POST /fleet/queue/add` `{"plan", "uploads_hash"?, "confirm_uploads"?: true, "start_key"}`: with
  `needs_confirm` the confirm and the plan's `uploads_hash` are required (409 `confirm_uploads`, nothing asked of an
  instance); then `rulz_fleet.check_entries` (the instance's own dry run, as the classic Add; 409 `refused`, or 502
  `unreachable` with no instance text) and `Fleet.enqueue(entries=...)` with exactly the planned entries.
  - 409 `plan_gone` for a plan that was used or expired (plan again). Answer
    `{"queued": [ids], "entries", "notes", ...queue}`. A refused check keeps the plan, so a new press retries it.
- `POST /fleet/instances/{id}/accept` `{"accept": bool}` -> `{"id", "accept"}` (`Fleet.set_instance`; 409 for an
  instance not in the fleet).

## Render on this PC (the helper: `rulztrainer.renderhelper_ctl`, `Hooks.render_helpers`)

- `GET /fleet/render` -> `{"gpus": [{"index", "name", "total_gb", "free_gb"}] (the last listing; nothing is run),
  "quants", "instances": {"<id>": {"running", "word", "icon", "level", "text", "gpu_name", "gpus"}}}`.
- `POST /fleet/render/gpus` -> `{"gpus", "error"}`: asks this PC again (the helper's own `--list-gpus` child; no model).
- `POST /fleet/instances/{id}/render` `{"on": false}` or `{"on": true, "confirm": true, "gpus": [index...], "model"?,
  "quant"?}` -> `{"id", ...view}`. 409 `no_gpu`, `refused` (a GPU another helper uses), `busy`; 400 without the confirm.
  503 when `Hooks.render_helpers` gives none.

## Automatic downloads, watches, events

- `GET /fleet/downloads` -> `{"download": {kind: mode}, "every", "kinds", "modes", "states_modes", "folder", "going":
  [{"run", "job", "instance", "kinds", "state", "manual", "files_done", "files_total", "bytes_done", "bytes_total",
  "speed", "error"}]}`.
- `PUT /fleet/downloads` `{"modes"?: {kind: off|end|during (states also auto)}, "every"?: seconds >= 30, "run"?:
  <record key>}` (`Fleet.set_download`; `run` sets that run's own rules, and not with `every`) -> the same as GET. 409
  `refused` for a kind or mode the Fleet does not know.
- `GET /fleet/watches` -> `{"watches": [{"id", "metric", "op", "value", "job", "instance", "repeat", "note", "by",
  "fired"}], "metrics": {"run", "probe", "machine"}}`.
- `POST /fleet/watches` `{"metric", "op": "above"|"below", "value", "job"?, "instance"?, "repeat"?, "note"?,
  "start_key"}` (`Fleet.add_watch`, `by` "new UI") -> `{"watch", ...list}`.
- `POST /fleet/watches/{id}/remove` `{"start_key"}` (one watch; "all" is 404).
- `GET /fleet/events?after=<seq>&last=<n, <= 200>` -> `{"events": [{"seq", "time", "kind", "instance", "job", "run",
  "group", "step", "total", "best", "avg_loss", "metric", "op", "value", "actual", "note", "error", ...}], "last_seq"}`,
  oldest first, texts redacted.

## Past runs

- `GET /fleet/runs?limit=<n, <= 500>&instance=&state=` -> `{"runs": [{"key", "job", "instance", "gpu", "state",
  "group", "step", "total", "avg_loss", "best", "best_step", "elapsed", "cost", "ended", "preset", "optimizer",
  "learning_rate", "network_type", "lora_rank", "downloaded", "error", "has_files", "downloading"}]}` (no folder path).
- `POST /fleet/runs/{key}/forget` `{"start_key"}` (`Fleet.forget_run`; the files stay; 409 while it goes).
- Many at once (since 4.149.0, Remove from the list on Runs with vast.ai rows ticked): `POST /fleet/runs/forget`
  `{"keys": [<=50 record keys], "start_key"}` -> `{"forgot": [keys], "failed": [text]}` (`Fleet.forget_run` for each;
  a run still going or not on record is left and named in `failed`; the page sends 50 at a time).
- Remove with downloaded files:
  - `POST /fleet/runs/remove-plan` `{"keys": [<=50 record keys]}` -> `{"runs": [{"key", "job", "instance", "folder",
    "mb", "skip" ("", "still going", "a download of it is going", "not on record")}], "total_mb", "plan_hash"}`;
  - then `POST /fleet/runs/remove` `{"keys", "confirm": true, "plan_hash", "start_key"}`: the plan is read again, a
    different hash is 409 `changed`;
  - each run not skipped goes through `Fleet.delete_run(key, expect_folder=<planned folder>)`: right before the move
    it re-reads the record's folder (the state lock held only for that read, not during the move) and refuses unless
    it equals the planned one (then that run is in `failed`);
  - otherwise `delete_run` is as it was (record dropped, downloaded folder to the Recycle Bin, a folder outside the
    downloads root left alone) -> `{"removed": [{"key", "job", "mb", "binned", "had_files"}], "failed": [text],
    "binned_mb", "deleted_mb"}`.
- `POST /fleet/runs/{key}/download` `{"kinds": [logs|probes|samples|maps|best|loras|states], "start_key"}` (`states`
  alone; 409 for a gone instance) -> `{"job"}`: `Fleet.pull_now` runs in the background; the download's progress is in
  `/fleet/downloads` `going`.
- `POST /fleet/runs/{key}/report` `{"start_key"}` -> `{"job"}`: downloads what the folder lacks (logs always, probes,
  maps; a gone instance or a failed download does not stop it) and writes the report with `rulztrainer.runreport`;
  409 `busy` while that run's report is being made. The finished job's `result` is `{"files": ["image", "pdf"],
  "note"}`; `GET /fleet/runs/{key}/report/image|pdf` is the newest file as a download (404 if none).
- `GET /fleet/jobs`, `GET /fleet/jobs/{id}` -> `{"id", "kind": "download"|"report", "run", "state":
  "going"|"done"|"failed", "message", "result", "started", "ended"}` (the last 50 kept in memory).

## Wiring (done)

1. `api.py`: `from . import fleetroutes` and `fleetroutes.register(api, ui, json_body=json_body, no_store=NO_STORE)` before
   the catch-all route.
2. `state.py` `Hooks`: `render_helpers: Callable[[], Any] | None = None  # webui.render_helpers (None on an instance)`;
   `webui.new_ui_hooks`: `render_helpers=(render_helpers if VAST_INSTANCE is None else None)` beside `fleet=...`.
   (`fleetroutes` reads it with `getattr`, so nothing breaks while it is missing: the render routes answer 503.)
3. Nothing in `security.LOCAL_ONLY_ROUTES`. The live topics `fleet` and `vast.credit` are S1's.
