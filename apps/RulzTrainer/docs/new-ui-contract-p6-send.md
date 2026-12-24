# New UI, phase 6, slice S4: Send to vast.ai from Train (API contract)

Routes under `/api/v1/sends` (`rulztrainer/app/sendroutes.py`), over the classic `SendManager`
(`scripts/vast/rulz_send.py`, `docs/vast-send-contract.md` sections 7 and 10) that the classic send dialog uses. The
API re-presents it: the plan is `SendManager.preview`, the send is `SendManager.create`, progress is `sends()` /
`get()`, and cancel / retry / keep / set_after / dismiss are the manager's own.

Not mounted on a vast.ai instance (`VAST_INSTANCE`): those requests fall to the API's 404. Without the services
(`Hooks.send` None) the list answers `{"available": false, "why"}` and every other route 503 `unavailable` (local-only
routes still refuse a remote browser first).

Wiring (done, in `webui.new_ui_hooks`; without it every route answers 503):
`send=(_sendroutes.from_services(vastui.SERVICES, vastui.WATCH, __version__, warnings=start_warnings) if vastui is not
None and VAST_INSTANCE is None else None)` beside `vast=`; the demo needs a fake. `api.mount` registers the routes
after `vastroutes` (a rent-and-send takes its offer from vastroutes' offer cache, `ui.vast_state["offers"]`).

The sends loop (`vastui.sends_loop`, every 3 s) and the Fleet ticker start in webui's startup whichever page is open,
and the SendManager gets the process's one Fleet at import (`vastui.SERVICES.install(fleet=fleet)` in webui.py), so a
send moves on with only `/app/` open.

## Rules

- **Preview, then send.** The send names a preview. The preview's config snapshot is planned again; if the inventory
  hash moved, the answer is 409 `changed`. With anything to upload, the send needs `confirm_uploads: true` and the
  preview's `uploads_hash`.
  - The hash holds every file that goes up: each dataset folder's files (relative name, size, mtime; hidden files left
    out, as the plan leaves them out), each member of a reference set (path, name, size, mtime), and each model file
    (path, size, mtime, kind, whether it has a standard file), plus each zip's checked sha256. A file swapped for one
    of the same size, renamed, or added after the preview is caught at the send.
  - Files changed after the send was accepted, while the send waits to upload, behave as on the classic page: what is
    on disk at upload time goes up. That is not checked again.
  - A preview acts once. The press that sends takes it (an atomic take, before the key is written and create is
    called), so a second press or a replay with a new `start_key` gets 409 `preview_gone`, as does a preview older
    than 30 minutes. A clean refusal (nothing sent, started or rented) gives the preview back, so the user can try
    again. A 409 before the send (`changed`, `confirm_uploads`, `choose`, a price check and so on) does not use it up.
  - `create` gets the preview's model-link sources (`links`), so exactly the link versions the confirm showed are
    sent; Civitai and Hugging Face are not asked again after the confirm.
- **Local only** (`security.local_only`, registered in `LOCAL_ONLY_ROUTES`): `POST /sends/start`, `POST /sends/rent`,
  `POST /sends/{sid}/after/destroy`, `POST /sends/hf/login`, `POST /sends/hf/buckets`.
  - `POST /sends` works from any device, but only for a running instance. It answers 403 `local_only` for a stopped
    instance, and for `after: "destroy"` from another device.
  - Cancel, retry, keep, after (stop or leave) and dismiss work from any device, as on the classic page.
- **The origin rule.** When a send is made, the server records whether the request came from this PC
  (`app_send_origins.json` beside `sends.json`). The record is never changed afterwards.
  - A send of unknown origin counts as another device's. That covers sends made on the classic page, and a crash
    between the send and the record.
  - Changing after-run to destroy needs all of these:
    - a request from this PC;
    - a send whose recorded origin is this PC;
    - an instance this app rented (SendManager's own rule).
  - Changing to stop or leave works from anywhere.
- **Start keys.** Each send press carries a `start_key`.
  - The key's hash is written (fsynced) to `app_send_keys.json` before `SendManager.create` is called. The file uses
    vastroutes.RentKeys' format and writer.
  - A repeat, also after a restart, gets the first answer, with `repeat: true`.
  - The same key with another body is 409 `start_key_reused`. A repeat while the first press is still on its way is
    409 `in_progress`.
  - Each press stores a press id on its send (`SendManager.create(press=...)`, `"app:"` and the first 32 characters of
    the key hash; also in the key record).
    - A press that began and never answered is looked up by that id only, never by job name or time.
    - If no send carries it, the answer is 502 `unknown`, the send is never made again, and no send gets this press's
      origin: a send of the same job made by the classic page or another device keeps origin `unknown`. The pending
      (202) and `uncertain` (409) answers find their send the same way.
  - A clean refusal drops the key, so the same press may try again: a SendError, or a definite MarketError such as
    a price rise, a gone offer or a busy rent. A SendError raised after the send was saved (it may have rented or
    started) is never answered as "nothing sent": 409 `uncertain` with the send, the key kept.
- **Rent from Send** is `Market.rent` inside `create`:
  - the send is saved first;
  - the rent intent is written and fsynced before the PUT;
  - only one rent runs at a time, and none while an intent is open;
  - an uncertain answer leaves the send waiting, the sends loop settles it, and it is never retried;
  - the offer is the server's copy from vastroutes' last search (its price, disk, filters and template), never the
    browser's.
- **Redaction.**
  - Step texts, errors, warnings and results pass `vastmodel.safe_text`.
  - This PC's own paths are kept, minus addresses and tokens (`fleetroutes.scrub`).
  - A model link is shown by its pinned source (repo, commit, version), never as its address.
  - Hugging Face sign-in is a yes/no. Neither the token nor any vast.ai key ever reaches an answer.
- **Progress is polled.** `GET /sends` every 2 s while a send is on its way, as the classic sends card does. There is
  no live topic for sends.
- **Where to run.** The draft gains no vast.ai choice, because that would be a new draft side value in `draft.py`. The
  Send dialog reads the draft as it is (`{"id", "rev"}`).
  - It sends one run. A seeds run set is 409 `seeds`.
  - What matters only on this PC's GPUs (`SendHooks.warnings` = webui.start_warnings, as the classic `send_job`) is
    listed as warnings and does not block. So is a dataset with ignored areas (`ignore_masks`) that goes to an instance
    whose Trainer is too old to know them: it would train the painted parts too. The send itself is then refused
    (`SendError`) unless it has `update` true; one whose Trainer could not be looked at before stops at its `files`
    step, before any upload.

## Routes

### `GET /sends?active=0|1`

The answer is `{"available", "local", "runs_here", "sends": [send]}`, newest first, at most 50. `runs_here` says
whether this process holds `send.lock`.

A **send** has these fields:

- `id`, `job`, `created`, `instance`, `label`
- `after`: `stop` | `destroy` | `leave`
- `idle_minutes`
- `state`: `going` | `waiting` | `running` | `done` | `failed` | `cancelled` | `interrupted`
- `step`
- `steps`: a list of `{"key", "label", "state": waiting|going|done|failed|skipped, "text", "frac", "started",
  "ended"}`. The keys are `rent`, `boot`, `reach`, `setup`, `update`, `files`, `datasets`, `check`, `queue`, `run`,
  `download` and `after`, plus `cache` only when a Hugging Face zip dataset of the run saves its cache.
- `error`, `warnings`, `per_hour`, `rented`, `started`
- `run_id`: `"fleet:<record key>"` once the run exists on the instance. It opens the run page through S1's relay.
- `entry`
- `countdown`: seconds left before the after-run action, or null.
- `action`: `stop` | `destroy` | null
- `result`
- `origin`: `this_pc` | `other_device` | `unknown`
- `actions`: `{"cancel", "retry", "keep", "dismiss", "after", "destroy"}`
- `destroy_why`: present when destroy is not offered for a live send of a rented instance.

### `GET /sends/{sid}`

The answer is `{"send"}`. An id that is not valid, or no such send, is 404 `send`.

### `GET /sends/targets`

The answer has:

- `local`, `key`
- `instances`: a list. Each has `id`, `gpu_name`, `num_gpus`, `gpu_ram_mb`, `per_hour`, `dph_total`,
  `storage_per_hour`, `status`, `label`, `ours`, `is_rulz`, `free_gb`, `version`, `job`, `waiting`, `sends`,
  `selectable`, `needs_start`, `why` and `route`. `route` is `/api/v1/sends`, or `/api/v1/sends/start` for a stopped
  instance.
- `rent`: `{"available", "why", "offers_route": "/api/v1/vast/offers", "mode": "fit", "route": "/api/v1/sends/rent"}`
- `version_here`

A stopped instance is selectable only from this PC. Renting needs this PC and a vast.ai key. "Rent one that fits"
means listing `POST /api/v1/vast/offers {"mode": "fit"}` (S2), then previewing with `{"kind": "rent", "offer_id"}`.

### `POST /sends/preview`

The body is `{"id", "rev", "target"?}`. The target is `{"kind": "instance", "id"}` or
`{"kind": "rent", "offer_id", "bid"?}`.

The answer has:

- `preview`: an id, kept 30 minutes in memory, used up by the send that uses it.
- `expires_in`, `job`, `uploads_hash`, `needs_confirm`
- `datasets`: a list of `{"name", "path", "files", "bytes", "kind": folder|hf_zip, "source" (hf_zip: repo_type,
  repo_id, path, commit, size), "uploads"}`.
- `files`: a list of `{"key": "f<n>", "name", "path" (null for a link), "keys", "bytes", "kind" (file|folder|link),
  "standard": {"file", "repo"} | null, "source" (link: kind, name, size, repo_id, path, commit, version, file, model,
  base_model), "options": [{"key", "label"}], "default"}`.
- `changes`: a list of `{"key", "old", "new", "reason"}`.
- `blockers`: a list of `{"key", "path", "reason"}`.
- `notes`
- `datasets_upload_bytes`, `datasets_disk_bytes`, `files_bytes`, `link_bytes`
- `warnings`, `zip_notes`, `gpus`
- `target`: an instance target as in `/targets`, or `{"kind": "rent", "offer", "bid", "price_per_hour", "disk_gb",
  "can_send", "why", "route"}`.
- `upload_text`, `assumed_mbps` (a rent target also has `warnings`: vastui.rent_warnings with the plan's disk need)
- `after`: `{"options": [{"key", "label", "available", "why"}], "default", "idle_minutes", "timer", "note"}`.
  `timer` is what to say about the machine's own start-up timer, or null: `{"floor", "leave", "armed": {"text", "warn",
  "follows_idle"} | null}` (`docs/vast-send-contract.md`, section 14). A text with `{minutes}` in it follows the idle
  minutes: the page puts the larger of `floor` and the idle minutes there.
- `cost`: `{"per_hour", "disk_per_hour", "adds_per_hour", "credit", "burn_per_hour", "hours_now", "hours_after",
  "run_hours", "run_cost", "note"}`
- `bucket`: `{"default", "signed_in"}`
- `update`: `{"version_here"}`
- `can_send`, `local`

Nothing is sent, rented or written. Hugging Face is asked about the run's zip datasets, as the classic dialog does.
`run_cost` stays null until a step-time hook exists; the classic page has none either (`step_seconds=None`).

Errors:

- 400 `invalid`: a setting is invalid.
- 409 `changed`: another draft rev.
- 409 `seeds`
- 409 `search_again`: the offer is not in the cache.
- 404 `instance`

### `POST /sends`: send to a running instance, from any device

The body has:

- `confirm: true`
- `start_key`
- `preview`
- `uploads_hash`
- `confirm_uploads`
- `target`: `{"kind": "instance", "id"}`
- `choices`?: `{"f<n>": "upload"|"bucket"|"standard"}`
- `bucket`?, `bucket_confirmed`?
- `after`?: default `stop`
- `idle_minutes`?: 10 to 1440, default 60
- `update`?

A file with no choice takes its default (the standard file when there is one); otherwise the answer is 409 `choose`.
A bucket route needs `bucket_confirmed: true`, and the bucket is read from Hugging Face again here.

Answers:

- 200 `{"state": "sent", "send", "message", "repeat"}`
- 202 `{"state": "pending", ...}`
- 409 with one of these codes: `changed`, `blocked`, `confirm_uploads`, `choose`, `confirm_bucket`, `bucket`,
  `preview_gone`, `not_selectable`, `destroy`, `start_key_reused`, `in_progress`, or a manager refusal (`refused`, or
  the MarketError kind)
- 403 `local_only`: a stopped instance, or destroy from another device
- 409 `{"state": "uncertain", "send"}`: the send exists though create raised (look at it)
- 502 `{"state": "unknown"}`

### `POST /sends/start` (this PC only)

As `POST /sends`, plus `"shown": {"status", "dph_total"}`. The instance is read again first. If its status or price
moved, the answer is 409 `changed` and nothing is started. `create` also refuses a price more than 0.5% higher.

### `POST /sends/rent` (this PC only)

As `POST /sends`, with these differences:

- `target` is `{"kind": "rent", "offer_id", "bid"?}`.
- `price`: the price per hour the confirm showed. If the server's copy of the offer has another price, the answer is
  409 `price_changed` with `price_per_hour`.
- `template`?: `"builtin"` or a template key. The default is the template of the search that found the offer.

A refusal can carry `new_price` or `min_bid`. When vast.ai gave no clear answer, the answer is 202 pending: the send
waits for the intent.

### What changes on a send

- `POST /sends/{sid}/cancel` with `{"confirm": true, "instance_action": "keep"|"stop"}` (any device): before the run
  is queued; after that, 409.
- `POST /sends/{sid}/retry`: a failed send, from the failed step. It never rents or starts.
- `POST /sends/{sid}/keep`: after-run becomes leave, and the watchdog is disarmed.
- `POST /sends/{sid}/after` with `{"after": "stop"|"leave"}` (any device). `destroy` here is 400.
- `POST /sends/{sid}/after/destroy` with `{"confirm": true}` (this PC only). 403 `origin` unless the send was made from
  this PC.
- `POST /sends/{sid}/dismiss`: an ended send.

Every one of them answers `{"send"}`, except dismiss, which answers `{"ok", "id"}`.

### The Hugging Face bucket

- `GET /sends/hf/state?buckets=0|1`: `{"signed_in", "default", "buckets": [{"id", "private"}], "local", "error"}`.
- `POST /sends/hf/bucket` with `{"bucket": "owner/name", "save_default"?}`: `{"bucket", "exists", "private",
  "saved_default", "error", "warning"}`. This is the confirm step; the send checks the bucket again.
- `POST /sends/hf/login` with `{"token"}` (this PC only): `{"signed_in": true, "user"}`. The token is used once and is
  never answered, kept or logged.
- `POST /sends/hf/buckets` with `{"bucket", "confirm": true}` (this PC only): creates a private bucket.

The classic dialog's "Resume the queue" is the Fleet route `POST /api/v1/fleet/queue/resume` (S3).
