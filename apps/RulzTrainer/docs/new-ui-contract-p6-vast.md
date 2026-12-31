# New UI contract, phase 6 slice S2: money and instances (`/api/v1/vast`)

Server: `rulztrainer/app/vastroutes.py` (routes) and `rulztrainer/app/vastmodel.py` (plain functions). Tests:
`tests/test_app_vast_routes.py`. The general rules are in
`docs/new-ui-contract.md`.

## General

- Mounted only on a PC. On a vast.ai instance (`Hooks.instance` gives one) none of these routes exist (the catch-all
  answers 404) and nothing is registered as local-only.
- The services come from `Hooks.vast` (a `vastroutes.VastHooks`; webui builds it with
  `vastroutes.from_services(vastui.SERVICES, vastui.WATCH)`). Without it every route answers 503 `vast` (local-only
  routes still answer 403 `local_only` to a remote browser first). `GET /vast/account` answers
  `{"available": false, "why", "local", "key": null}` instead of 503.
- No API key ever: the answers say only whether there is one (`key: bool`). Every text from vast.ai, an instance or a
  service is passed through `vastmodel.safe_text` (addresses, `key=value` secrets, long hex/token strings, paths and
  user@host are hidden). Instance answers never carry `ssh_host`, `ssh_port` or `public_ip`.
- Errors are `{"error": code, "message"}`. Codes from rulz_market keep its `kind` (`busy`, `gone`, `price`, `bid`,
  `ssh`, `ignored`, `reserved`, `refused`, `machines`, `no-key`, `auth`, `client`, ...); network-type kinds
  (`network`, `server`, `unreadable`, `rate`) are 502. `no_key` 409: the PC has no vast.ai key.
- Every POST/PUT/DELETE needs the page token (api.py). Actions that change something take `{"confirm": true}` (400
  without it).
- **Local-only** (this PC's browser only; 403 `local_only` otherwise, registered in `security.LOCAL_ONLY_ROUTES`):
  `POST /vast/rent`, `POST /vast/instances/{iid}/start`, `POST /vast/instances/{iid}/destroy/check`,
  `POST /vast/instances/{iid}/destroy`, `POST /vast/ssh-key`.
  - Everything else (stop, reboot, update, remove from the Fleet, machine lists, prefs, spend settings, intent
    check/dismiss) is allowed from other devices, as on the classic page.
  - GET answers carry `local` so the page can grey local-only buttons with the reason "Only from a browser on this
    PC."
- **Start keys**: `start_key` (8-80 of `A-Za-z0-9_-`, a new one per press) on rent, start, destroy, reboot,
  fleet-remove and ssh-key add (400 without it).
  - A repeat of a key gets the first answer with `"repeat": true` (24 h); the same key for another action/body is 409
    `start_key_reused`; a repeat while the first is on its way is 409 `in_progress`.
  - Rent keys also survive a restart (below) and are kept a week. A start key is valid for one press only: make a new
    one for each press, never reuse one for a later action.

## Account and spend

`GET /vast/account` (no call to vast.ai: the account watch's last read)
```
{"available", "why", "local", "key", "credit", "hours_left", "empty_at",
 "burn": {"per_hour", "running", "stopped", "gpus", "disks", "running_per_hour", "stopped_per_hour"},
 "error", "read_at", "alerts": [{"id", "text", "at"}], "intents": [Intent], "traffic_note"}
```
`POST /vast/account/refresh` reads the account now (one call), then answers as GET.
`POST /vast/alerts/{iid}/dismiss` hides a stop alert.

`GET /vast/spend?refresh=0|1` (the ledger; vast.ai's billed charges at most every 15 min, `refresh=1` forces)
```
{"periods": [{"name": "Today"|"Last 7 days"|"Last 30 days", "days", "estimated", "billed"}],
 "instances": [{"id", "label", "gpu", "estimated", "billed", "idle", "stopped", "training", "idle_hours"}],  // 7 days
 "runs": [{"key", "job", "instance", "cost", "start"}],                                                      // 30 days
 "lines": [sentences], "billed", "charges_error", "settings": {"daily_budget", "low_hours"}, "alerts_note"}
```
`PUT /vast/spend/settings {"daily_budget"?, "low_hours"?}` (numbers >= 0, 0 = none) -> `{"settings", "alerts_note"}`.
`alerts_note` says it in words: these are alerts (a notification once), not a cap; nothing is stopped or refused.

## Instances

`GET /vast/instances` (`?fresh=1` reads the account now first, at most once per 5 seconds for the whole server; the page
uses it while it waits for a new rental)
```
{"available", "local", "key", "read_at", "error", "fleet_error", "machines_error", "intents": [Intent],
 "instances": [{
   "id", "label", "status", "actual_status", "intended_status", "gpu_name", "num_gpus", "dph_total",
   "storage_per_hour", "disk_gb", "billing", "per_hour", "started", "geolocation", "min_bid", "is_rulz", "ours",
   "machine_id", "host_id", "up", "stopped", "on_account", "left_account",
   "in_fleet", "fleet": null | {"state", "accept", "error", "age",
                                "run": null | {"job", "stage", "step", "total", "running", "eta"},
                                "trainer": {"version", "commit"}, "newer": null | {"version", "behind"},
                                "updating", "update", "disk_free_gb", "disk_total_gb",
                                "queue_stopped": null | {"job", "error"}},
   "mark": "" | "favorite" | "ignored", "stopping", "send": null | {"id", "job", "state"},
   "update_job": null | {"state": "going"|"done"|"failed", "message", "started", "ended"},
   "actions": {"stop", "start", "destroy", "reboot", "update", "remove_from_fleet", "favorite", "ignore"},
   "local_only": ["start", "destroy"]}]}
```
Rows come from the account watch (billing first), joined with `Fleet.overview()`; Fleet instances no longer on the
account are listed with `on_account: false`. `actions.start`/`destroy` are already false for a remote browser.

`left_account` (4.142.0) is true only for such a row when the account's list can be believed on it: the watch has a
key and a whole read with no error, made `LEFT_AFTER` (120) seconds or more after the instance joined the Fleet
(`added` on the Fleet's overview line). With no key, before the first read, after a failed read (the old list is kept)
or just after a rental it is false, and the instance may well be alive.

- `POST /vast/instances/{iid}/stop {"confirm": true}` (any device): `Market.stop` (re-reads, stops that id), then the
  stop is followed (SendManager.follow_stop, else the account watch's follow; loud alert after 10 min).
  -> `{"ok", "id", "requested_at", "message"}`.
- `POST /vast/instances/{iid}/start {"confirm": true, "start_key", "shown": {"status", "dph_total"}}` (local only):
  the instance is read from vast.ai again; a different status or price -> 409 `changed` (nothing started). Then
  `Market.start` and `SendManager.clear_stop`. -> `{"ok", "id", "started", "message"}`.
- `POST /vast/instances/{iid}/reboot {"confirm": true, "kill": bool, "start_key"}`: `Fleet.reboot`. A run going there without
  `kill` -> 409 `run_going`; other refusals 409 `refused`. -> `{"ok", "id", "killed", "message"}`.
- `POST /vast/instances/{iid}/update/check`: `Fleet.check_update` (ssh; nothing changes) ->
  `{"id", "plan": {"current": {"version","commit"}, "latest": {...}, "branch", "behind", "ahead", "changed_count",
  "changed": [<=6], "unfinished", "checkout", "up_to_date", "can_update"}}`.
- `POST /vast/instances/{iid}/update {"confirm": true, "discard": bool}` -> 202 `{"ok", "id", "state": "going",
  "message"}`; runs `Fleet.update_trainer` on the Fleet's lane for the instance (`submit(iid, "control", ...)`);
  progress in the instance's `update_job` and the Fleet's `updating`. A second one while going: 409 `in_progress`.
  An instance not in the Fleet: 404 `not_in_fleet` (checked before anything is started).
- `POST /vast/instances/{iid}/fleet-remove {"confirm": true, "start_key"}`: `Fleet.remove_instance` (its runs stay on
  record, nothing on vast.ai changes).
  - Since 4.142.0 a run on record as running there is closed as `lost` (`Fleet.settle_orphans`, no event): nothing
    looks at it any more, and Forget and Remove refuse a run that is still going.
  - A record left running by an earlier version is closed the same way by the next look, by the Runs list
    (`Relay.overview`), by `GET /fleet/runs` (the one write that read makes), and by Forget and Remove themselves.
  - It applies to an instance that is not in the Fleet's state, and to one marked gone whose record says running all
    the same; an instance that is off, out of reach or rebooting is left to the Fleet's own rules, and nothing is
    closed while the state file cannot be read.
  - In the page (4.142.0): the entry is in the card's menu, named *Remove from this list* for a card whose instance is
    not on the account (`leftover` in `gpusModel.ts`: `on_account` false, `left_account`, `in_fleet`,
    `actions.remove_from_fleet`; without `left_account` the card keeps the plain *Remove from the Fleet*); such a card
    also says why it is listed and has that button on it, and its dialog says that nothing changes on vast.ai.
  - Before 4.142.0 the menu never drew this entry or *Favorite this machine*: `PopMenu` drew an entry marked `sep` as
    its dividing line alone. `menuRows` in `ui.tsx` now draws the line and then the item.
- Destroy, two steps (local only):
  1. `POST /vast/instances/{iid}/destroy/check` reads the instance from vast.ai now -> `{"instance": {"id", "label",
     "machine_id", "gpu_name", "num_gpus", "status", "per_hour", "ours", "disk_gb"}, "refusals": [{"code", "text"}],
     "warnings": [{"code", "text"}], "confirm": token | null, "expires_in": 600, "message"}`.
     - Refusals: `active_send` (a send under way to it), `test_running` (a LoRA test on it: this PC's tests, or the
       instance's own count in the Fleet's last look).
     - Warnings: `running_run`, `not_downloaded` (Fleet runs whose files are not downloaded), `not_ours` (not rented
       by this app), and `sends_unchecked` / `tests_unchecked` / `fleet_unchecked` when a check could not be made
       (never read as clear).
     - `tests_on_instance_unchecked` ("Could not check for LoRA tests running on the instance") unless the instance
       itself said none is running: the Fleet's last snapshot of it worked, is at most 5 minutes old and has
       `tests_running: 0` (no new ssh look is made). `confirm` is null while there is a refusal.
  2. `POST /vast/instances/{iid}/destroy {"confirm": token, "start_key", "acknowledged": [warning codes], "typed":
     "<iid>"}`: `typed` must be the id (400).
     - The instance is read again: a different machine or label than at the check -> 409 `changed`; an unknown/expired
       token (also after a restart) -> 409 `confirm`; a refusal -> 409 `refused`; a warning not in `acknowledged` ->
       409 `acknowledge` (with `warnings`). Then `Market.destroy` (its own re-read and success check). ->
       `{"ok", "id", "message"}`.

## Machines (shared favorite / ignored list)

`GET /vast/machines` -> `{"favorites": [Entry], "ignored": [Entry], "error", "note"}`, Entry
`{"machine_id", "gpu", "note", "added", "app", "dph"}`.
`POST /vast/machines/{mid}/favorite {"note", "gpu"?, "host_id"?, "dph"?}`,
`POST /vast/machines/{mid}/ignore {"note", "gpu"?, "host_id"?}`, `DELETE /vast/machines/{mid}/favorite`,
`DELETE /vast/machines/{mid}/ignore` -> `{"ok", "machine_id", "mark", "message"?}`.

Marking one way takes the machine off the other list (rulz_machines). An instance on the machine is not touched.

## Offers

`GET /vast/filters` -> `{"groups", "filters": [rulz_market.Filter.to_dict()], "defaults", "saved", "template",
"catalog": {"gpus", "countries": [{"code", "name", "region"}], "live"}}` (the schema the filter panel draws).
`PUT /vast/prefs {"filters"?, "template"?}` saves the search (market.json, shared with the classic tab). The after-run
choice is never set here.

`POST /vast/offers {"mode": "fit"|"all", "filters"?, "offset"?, "limit"? (1-200, default 50)}`
```
{"mode", "total", "offset", "offers": [Offer], "hidden" (ignored machines), "not_fitting", "machines_error",
 "filters" (what was searched), "template": {"key", "name", "current"}, "margin": 0.15,
 "needs": null | {"family", "vram_gb", "disk_gb", "unknown", "basis", "block_swap"}}
Offer: {"id", "machine_id", "host_id", "gpu_name", "num_gpus", "gpu_ram_gb", "gpu_total_ram_gb", "dph_total",
        "storage_dph", "min_bid", "dlperf", "dlperf_per_dollar", "tflops", "tflops_per_dollar", "reliability",
        "inet_up", "inet_down", "inet_up_per_gb", "inet_down_per_gb", "cpu_name", "cpu_cores", "cpu_ram_gb",
        "disk_bw", "disk_space", "cuda", "driver", "geolocation", "country", "verified", "datacenter", "static_ip",
        "duration_days", "type", "rentable", "favorite", "disk_gb", "can_rent", "why_not",
        "fit": null | {"level": "ok"|"unknown", "text"}, "recommended", "within_margin"}
```
- `fit`: the settings draft decides (`ui.draft().config()`; 409 `invalid` when a setting is invalid).
  - Its needs are laid over the saved filters: disk at least `needs.disk_gb` (models 60 GB, or the family's bf16
    transformer + 20 GB of encoders when bigger, + 20 GB to work), one GPU, RAM per GPU from the whole GB under the
    smallest card the Guide's memory table (`guide.block_swap_fit`, with the draft's block swap) fits the run on.
  - Each offer is then checked against its own card; those that do not fit are left out (`not_fitting`).
  - Favorites first, ignored left out, the 15% rule marked: `recommended` is the offer `rulz_market.pick_offer` takes
    among the fitting ones, `within_margin` is true/false on each favorite (at most 15% dearer than the cheapest
    listed), null on others.
  - When the memory cannot be worked out (fine-tune, more than one GPU, race, SDXL, Wan 2.2 A14B, MiniMax H3, or no
    card up to 200 GB) `needs.unknown` says why, the saved filters plus the disk are searched and every offer's fit is
    `unknown`; nothing is `recommended`.
- `all`: the filters given (else the saved ones), favorites first, ignored left out; `fit` null.
- Every offer served is kept server-side for 30 minutes: a rent takes the server's copy.

## Rent

`POST /vast/rent/preview {"offer_id", "bid"?}` (any device) ->
`{"offer", "disk_gb", "price_per_hour", "per_day", "bid", "min_bid", "credit", "burn_per_hour", "hours_after",
"warnings", "ssh": "missing"|"on_account"|"not_on_account"|null, "templates": [{"key", "name", "current"}],
"template", "templates_error", "intents", "blocked": [reasons], "can_rent", "local", "billing_note"}`.
409 `search_again` when the offer is not from a recent search.

`POST /vast/rent {"confirm": true, "start_key", "offer_id", "price": <price per hour the confirm showed>, "template":
"builtin"|<key>, "bid"?, "disk_gb": <the preview's disk_gb>}` (local only). `disk_gb` is required (400): the
offer cache is shared by every browser of this PC, so a search elsewhere may have put another disk on the offer;
when it differs the answer is 409 `search_again` with the current `disk_gb` (show the preview again).
- 200 `{"state": "rented", "rental": {"id", "label", "price", "real_price", "price_over", "note"}, "message"}`
- 202 `{"state": "pending", "label", "message"}`: vast.ai gave no clear answer; the rent may exist. Its intent is
  settled in the background (the sends loop, `Market.settle`) and no other rent is possible until then (409
  `rent_open`).
- 409 `rent_open` `{"error", "message", "open": {"label", "state", "gpu_name"} | {"press", "state"}}`: another rent
  has no known outcome yet (an intent of the Market, also one from the classic page, or another press still on its
  way): nothing was sent or recorded.
  - A repeat of that same press (same `start_key`) is answered as usual. Checked under the record's lock before
    `Market.rent`, so two different presses at once cannot both rent. The page should show the open rent
    (`GET /vast/rent/intents`) with Check / Dismiss.
- 409 `price_changed` (the price is not the server's copy), `search_again`, `template`, or rulz_market's definite
  refusal (`price` with `new_price`, `bid` with `min_bid`, `gone`, `ssh`, `busy`, `ignored`, ...): nothing was rented;
  not kept.
- 502 `{"state": "unknown"}`: something failed after the request may have gone; never sent again for that key.
- Dedupe that survives a restart: the key's hash is written (fsynced) to `app_rent_keys.json` in the Market's folder
  before `Market.rent` is called, with its answer once known; the rent's note carries `new UI rent <hash12>`.
  - A repeat (also after a restart, before any search) of a settled press (rented, or its intent dismissed here) gets
    the kept answer; an open one (begun, pending, unknown) is looked up again by its mark: 200 once the rental is
    found, 202 while its intent is open, else 502 `unknown`. It is never sent again.
- Before a new press, every other open press is looked for by its mark: a rental found settles it; one with no
  rental, no intent and not running here left no trace (the Market writes its intent before sending), so it settles
  as `unknown` (only its own repeat gets that answer) and does not block renting.
- 503 `rentals_unreadable`: the app's rentals.json cannot be read, so nothing was rented.
- Open presses are never dropped from the record; settled ones go after a week (or the oldest first past 500). When
  500 open presses are kept, a new rent is refused: 503 `rent_keys_full` (check or dismiss the rents being
  checked).

`GET /vast/rent/intents` -> `{"intents": [Intent]}`, Intent `{"label", "state": "sending"|"checking"|"unresolved",
"gpu_name", "num_gpus", "price", "disk", "created", "message"}`.
`POST /vast/rent/intents/{label}/check` -> `{"found": true, "state": "rented", "rental", "message"}` or
`{"found": false, "message"}`. `POST /vast/rent/intents/{label}/dismiss` (Market's rule: only once checks ended or
after ten minutes and a check) -> `{"ok": true}`.

## ssh key

`GET /vast/ssh-key` -> `{"state", "local"}`. `POST /vast/ssh-key {"confirm": true, "start_key"}` (local only): puts this PC's
public key on the account; also takes `start_key` -> `{"added", "state", "message", "repeat"}`.
