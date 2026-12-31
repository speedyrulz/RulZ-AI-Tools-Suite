# Phase 6, slice S1: runs on vast.ai instances in the new UI (the relay; API contract)

`rulztrainer/app/remoterun.py` (the `Relay`, the fleet answers, the two action routes), with small branches in
`runs.py` (FleetRun, the canonical id rule), `runview.py` (a `fleet` run's answers go to remoterun), `runlist.py`
(live Fleet rows), `state.py` (`credit_topic`), `live.py` (two topics) and `api.py` (the relay, the gate, the file
route).

A run on a vast.ai instance has the id `fleet:<key>` (the Fleet's run key, `scripts/vast/rulz_fleet.py`). On a vast.ai
instance itself (`VAST_INSTANCE`) there is no Fleet: no relay, no fleet routes, and both topics answer
`{"available": false}`.

## Where the data comes from (no ssh path of its own)

- The run's numbers (step, loss, eta, probes, cost...) come from the Fleet's own run record, which the Fleet's ticker
  (`webui.fleet_loop`) writes. The instance's state (`ok`, `polled`, the Trainer version) comes from
  `snapshots.json`, which the same ticker writes. Reading these is free (files only).
- **Capability**: `full` when the snapshot's `trainer.version` is at least 4.0.0 (`remoterun.RELAY_MIN_VERSION`),
  `old` when it is older or there is no version (only the summary is shown, with the note "Update the Trainer on this
  instance to see everything..."), `unknown` before the Fleet's first look.
- **Every answer from an instance is capped while it is read**: on a real route the relay runs the same ssh
  command as `rulz_remote.Remote.agent` through its own reader and kills it past the cap (16 MB a status, 2 MB a log,
  8 MB a listing) or after 120 s, before memory grows.
- **Richer data** (the full `status.json`, the log tail, the LoRA listing, one picture or LoRA) is asked for only
  while a page looks at the run (a status, log, pictures or saved request, or the run's live topics): the relay hands
  one job to the instance's Fleet lane `io` (`Fleet.submit(iid, "io", ("relay", key), ...)`), the lane downloads use,
  so it never runs beside a download on the same instance.
  - It goes through `Fleet.remote_for` (the Fleet's one route to the instance) and `Fleet.fetch`. A request never
    waits for it: it answers from what is kept, with the connection state.
  - A running run is asked again after 10 s at the earliest, an ended one after 300 s; failures back off up to 300 s.
- **Identity**: every lane job reads the trainer's `run_id` (`rulz_agent job <name>`) before and after its reads and
  compares it with the Fleet record's `run_id`.
  - A difference means another run took the job folder: nothing of it is shown (`identity: "mismatch"`, the note "This
    run's folder on the instance now holds another run...") and nothing is fetched.
  - A status with no `run_id` yet (a run's first seconds) counts as a mismatch too. A mismatch is checked again after
    60 s while the run is viewed, and clears as soon as a check matches. A record without a `run_id` is never asked
    about (`identity: "unknown"`, summary only).
- **Bounds on a status**: besides the 16 MB read cap, the copy kept per run is bounded when it is read: top-level
  lists keep their last 5000 items; nested lists and dicts keep their first 500; strings are cut at 4000 characters;
  depth stops at 6; at most 400,000 values in all (what is past a bound is left out). The cleaned status the answers
  use is made once per look and shared (each answer gets its own copy).

## Connection states (`remote.connection`)

| state | when |
| --- | --- |
| `live` | the relay's copy (or for an old instance, the Fleet's look) is younger than 60 s |
| `stale` | no copy yet, or an older one; `stale_since` is when it was taken (epoch seconds) |
| `unreachable` | the Fleet's last look failed (`ok: false`, `down`), or two relay jobs failed in a row |
| `instance_gone` | the instance is not in the Fleet any more, or is marked gone |
| `moving` | SaladCloud only: its machine was taken away, and no other one has the run yet (see "SaladCloud's runs") |

The table is the run page's (`/runs/{fleet id}/status`, `/log`: the relay's own looks, made while the page is open).

The Runs list's fleet rows and the `fleet` topic go by the Fleet's own looks at the instance instead (its ticker polls
every instance whether or not a page is open): `live` while the Fleet's last look worked and is at most 60 s old,
`stale` when it is older or there is none (`stale_since`: that look's time), `unreachable` when it failed
(`stale_since`: the last good look), `instance_gone` as above.

`stale_since` is only ever the time of a look that worked: null when no look of the instance ever worked (a snapshot
that is a failure itself has no agent fields beyond `ok`, `error`, `instance`, `polled`, `failed`). The run page's
`stale_since` follows the same rule.

A relay look that failed (unreachable, gone) after the Fleet's last look (good or failed) wins until the Fleet looks
again, however old the Fleet's last look has become.

## The fail-closed gate

`api.remote_gate` (a dependency of every `/api/v1` route): a `fleet:` id in the path `{run_id}` is refused with 404
`{"error": "run", "message": "Not available for a run on a vast.ai instance."}` unless `(method, route path)` is in
`api.REMOTE_ROUTES` (the Runs list itself reads only the connection state of its fleet rows, as above):

- `GET /runs/{run_id}`, `/status`, `/pictures`, `/log`, `/saved`, `/config`, `/files/{path}`
- `POST /runs/{run_id}/to-draft` (Continue from a pulled state, as before)
- `POST /runs/{run_id}/fleet/stop`, `POST /runs/{run_id}/fleet/ask`, `POST /runs/{run_id}/fleet/download`

A new route is refused for `fleet:` ids until it is added to the list (`tests/test_app_remote_runs.py` walks the route
table). `FleetRun.disk_folder()` stays `None` and its Run file operations stay empty: only `runview`'s explicit
`kind == "fleet"` branches and the routes above ask the relay.

Routes taking ids in the body (remove, compare, card, score, blind) find no folder for a `fleet:` id and get nothing
from the instance; Compare settings shows a fleet run's settings from the Fleet's own record on this PC
(`runview.config_answer`), nothing from the instance.

## GET /runs/{fleet id}/status

The usual status answer (`id`, `canonical`, `kind: "fleet"`, `state`, `interrupted: false`, `where`, `files`,
`status`, `record: null`, `activity: null`, `notes`) plus `remote`.

The instance's status.json is cleaned: only the keys the page reads are kept (`remoterun._STATUS_KEYS`: the
RunStatusData fields plus samples, saved, states, face_scores, region_watch, loss_watch...; any other key is left
out), a known key of an unexpected type is left out, list items of an unexpected type are dropped, and every string
that is not a job-relative path is redacted.

Log lines are redacted the same way (keys and tokens, user@host, IP addresses, absolute paths become `<token>`,
`<address>`, `<path>`, `[hidden]`).

```
"status": the instance's status.json (cleaned: paths job-relative, e.g. "samples/step000100_0.png", "folder"/"files"
          left out, lists cut to 5000) | null (old instance, unknown identity, no copy yet)
"remote": {
  "instance": 4242, "label": "...", "gpu": "RTX 5090", "trainer": "4.100.0",
  "capability": "full" | "old" | "unknown",
  "connection": "live" | "stale" | "unreachable" | "instance_gone" | "moving",
  "stale_since": epoch | null, "checked_at": epoch | null, "error": redacted text | null,
  "identity": "ok" | "pending" | "mismatch" | "unknown", "note": text | null,
  "queued": bool, "waiting_for_download": bool,          (a relay look waits behind a download on the lane)
  "summary": {"step", "total", "loss", "avg_loss", "lr", "eta", "elapsed", "stage", "cost", "best", "best_step",
              "last_probe", "losses": [[step, loss]...], "probes": [{step, face, body, combined, ...}], "error"},
  "history": "history:<id>" | null,                       (the Previous Runs record imported from this run)
  "download": null | {"state": "running" | "done" | "failed" | "refused" | "starting", "files_done", "files_total",
                      "bytes_done", "bytes_total", "kinds", "error", "manual"},
  "stop": null | {"state": "sending" | "sent" | "refused", "error": redacted text | null,
                  "reply": the agent's state ("stopping"...) | null, "at": epoch},   (the last Stop run from this PC)
  "ask": null | {"what": "save" | "sample", "state": "sending" | "sent" | "refused" | "unknown", "note": text | null,
                 "error": redacted text | null, "at": epoch},
                                       (the last Save now or Sample now from this PC; null once the run is not running)
  "actions": {"stop": bool, "download": bool}
}
```

`/log` answers `{"lines", "size": 0, "url": null, "console": null, "remote": {"connection", "stale_since", "note",
"log_error"}}`. `log_error` is null, or a redacted text saying why there are no lines while the connection is live (no
train.log yet, a log larger than the 2 MB the relay takes): show it instead of an empty log.

`/pictures` answers the usual shape with `"source": "remote"` (or `"none"`), each image with `"cached"` (already on
this PC) and a `url` under `/api/v1/runs/fleet:<key>/files/...`. `/saved` answers
`{"groups": [...], "states": [], "zips": {all null}, "comfyui": false, "remote": true}`, one group per LoRA with
`cached`. `/config` answers the Fleet record's config (`missing: []`).

## GET /runs/{fleet id}/files/{path}

Only `samples/<name>.(png|jpg|jpeg|webp|mp4|webm)`, `probes/<name>.(png|jpg|jpeg|webp)` and `<name>.safetensors` at
the top of the job folder; anything else is 404 without asking the instance.

- kept here: 200, the file with `Content-Disposition` (inline for pictures and clips, attachment for a LoRA),
  `X-Content-Type-Options: nosniff`, `Content-Security-Policy: sandbox`, `Cache-Control: no-store`.
- not kept yet: 202 `{"error": "pending", "message", "retry_after": 2, "queued", "waiting_for_download"}` with
  `Retry-After: 2`; it is fetched in the background. Ask again.
- failed lately: 503 `{"error": "failed", "message", "retry_after": 30}`.
- refused (old instance, identity, gone, over its size cap, not listed on the instance, cache off): 404
  `{"error": "run", "message"}`. A refusal from the instance (not listed, over its cap, cache off) is kept 45 s; the
  next ask after that asks the instance again (a file that appears later is then fetched).

Size caps: 64 MB a picture, 512 MB a clip, 4 GB a LoRA; checked on the listing before anything is written and again
while bytes come (the fetch is cut off when the instance sends more than it listed).

**The cache**: `<Fleet home>/relay_cache/files` (on a PC: `~/.rulz_vast/fleet/relay_cache`), never the downloads
folder: when the cache folder lies inside a downloads root (`Fleet.pull_roots()`) or holds one, the cache is off (the
file answers 404 "download the run instead") and eviction deletes nothing.

Files have opaque names (`sha256(key, path)[:40] + suffix`); limits 8 GB, 4000 files, 7 days (least recently used
first); eviction deletes only plain files with such names directly in `files/`. What an earlier process left is wiped
at the first fetch. Each kept file remembers the size and change time the instance listed for it.

When a later listing (the run's LoRA listing, every 30 s while it is viewed, or the listing of a fetch) shows the same
file with another size or change time, the kept copy is forgotten and the next ask fetches it again (a
`<job>_best.safetensors` written over).

## POST /runs/{fleet id}/fleet/stop

Body `{"confirm": true, "job": "<job>", "instance": <id>}`: the run's job and instance as the page showed them. The
server reads the record and the Fleet's state again; 409 `confirm` when they do not match (nothing done), 409 `state`
when the run is not running, the instance is gone, the job name is also an instance id, or another running run has the
same job name; 409 `busy` while a stop of it is on its way.

Then **202** `{"ok": true, "started": true, "message", "run": {"job", "instance", "label"}}` at once: the stop goes in
the background to the confirmed instance itself (its own route, `rulz_agent stop --job <job>`; never looked up again
by job name), once, never retried.

Its outcome is `remote.stop` of the status answer: `sending`, then `sent` (with the agent's `reply`) or `refused`
(with a redacted `error`, e.g. the agent refused because another job runs there now). Allowed from other devices (the
owner's phone), behind the page token.

## POST /runs/{fleet id}/fleet/ask

Body `{"what": "save" | "sample"}`: Save now or Sample now, once after the run's current step. The same checks as Stop
run but no confirm (nothing is lost by it): 409 `state` when the run is not running or not the only one of its name, the
instance is gone, or a stop is on its way; 409 `busy` while the last one is still being sent; 400 for another `what`.

Then **202** `{"ok": true, "started": true, "message"}`, and `rulz_agent ask <what> --job <job>` goes to the instance in
the background, once, never retried. The agent reads the trainer's `status.requests` there and refuses with the reason
(no sample prompts, not training its steps, a Trainer that does not know it). The page's buttons follow
`status.requests` of the relayed status. Allowed from other devices, behind the page token.

The outcome is `remote.ask`:

- `sent`: the instance took it. `note` is its own answer, which says when it is done (a full fine-tune saves at the end
  of its cycle). The 202's `message` only says that it is asked.
- `refused`: the instance said no, or there was no way in to it. `error` says why. Nothing was asked of the run.
- `unknown`: no answer (ssh's exit status 255, a timeout, an exception while it was sent). It may have arrived, and a
  second one would save or render again: `note` says to look for the new file first, `error` holds ssh's words.

## POST /runs/{fleet id}/fleet/download

Body `{"kinds": [...]}` (optional; default `["logs", "probes", "samples", "best"]`; any of
`logs probes samples maps best loras states`, `states` alone). `Fleet.pull_now(key, kinds)` in a background thread
into the Fleet downloads folder; 202 `{"ok": true, "started": true, "kinds"}`. 409 `busy` while a download of the run
goes, 409 `state` when the instance is gone, 400 for bad kinds.

Progress and the outcome: `remote.download` of the status answer. Allowed from other devices, behind the token.

## The Runs list

A Fleet run is a row with `kind: "fleet"`, `id: "fleet:<key>"`, the record row's fields (`where.place: "vast.ai"`,
`files: false`, `actions: {"again": false, "continue": <state pulled>, "queue_again": false}`) and
`"remote": {"instance", "label", "connection", "capability", "stale_since"}`. The list's `rev` leaves out a running
Fleet row's progress, `where` and `remote`: the `fleet` topic carries those.

## The canonical id rule (one row per run)

- While the Fleet record says `running`, `fleet:<key>` is canonical. A Previous Runs record imported from it (source
  `{"kind": "vast", "key": <key>}`) is left out of the list, and its own id answers with `canonical: "fleet:<key>"`.
- Once the run is not running and such a record exists that no longer says running, `history:<id>` is canonical:
  the list shows the record's row, and `fleet:<key>` answers with `canonical: "history:<id>"`. A record imported
  while the run ran still says running until it is imported again; until then the `fleet:` row
  (which has the run's real end) stays the run's (`runs.fleet_settled`).
- Without a record, `fleet:<key>` stays the run's id after it ended.

The imports themselves (`history.import_fleet_runs`) happen in the classic History tab and with Import old runs on
the new UI's Runs list.

## Live topics

- `fleet` (global, every 2 s, files only): `{"available": true, "instances": [{"id", "label", "gpu", "dph", "state":
  "running" | "idle" | "stale" | "unreachable" | "new" | "off" | "gone", "trainer", "capability", "age", "job",
  "error", "queue_stopped": null | {"job", "error"}}], "runs": {"fleet:<key>": {"state", "step", "total", "loss", "eta", "stage", "instance", "label",
  "connection", "capability", "stale_since"}}, "looking", "looked", "rev"}`; `{"available": false}` without a Fleet.
- `vast.credit` (global, every 10 s; the account watch's last look, nothing calls vast.ai): `{"available": true,
  "has_key", "checked_at", "error", "dollars", "per_hour", "hours_left", "empty_at", "running", "stopped", "alerts":
  [{"id", "text", "at"}], "stopping": [instance ids]}`; `{"available": false}` on an instance or without the watch.
- The run topics `run.status`, `run.log`, `run.images` work for `fleet:` ids (they compute the same answers as the
  routes, and a subscribed page is what keeps the relay asking).

## SaladCloud's runs

While SaladCloud is switched on (`saladcloud-plan.md`), `rulztrainer/app/saladruns.py` has a second relay, over SaladCloud's
own Fleet. Its runs answer on the same routes, with these differences:

- The key begins with `salad_` (`fleet:salad_<group name>-<run id>`), and vast.ai's with a number. The key alone picks the relay
  (`runs.Resolver`), so neither Fleet is asked about a run of the other. `remote.instance` is a text, `salad:<group name>`.
- `where.place` is `SaladCloud`; `detail` is the GPU and what the machine was billed so far.
- There is no Download now (409 `state`): the files come by themselves. A machine has one run and ends with it, so Stop does not ask
  whether another run has the same name.
- A run that has ended becomes a saved run by itself, about a minute after its end at the latest (`salad.Services.keep_ended`):
  `history:vast-<key>` with the source kind `vast`, as any imported run, so older versions read it too. `history.cloud_of(record)`
  says which cloud it was.
- Remove takes a `fleet:` run of SaladCloud that has ended (from the list only); with the files it says to wait for the saved run.
  What came from SaladCloud is never deleted with a run: it stays in the downloads folder. A run whose send still goes on is not
  removed (its files are on their way).
- `remote.machine` says what becomes of the machine: `ours` (its files come here, and this app ends it after the run), `ending` (it is
  being ended now, and no more files come by themselves), `ended`, `other` (made by hand or on another PC, or taken off the list: nobody
  here ends it, and only the best LoRA files come by themselves), or null when the records cannot be read. The page says so before a
  stop and beside the files. A run that has ended on an `other` machine becomes a saved run only once that machine is gone: until then
  its page is the way to the files there. `remote.alert`: what the user must know about the machine now, such as a stop that SaladCloud
  has not confirmed (null: nothing).
- **A run whose machine SaladCloud took away** goes on on another one, where it is a new run for the Fleet, with a new key.
  - Until that one has it, the run stays `running` under its old key, with `connection: "moving"`, its last status, `stale_since` (the last
    look at it), and `note` (what becomes of it). `actions.stop` is false, and Stop, Save now and Sample now answer 409 `state`.
  - The records are linked: the old one gets `moved: true`, and `moved_to: <new key>` when the run went on from a training state. The list
    and the `fleet` topic leave out records with `moved_to`. `/runs/{old id}/status` answers with the newest record, and its `canonical` is
    the new id, so an open page moves on to it. A run that began again from the start leaves the old record as a run of its own.
  - Only the last record becomes a saved run. One that was saved already, and goes on because its machine was lost before every file was here,
    is taken off the saved runs again (`history.import_fleet_runs`), and `/runs/history:…` of it is 404 from then on.
  - What the machine was billed (`where.detail`) stands on the newest record only: all of them are one order.
- One look of SaladCloud's list without the machine of a rental that goes on makes no run `lost` (`SaladFleet._list`): the rentals ask
  more than once before they give a machine up.
- Texts say "machine" where vast.ai's say "instance" (`saladruns.worded`, and `worded` in `remoteModel.ts` for the pages' own).
- The `fleet` topic has its runs under `runs`. Its machines are not in `instances`, which is where a vast.ai instance is chosen from.

## Redaction

Every error text from an instance, from vast.ai or from the Fleet (relay failures, stop and download refusals, record
errors in rows, the account watch's error and alerts) goes through `testroutes.redact` before it reaches an answer.

## Demo

`scripts/demo_runs.py build` writes a fake Fleet under `DIR/vast/fleet` (instances 4242 with Trainer 4.100.0 and 5150
with 3.9.2, a live run on each, a queued entry, snapshots) and the job folder instance 4242 answers from
(`DIR/vast/instances/4242/output/remote-live`: status, log, samples, probes, a saved LoRA).

`make_hooks(..., fleet=True)` (what `serve` uses) builds `scripts/demo_vast.DemoWorld`: `hooks.fleet` is a `DemoFleet`
whose instances answer as test_vast_send's `Machine` (the relay's reads of 4242's job still come from that folder; a
stop is accepted by the fake instance), `hooks.vast`, `hooks.send` and `hooks.render_helpers` are fakes over a made-up
vast.ai (see scripts/demo_vast.py), `hooks.vast_account` is the demo account watch, and `hooks.demo_spend` stays. With
`fleet=False` (the default, what the other tests use) all of them stay `None`.
