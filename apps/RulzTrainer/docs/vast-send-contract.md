# Rent and send: training on vast.ai from the PC's WebUI (contract)

RulZ AI Trainer on the user's PC finds and rents a vast.ai instance, shows credit and how long it lasts, and sends a
run there: datasets, local model files and settings go up, the run starts once everything is in place, results come
down, and the instance is stopped (default), destroyed or left running.

It builds on the existing Fleet (`scripts/vast/rulz_fleet.py`, `rulz_remote.py`, `rulz_agent.py`), which already looks
at instances, queues and dispatches runs, pushes datasets and downloads results.

Decided by the owner:

- after a run the default is **stop**, with destroy and leave running offered per run;
- model files that exist only on this PC are asked about per file (upload straight to the instance, or upload to a
  Hugging Face bucket and let the instance download it from there; a default bucket can be set, is confirmed each
  time, and is asked for when none is set);
- on-demand and interruptible can be rented, reserved is browse-only with a link to vast.ai;
- a real rental is tested by the owner, not by us (all tests use fakes; read-only API calls are fine).

App root: `apps/RulzTrainer/`. Python 3.10+, `scripts/vast/*` standard library only (PyYAML and huggingface_hub only
where a guarded import is stated). Only on the PC: nothing of this shows when `VAST_INSTANCE` is set.

## 1. Files

| File | Holds |
| --- | --- |
| `scripts/vast/rulz_market.py` (new) | vast.ai REST client, filter schema, offers, account, templates, rent / start / stop / destroy, rental records and rent intents |
| `scripts/vast/rulz_files.py` (new) | Getting one local file or folder onto an instance: resumable ssh upload, Hugging Face bucket route |
| `scripts/vast/rulz_send.py` (new) | `plan_send()` (what a config needs from this PC), `SendManager` (the job state machine, after-run action) |
| `scripts/vast/rulz_agent.py` | New commands `file-state`, `file-put`, `file-done`, `file-fetch`, `watchdog`; `files --what tree`; `snapshot` gains `watchdog` |
| `scripts/vast/rulz_proof.py` | What has to be on this PC before a workflow's machine is deleted (section 15) |
| `scripts/vast/rulz_remote.py` | `send(..., progress=None)` |
| `scripts/vast/rulz_fleet.py` | Named push items, push progress, the `sent` link from queue entry to run record |
| `rulztrainer/vastui.py` (new) | NiceGUI parts: `AccountWatch`, `MarketView`, `SendDialog`, send list. Takes webui.py's helpers as a `kit` object; never imports webui |
| `webui.py` | Hooks: Rent GPUs tab, credit chip, Run on control, send buttons, background loop |

State: `remote.STATE` (`~/.rulz_vast`, `RULZ_VAST_HOME`): `rentals.json` (+ `.lock`), `rent_keys.json` (start keys that rented, section 15), `sends.json` (+ `.lock`),
`send.lock` (who runs the sends), `send.rules.lock` and `send.rules.json` (what it knows, section 15), `filehash.json`, `market.json` (filters, template, defaults, default bucket).
Every write is atomic (`storage.write_json_atomic`, or the Fleet's way) under its `QueueLock`.

## 2. Money rules (none may be broken)

1. Only `Market.rent`, `start`, `stop`, `destroy` and `change_bid` change anything at vast.ai that bills (plus
   `add_ssh_key`, which changes the account). `rent`, `start`, `destroy`, `change_bid`, `add_ssh_key` are called only
   from a click whose dialog shows price and effect, or for `destroy`, also from the after-run action the user picked
   in the send dialog (rule 6), or for a workflow, within the approval its start dialog asked for (section 15). A restart of the WebUI, a resumed send, the Fleet, the CLI daemon never rent or start.
2. Rent has no idempotency key. Before the PUT an intent (unique label `rulz-trainer-<8 hex>`, offer id, price, send
   id) is written and fsynced.
   - The PUT is sent once, never retried, 429 included. A clear refusal (HTTP 4xx with a JSON body, or 200 with
     `success: false`) drops the intent.
   - Anything else (timeout, dropped connection, 5xx, unreadable, no contract id) leaves it "checking": all pages of
     `/api/v1/instances/` are searched for the label for 10 minutes; found -> adopted; not found -> "unresolved",
     shown with Check again and Dismiss.
   - While any intent is open no other rent is allowed. Intents left by a crash are settled the same way on start.
3. The price shown is the price rented: right before the PUT the offer is looked up again by `ask_contract_id` with
   the same `allocated_storage`; gone -> refused; `dph_total` more than 0.5% above the shown price -> refused with the
   new price. `cancel_unavail: true`. For interruptible the bid (per machine, GPU part, as vast's `bid_price`) must be
   >= the fresh `min_bid`; the shown total is bid + storage. After renting, the contract's real `dph_total` is read
   back and more than 2% above the shown one is reported on the rental.
4. Stop and destroy re-read the instance first (`GET /instances/{id}/`), act on that id only, and check
   `success`. Destroy: only for an instance whose id is in `rentals.json` as rented by this app and whose label still
   is the recorded one, or any instance of the account when the user clicks Destroy on it and confirms (the dialog
   names id, GPU, label, and that the disk with every dataset, model and run on it is gone for good).
   - A machine counts as gone only when its own page and the account's whole list both lack it. vast.ai's page can
     answer with no row for a machine that runs. So a destroy without a clear answer, and a stop that is followed, are
     done only then; a list that cannot be read proves nothing.
5. A failed setup (rented by the app for this send, never reached a started run) stops the instance, never destroys
   it, unless the user's after-run choice is "leave running". The message says so. (A workflow's machine that nothing was
   ever sent to is destroyed: section 15.)
6. After-run action, only for instances this app rented (for others the choice is "leave running" by default, stop
   offered, destroy not offered).
   - Executed by the SendManager when ALL hold: every send of that instance is over; a fresh snapshot (taken for this
     decision) is reachable and shows no job running, an empty queue and no LoRA test; no Fleet queue entry is waiting
     for, being sent to or uncertain on that instance; no download of it is going; its runs' final downloads finished.
   - Then a 3-minute countdown shown in the WebUI with **Keep running**; every condition is checked again at its end.
     With several sends the mildest choice wins (leave > stop > destroy; a workflow's hold is milder than all: section 15).
   - stop: if the final download keeps failing, the instance is still stopped (the disk keeps the files) and the
     message says the files are still there.
   - destroy: additionally requires that EVERY run of that instance on record which this app's sends started ended as
     "done", that no other run exists in its snapshot's job list, and that `files --what tree` of each run is fully
     present here (path and size, `pull_plan` empty). For a workflow's send a SHA-256 proof decides instead (section 15).
     - Anything missing, failed or unclear -> stop instead, with the reason.
     - `tree` = every file below the job folder except `state_*` folders, `remote_render/`, hidden files and `*.part`;
       the newest resume state is downloaded by the Fleet's own rule (`states_mode`), older ones are not.
7. Backstop for a closed PC: with stop or destroy chosen, a watchdog runs on the instance (section 6), and a timer in the
   machine's own start command guards it from its start-up until that watchdog does (section 14). Both only stop. A
   workflow's machine also has a limit of hours of its own (section 15).
8. Every API key, HF token, signed URL, template environment value and Jupyter token stays out of logs, events,
   exceptions shown in the UI, state files and command lines. Templates' and instances' `env` / `extra_env` are used
   only to recognise RulZ Trainer templates and are dropped right after parsing. Errors from urllib are rewritten.

## 3. `rulz_market.py`

`api_key()`: `VAST_API_KEY` > `~/.config/vastai/vast_api_key` > `~/.vast_api_key`; None when missing. Base
`https://console.vast.ai`, `Authorization: Bearer`, 20 s read timeout, 429 on reads retried with 1, 2, 4, 8 s.
`MarketError(message, kind, definite)`. `Api(opener=..., key=..., sleep=...)` is the only thing that talks HTTP.

### Filters
`FILTERS`: an ordered list of `Filter(key, group, label, kind, ...)` covering every control of vast.ai's search page
(checked against the live API on 2026-11-24; all of these are accepted by `POST /api/v0/bundles/`):

| Group | Controls -> API field |
| --- | --- |
| Top row | rental type: on-demand `ask`, interruptible `bid`, reserved `reserved` (`type`); number of GPUs any / 1 / 2 / 4 / 8 / 9+ (`num_gpus`); GPU model, several (`gpu_name in`); region (Planet Earth, North America, South America, Europe, Asia, Africa, Oceania) and single countries (`geolocation in`); sort |
| Disk | container size GB (`disk_space gte`, and `allocated_storage` = the same value so prices include it) |
| Reliability | `reliability2 gte` (percent in the UI) |
| Duration | `duration gte` (days in the UI, seconds in the API) |
| Machine options | secure cloud only (`datacenter eq true`); unverified machines (off: `verified eq true`); incompatible machines (off: `cuda_max_good gte` the template image's CUDA, `image_tag eq` the image, `direct_port_count gte 4`, `cpu_arch in [amd64]`); unavailable offers (off: `rentable eq true`); static IP (`static_ip eq true`); min CUDA (`cuda_max_good gte`); driver version (`driver_version gte`); Ubuntu version (`ubuntu_version eq`) |
| Price | $/hour min-max (`dph_total`); $/TFLOPS/hour min-max (client side: dph_total / total_flops); $/TB upload and download min-max (`inet_up_cost`, `inet_down_cost`, $/GB in the API) |
| GPU | GPU count min-max; total TFLOPS min (`total_flops`); per-GPU RAM and total RAM min-max GB (`gpu_ram`, `gpu_total_ram`, MB in the API, 1000 per GB with the 2% tolerance below); GPU RAM bandwidth (`gpu_mem_bw`); PCIe bandwidth (`pcie_bw`); NVLink bandwidth (`bw_nvlink`); DLPerf (`dlperf`), all min-max |
| Machine | CPU cores (`cpu_cores_effective`), CPU RAM GB (`cpu_ram` MB), CPU GHz (`cpu_ghz`), disk bandwidth MB/s (`disk_bw`), internet up and down Mbps (`inet_up`, `inet_down`), open ports (`direct_port_count`), all min-max |
| Also (CLI fields) | PCIe generation, GPU max power, has AVX, GPU fraction, machine id, host id |

A card sold as N GB reports a little under N*1000 MB or N*1024: a minimum of N GB is sent as `N*1000*0.98`.
`external eq false` always. `limit` 1000. Sorts (the site's nine): auto `score desc`, DLPerf/$/h
`dlperf_per_dphtotal desc`, DLPerf `dlperf desc`, TFLOPS/$/h `flops_per_dphtotal desc`, TFLOPS `total_flops desc`,
price up / down `dph_total`, video RAM `gpu_total_ram desc`, video RAM/$/h client side.

`default_filters()`: on-demand, 1 GPU, 200 GB, 98%, verified, 24 GB+ per GPU, 500 Mbps down, DLPerf/$/h.
`clean_filters(raw) -> dict` forces every value into range and drops unknown keys; `search_body(filters, template)`;
`client_side(offers, filters)`; `gpu_names(api)` and the country list come from a live wide search, cached a day, with
a built-in fallback list.

`parse_offer(raw) -> Offer|None` (dataclass; `None` for unusable rows): id, machine_id, host_id, gpu_name, num_gpus,
gpu_ram_mb, gpu_total_ram_mb, dph_total, dph_base, storage_dph, min_bid, dlperf, dlperf_per_dollar, tflops,
tflops_per_dollar, reliability, inet_up/down, inet_up/down_per_gb, cpu_name, cpu_cores, cpu_cores_total, cpu_ram_mb,
cpu_ghz, disk_bw, disk_space, disk_name, pcie_bw, pci_gen, gpu_mem_bw, bw_nvlink, cuda, driver, os_version,
geolocation, verified, datacenter, static_ip, ports, duration_days, mobo, rentable, type.

### Account
`account(api) -> {"credit", "instances": [...], "burn": {"per_hour", "running", "stopped", "gpus", "disks"},
"hours_left", "empty_at"}`. credit = `users/current` `credit` (+ `balance` when positive). An instance costs
`dph_total` per hour when `actual_status` is running or it is on its way there (`intended_status` running and
actual loading / created / scheduling / connecting), else `storage_total_cost` (per hour; else `storage_cost` $/GB/month
* disk / 730). `hours_left` None when per_hour is 0. Never includes traffic; the UI says so. `lasts(credit, per_hour)`.

### Templates
`templates(api)`: the account's own (`creator_id`), only those that set RulZ Trainer up: env names RULZ_* or a
PROVISIONING_SCRIPT containing `rulz` and `provision.sh`, or an image named rulztrainer. A script on GitHub (raw
files, gists) is read without its account's name, so another tool's `provision.sh` under an account called ...rulz...
is not counted (since 4.71.1; the same rule gives an instance its `is_rulz`).

Deduplicated by `hash_id`, newest first; `current: True` when its provisioning script is the suite's
`app/rulz-trainer` branch, older ones listed as "older setup". Default: the newest current one, else `BUILTIN` (the
payload of `create_template.sh`). Fields kept: id, hash_id, name, image, tag, disk, created, current. Nothing of `env`
is kept.

### Rentals
`Market(home, api, now)`: `.rent(offer, filters, template, disk, label_note, bid, send_id) -> rental`, `.settle()`,
`.rentals()`, `.start(id)`, `.stop(id)`, `.destroy(id, require_rental=False)`, `.change_bid(id, price)`,
`.instances()` (parsed v1 list with a fresh `is_rulz`, `status`, `per_hour`, `ours`), `.ssh_key_state()` (`missing` |
`on_account` | `not_on_account`), `.add_ssh_key()`, `.prefs()` / `.set_prefs()`.

Rent body: `{"template_hash_id", "disk", "label", "target_state": "running", "cancel_unavail": true}` plus `"price"`
for a bid; without a template the BUILTIN image / env / onstart / `runtype: "jupyter_direc ssh_direc ssh_proxy"`. A
CLI (`python scripts/vast/rulz_market.py search|account|templates|instances|rentals`) prints JSON, reads only.

## 4. `plan_send(config, root) -> SendPlan`

Walks a config (a race's per-configuration settings included) and returns, without touching the network:
- `datasets`: every folder the run reads: `dataset_dir` / `datasets[].path`, `reg_dir`, folders of references that lie
  in no other pushed folder. Each `{path, name, files, bytes}`; `name` is the folder name, made unique
  (`<parent>_<name>`, then `_2`) when two differ only by parent. Hidden files do not count or go.
- `files`: local model files and folders that the instance does not have: `transformer_file`, `transformer_file_2`
  (Wan 2.2 A14B's low-noise expert), `text_encoder_file`, `vae_file`, `tokenizer_path`, `model_path` when it is a
  local folder, `sample_model_path`, `turbo_lora`, `turbo_lora_2`, `sample_lora`, `training_adapter`, `resume_from`,
  `finetune_resume`, `resume_state`, `nlf_model`, `sam3_model`, `soup_files[]`, `noise_files[]`, `merge_loras[].path`
  (only each row's `path` is rewritten to the uploaded copy; its `strength` and `expert` are kept, and a merge LoRA is
  never a standard download), and any other path-valued option found in `TrainConfig` (list it in `PATH_KEYS`; a test
  fails when a new TrainConfig field whose name ends in `_file`, `_path`, `_dir`, `_files`, `_lora`, `_model`,
  `_state` or `_images`, a digit suffix such as `_2` included, is in neither `PATH_KEYS` nor `NOT_PATHS`).
  - The pictures go like the references (`face_refs[]`, `body_refs[]`, `sample_start_images[]`, `sample_end_images[]`,
    `sample_reference_images[]`, whose items each hold up to 2 paths separated by `;`, rewritten path by path).
  - Race rows count only in a race (`race: true`).
  - Each `{key(s), path, bytes, kind, standard}`; `standard` = what the instance would download instead when the
    setting is cleared (the family's own file of the same basename from `comfy_files` / the config tables), else None;
    Wan 2.2 A14B's two experts are standard only together. Default choice: `standard` when there is one, else
    undecided (the user must choose).
- `changes`: settings rewritten for the instance, with the reason: `output_dir` -> `output`, `models_dir` -> `models`,
  `cache_dir` -> "" when absolute, device names beyond the instance's GPU count -> `cuda:0`, `multi_gpu` off on a
  one-GPU instance.
- `blockers`: missing dataset folder, unreadable file, empty path, a model link that is not checked or cannot be used
  (section 12).
- A model link (`transformer_link`, section 12) is a `files` entry of kind `link`; it is registered in
  `rulz_plan.LINK_KEYS`, in neither `PATH_KEYS` nor `NOT_PATHS` (it is no path of this PC).
`apply(plan, choices) -> config` gives the config to send: dataset paths `datasets/<name>/...`, uploaded files
`models/sent/<digest12>/<name>`, standard ones cleared, changes made. Windows paths compare case-insensitively.

## 5. `rulz_files.py`

`digest(path)`: sha256, cached in `filehash.json` by (path, size, mtime_ns). Target on the instance:
`models/sent/<sha256[:12]>/<name>`; a folder: `models/sent/<tree digest12>/<name>/`. A file already there with the
right size and a `.ok` record is skipped.
- Model link (section 12): `fetch_from_link(remote, source, dest)` = `fetch_signed` with each address from
  `rulztrainer.modellink.signed_address(source)` on this PC.
- Straight upload: `file-state` says how many bytes of `<name>.part` are there; all the rest is appended over the stdin
  of one ssh connection (`put_command`: refused when the part is not exactly that long); a dropped connection asks again
  and goes on; `file-done` checks size and sha256, then renames. Progress callback (bytes handed to ssh, total) and
  cancel twice a second. Ended: ten drops without 64 MB more there, 15 minutes in which ssh takes nothing, or twice the
  file and 64 MB sent.
- Bucket route: `huggingface_hub` (guarded import, >= 1.0 with bucket support; a clear message otherwise).
  - `bucket_state(id)`, `buckets()`, `create_bucket(id, private=True)`, `upload(bucket, path, dest)` to
    `rulz-trainer/<sha256[:12]>/<name>`, skipped when the same size is there.
  - Then the PC asks `https://huggingface.co/buckets/<id>/resolve/<path>` without following the redirect (token on the
    PC only) and sends only the short-lived signed address to the instance on ssh stdin; `file-fetch` downloads it
    there detached, in ranges over 16 connections, resumable, then checks size and sha256.
  - A 401 / 403 asks the PC for a fresh address.
  - A host other than `huggingface.co`, `*.huggingface.co`, `*.hf.co`, `*.xethub.hf.co` or Civitai's download bucket
    (`civitai-delivery-worker-*.<hex>.r2.cloudflarestorage.com`, https only, section 12) is refused, at every redirect
    hop (`rulz_files.host_allowed` and the agent's `FETCH_PROGRAM.host_allowed` alike).
- Token: `HF_TOKEN` > `huggingface_hub.get_token()`. The WebUI can sign in (`huggingface_hub.login`), a password field
  that is cleared at once. Never sent to the instance.
All names on the instance are built from digests and a cleaned basename; every path is checked to stay below
`models/sent`.

## 6. Watchdog (instance side)

`watchdog arm --idle-minutes N` (default 60, 10..1440) starts a detached stdlib process from a copy written to
`output/_watchdog/watch.py` with `output/_watchdog/state.json` (pid, created, minutes).

Idle = a run was seen running since arming and now nothing runs, nothing waits in the WebUI's queue, no LoRA test
runs, no file or dataset is arriving and no other RulZ trainer on the machine has a live job (amendment 12: a
`.webui_*job.json` in a folder beside this install or in `/workspace`, or a run its race's `race.json` lists, whose
process lives), for N minutes on end.

Then it stops its own instance with CONTAINER_ID / CONTAINER_API_KEY (as `machine.stop_instance`), after marking
itself fired so that a restarted instance does not stop again. Arming checks with a read of its own instance that the
key works and answers `can_stop: false` otherwise. `watchdog disarm`, `watchdog status`;
`snapshot.watchdog = {armed, idle_since, minutes, fired}`.

A full disk does not hold it up. What it cannot write to `state.json` it keeps in memory, and it goes on counting and
stops the machine. A disarm or a new arm by the agent still wins. `snapshot.watchdog` then shows what was last written.
A rental gets this program once its copy of `rulz_agent.py` is updated and the watchdog is armed again.

The SendManager arms it when the run starts and again when a look finds it gone, and disarms it when the user picks
Keep running or a run is started there by hand with leave running.

## 7. `SendManager`

A send = `{id, job, created, instance or None, rental intent/label, plan, choices, config, after, steps, state, error,
entry, run}`; persisted after every change.

Steps: `rent` (skipped for an existing instance) -> `boot` (vast says running; 25 min) -> `reach` (ssh; 10 min) ->
`setup` (RulZ Trainer installed and its WebUI up; 45 min) -> `update` (only when asked: an older version there and
nothing running) -> `files` -> `datasets` -> `check` (the agent's dry run, after the uploads) -> `queue` (Fleet entry
pinned to the instance) -> `run` -> `download` -> `after`.

Each `{state: waiting|going|done|failed|skipped, text, frac, started, ended}`. Uploads and the checks run in one
worker per instance; the step machine is a `tick()` any test can drive with a fake clock, fake market, fake fleet. One
process runs it (`send.lock`); others show it.

A restart continues where it was; a step that was going starts again (all are resumable or idempotent; `queue` looks
for its entry id and the job on the instance first and never queues twice). `cancel(id)`: before `queue`: ends it,
leaves the files, asks (UI) whether to stop the instance when this app rented it. After: only through the Fleet
(Stop). `retry(id)` from the failed step. `keep(id)`: after-run becomes "leave".

Events go into the Fleet's event log (`send_failed`, `send_started`, `instance_stopped_after_run`,
`instance_destroyed_after_run`). A paused Fleet queue is reported on the send (it waits; the dialog offers Resume).
Dataset upload progress comes from the manager doing the push itself through `Fleet.push_datasets` before queueing
(the dispatch then finds the marks and skips).

## 8. UI

- **Run on** control (This PC / vast.ai) at the action bar of the Train, Dataset and Monitor tabs and on the Wizard's
  review page; one choice for the page, remembered per browser. With vast.ai the primary button reads **Send to
  vast.ai** (icon `cloud_upload`) and Add to queue is hidden. The footer also shows on the Dataset tab.
- **Send dialog**: (1) Where: running instances (GPU, $/hour, what runs there, free disk, version), stopped ones with
  **Start** (price, confirm), others greyed with the reason; **Rent a new one** opens the market dialog, and the
  picked offer returns here.
  - (2) What goes up: datasets with sizes, model files with a choice each (Upload to the instance / Via Hugging Face
    bucket / Use the standard file), the bucket line (confirm or enter, Change default), estimated upload time,
    settings that change.
  - (3) After the run: Stop / Destroy / Leave running, idle minutes. (4) Cost: $/hour, credit, time left including
    this instance, estimated run cost when the run's step time is known. One primary button: **Rent for $X/hour and
    send** or **Send**.
- **Rent GPUs** tab: credit strip, account's instances (Open on vast.ai, Start, Stop, Destroy), filters in
  collapsible groups, results table with sort and Rent, remembered filters, Reset, Reserved rows link to vast.ai.
- **Credit chip** in the header while anything is billed: `$11.44 · 14 h left`; amber under 6 h, red under 1 h.
- **Sends** list on the Fleet tab and in the dialog after sending: each step with progress, errors with Retry,
  Cancel, Keep running with the countdown.
Design: the RulZ AI Tools design guide's tokens through webui.py's existing theme classes; sentence case, no emoji,
one primary button per view, status always a word plus an icon.

## 9. Amendments (principal engineer's review; they override the sections above)

1. **Watchdog from the first contact.** It is armed at `reach` for every rental of a send whose after-run choice is
   stop or destroy (default 60 minutes).
   - (The install has to be there for it; until then, and before any contact at all, section 14's boot timer guards
     the machine.)
   - It also fires when no run has started and nothing arrived (no growing file below `models/sent` or
     `datasets/.rulz_incoming`, no running `file-fetch`, no provisioning) for the same N minutes.
   - The manager's looks touch `output/_watchdog/alive`; while that file is younger than 10 minutes and no run was
     seen yet, the early rule does not fire (a long upload from a working PC is fine).
   - `setup`'s 45 min, `queue`'s 30 min (counted only while the instance is idle and free for it) and `run`'s start
     are deadlines that fall under rule 5. A paused Fleet queue does not stop the `queue` deadline; the send says so
     from the start.
2. **It survives a container restart.** With supervisor there (`supervisorctl`, as provision.sh), it is a supervisor
   program (`/etc/supervisor/conf.d/rulz-watch.conf`, autostart, autorestart, `output/_watchdog/watch.py`); else a
   detached process.
   - After a restart of the container (booted differs) a run that was going counts as ended: idle counts from then, a
     paused queue does not keep it from stopping.
   - It is independent of `machine.AutoStop`; arming disarms nothing, but the manager reports an AutoStop that is
     armed there ("may stop the instance before the last download").
   - `can_stop: false`: the send goes on and shows a warning ("cannot stop itself: keep this PC on").
   - A send whose instance was interrupted (bid lost, host reboot) shows "interrupted", keeps watching, and when the
     instance is back with no run going it is `failed` ("continue it from the saved state with Retry on the instance's
     own page"), after-run falls to stop.
3. **Reserved.** Fleet instance field `reserved: <send id>`, set when the rental joins the Fleet and cleared when the
   send ends. `schedule()` gives a reserved instance only the entry whose `send` equals it. Unpinned entries do not
   count as waiting for an instance; pinned, sent_to and uncertain ones do. For an existing instance `reserved` is set
   only while the send uploads and queues.
4. **Transport.** `Remote.agent` pipes the program on stdin, so bytes cannot follow it.
   - `file-put` is not an agent command: the piece goes with `Remote.run` as a shell command
     (`[ "$(stat -c %s PART)" = OFFSET ] && cat >> PART`, everything quoted, in_folder), as `send()` does.
   - `file-fetch` gets its signed address in `SENT_CONFIG` (program text on stdin, nothing on the command line or on
     disk) and hands it to its detached child through a pipe.
   - `file-state`, `file-done` (long: sha256), `file-fetch`, `fetch-state`, `watchdog` have fitting timeouts; short
     ones go into `SHORT_COMMANDS`, all into `AGENT_COMMANDS`.
5. **Entry id = send id.** `plan`/`enqueue` accept an `id`; the send's id is the entry's id, saved before enqueue.
   A send matches its run only by the run record's `entry`, never by job name. A taken job name was refused in `check` until 4.140.0; since then the send takes the next free name there (and
   at `create`, for a name being sent or queued), before anything is queued: see new-ui-contract.md, "4.140.0: a
   taken job name is numbered".
6. **Start and bids.** A boot / reach timeout after a Start or a rent sends stop. Every stop the manager or a click
   sends is followed until vast no longer reports the instance running (2 min checks, 10 min), else a loud alert.
7. **Only the manager pushes.** The send's Fleet entry has `push=[]` and the final config, so an older looker can
   dispatch it. Named push items therefore live in `rulz_send.py` (it calls `remote.send` itself with the Fleet's
   mark and versioned-name rules) and `rulz_fleet.py` keeps its plain list.
8. **Reachable before rented.** Before the rent PUT: `ssh` on PATH, a local public key, and `ssh_key_state` ==
   `on_account`; otherwise refused with what to do. `remote.list_instances` uses the REST list when an API key is
   there (normalised to the CLI's shape: `extra_env` as a dict), falling back to the CLI.
9. **Destroy.** The agent gets `jobs --all` (every job folder, no limit) for the check; `output/_tests` non-empty ->
   stop instead. Choosing destroy forces every download kind to at least "end" and adds kind `tree`. Conditions also:
   not rebooting, not updating. A countdown restarts from the beginning after a WebUI restart.
10. **Gone and lost.** The rental joins the Fleet (`add_instance`) only once vast says running and ssh answers; until
    then the manager alone watches it. Discovery must not auto-add an instance whose label is an open rental of a send
    that has not reached that point. A run record "lost" is not final for a send while a look still shows the run.
11. **Disk.** `check` compares the free disk there with the bytes to come (+ 10%); the rent dialog warns when the
    container size is under models (the family's known download sizes when known, else 60 GB) + uploads + 20 GB.
12. **Other RulZ trainers on the machine** (2026-12-20, 4.157.0).
    - RulZ Music Trainer can be installed beside RulZ AI Trainer (`/workspace/RulzMusicTrainer`, also as a link) and
      train there; until then the watchdog, with this app closed, could stop the machine under a paid Music Trainer
      run.
    - Now a live job of another RulZ trainer counts as in use (`others_busy`, `observe()["others"]`).
    - The watchdog looks in every folder of `/workspace` and of its install's parent folder, once per real path and
      never in its own install (its own run stays `running`), at each `.webui_*job.json` (training, a race's runner,
      preparation, encode, ...) and, for a record with a `job_dir`, at the runs of `<folder>/<job_dir>/race.json`.
    - A record counts when it has no final `state` (refused, done, stopped or failed; only a race's runs carry one)
      and its pid lives and is no zombie, with the recorded `create_time` within 2 seconds; a record without
      `create_time` counts only when its process is a python one and its file was written during this start of the
      container (when that start time can be read: psutil, else `/proc`).
    - Anything missing, unreadable or of the wrong shape counts as nothing.
    - Such a job holds the watchdog as a LoRA test does (it resets the idle time, and after a stop that did not happen
      the wait for the next ask), but it is not "a run was seen": `seen_running` and `rebooted` stay as they were.
    - Still not counted: the Music Trainer's install and its uploads before its first job starts (its `models/sent`,
      `provision_music.sh`), and other work on the machine (section 14, "What it cannot do").
    - Without psutil the watchdog now reads `/proc/<pid>/stat`: a zombie is not alive, and a recorded create time is
      compared there too (its own run's included).
    - A machine gets the new program only when the app arms the watchdog again: at a send's first contact, when its
      minutes change, or when a look finds it gone.
    - With supervisor that arm restarts it (the program text changed); a detached watchdog that is still alive keeps
      the old program until it is started again.

## 10. As built so far, and the interface between the manager and the UI

`rulz_market.py`, `rulz_files.py`, `rulz_plan.py` (section 4's `plan_send` / `apply`) and the agent commands exist: read
their code and docstrings for the exact shapes. `rulz_send.py` offers (the UI uses only these and Market's):

- `SendManager(home=None, fleet=None, market=None, files=None, now=time.time, sleep=time.sleep)`; `hold()` / `release()`
  (the `send.lock`), `step()` for a loop (does nothing unless it holds; runs `market.settle()` and `tick()`), `tick()`.
- `preview(config, root, gpus=1) -> rulz_plan.SendPlan` (slow: file system; call it off the page's thread).
- `instances() -> [{"id", "gpu_name", "num_gpus", "gpu_ram_mb", "per_hour", "dph_total", "storage_per_hour", "status",
  "label", "ours", "is_rulz", "selectable", "reason", "free_gb", "version", "ignore_masks", "job", "waiting",
  "sends"}]`: vast.ai's list joined with the Fleet's last look. `ignore_masks`: whether the Trainer there knows
  ignored areas (null: not looked at yet). `create` refuses datasets with ignored areas for one that says false,
  unless `update` is on; the `files` step looks again. The Fleet's dispatch and the agent's `start`
  (`--ignored-areas`, or masks in the dataset there) refuse such a run too, so the queue gives it to the next
  instance. selectable: running RulZ Trainer instances, or ones that can be started (status stopped / exited; `reason`
  "stopped: starting it bills $X/hour").
- `create(job, config, root, *, instance=None, start=False, rent=None, choices=None, after="stop", idle_minutes=60,
  update=False) -> send`.
  - `rent = {"offer": Offer or row, "filters", "template", "disk", "bid"}`; exactly one of instance / rent.
    `choices = {path: {"how": "upload"|"bucket"|"standard", "bucket": "user/name"}}`.
  - Called from the click: renting (and starting, with start=True) happens inside this call, after the send was saved.
    Raises `SendError` / `MarketError` (kind "pending": the send exists and waits for the intent).
- `sends(active=False) -> [send]`, newest first; `get(id)`. A send: `{"id", "job", "created", "instance", "label",
  "after", "idle_minutes", "state": "going"|"waiting"|"running"|"done"|"failed"|"cancelled"|"interrupted", "step",
  "steps": [{"key", "label", "state", "text", "frac", "started", "ended"}], "error", "warnings": [str], "per_hour",
  "rented": bool, "run", "entry", "countdown": seconds or None, "action": "stop"|"destroy"|None, "result": text}`.
- `cancel(id, instance_action="keep"|"stop")`, `retry(id)`, `keep(id)`, `dismiss(id)` (an ended one), `set_after(id,
  after)`.
- `SendError(message)`.

## 11. Hugging Face zip datasets (kind `hf_zip`)

A dataset can come from a password-protected .zip or .7z in a (usually private) Hugging Face repo, one dataset per
archive (`rulztrainer/hfzip.py`). A link must end in `.zip` or `.7z`; the archive's kind is then read from its first
bytes (`is_7z`: the 7z signature), so everything below that says "zip" holds for a .7z too, with the 7z notes at the
end.

The source (repo type, repo id, file path, revision, and the checked size, sha256 and commit) is kept in
`datasets/.rulz_hf_zips.json`, with the unpack record (sha256 unpacked, `dataset_digest` of the folder right after);
the password only in `~/.rulztrainer/zip_passwords.json` (owner-only), keyed by `"{repo_type}:{repo_id}:{path}"`.
Passwords never go into a run config, Fleet queue entry, send, note, event, log or error text.

- **Plan** (`plan_send`): a dataset path inside `datasets/<name>` of a source (the folder itself, a subfolder, or a
  reference file in it) gives one entry `{"path": <local folder or "">, "name": <name>, "kind": "hf_zip", "files": 0,
  "bytes": <zip size>, "source": {repo_type, repo_id, path, commit, sha256, size}}`, also when the folder is not on
  this PC (not a blocker).
  - When the folder is here and its files changed since it was unpacked, it goes the old way (kind `folder`, uploaded)
    and `plan.notes` says why.
  - A face/body reference file that is not on this PC but lies in a source's folder whose zip is not one of the run's
    datasets schedules that zip as an hf_zip dataset too (a note says so); a reference that is on this PC goes up as a
    file as before.
  - A source without a checked sha256 / commit is a blocker. Its name is reserved before other datasets are named.
    `total_bytes` (the upload) counts it 0.
- **Before the plan** the Send view calls `hfzip.refresh_source(name)` for every hf_zip dataset of the run: HEAD at
  the saved revision, size / sha256 / commit saved when they changed (a zip replaced on Hugging Face is picked up).
- **On this PC** (`hfzip`): `fetch_here(name, overwrite_changes=False)` raises `ChangedHere` (a ValueError) before
  anything is downloaded when the folder's files changed since it was unpacked; only one fetch per name and per zip
  (the `.part` download file is per sha256) runs at once.
  - `list_sources(digests=False)` skips the folder walk (`changed_here` is then False, `here` = the folder exists with
    an unpack record).
  - `remove_source(name, delete_folder=True)` deletes the folder only when it has this source's unpack record and
    returns whether it did.
  - `source_containing(path)` is the source whose folder is the path or holds it (`holds(folder, path)`: links
    resolved, case-insensitive on Windows only; the Send planner uses the same rule); `fetching()` names the sources
    whose fetch_here runs in this process now.
- **Disk** (`_check_disk`): an hf_zip dataset whose mark is not on the instance counts 2 x its size (the zip and the
  unpacked copy at once).
- **Send** (`_w_datasets`): the instance folder's mark is `hfzip:<sha256>` (the same `.rulz_upload` file as a pushed
  folder). The same mark under the name: nothing to do. The name taken by other files: `<name>_<sha256[:8]>`, recorded
  in `renames`; nothing is ever unpacked over an existing folder. Otherwise:
  1. `rulz_files.fetch_from_repo`: the PC HEADs `https://huggingface.co/{datasets/}<repo>/resolve/<commit>/<path>`
     with the token and without following the redirect (`repo_signed_address`); a relative Location (a file not on
     LFS/Xet, a moved repo), huggingface.co itself, or any host but `*.hf.co` / `*.huggingface.co` is refused, and so
     is an `X-Linked-ETag` that is not the checked sha256.
     - Only the signed address goes to `file-fetch` (sent config, ssh stdin) into
       `models/sent/<sha256[:12]>/<file name>`; `fetch-state` is polled; an expired address gets a fresh one
       (`fetch_signed`, which `fetch_from_bucket` uses too).
  2. `rulz_files.unzip_on_instance`: the password is read from the password file at this moment only and given, with
     the mark, in the sent config of `dataset-unzip --zip <rel> --name <final>`; `unzip-state --name <final>` is
     polled.
     - A wrong password fails the send (FilesError kind `password`); an interrupted unzip is started again.
     - When the instance's state carries a `note` (Python is decrypting an old ZipCrypto zip, see Agent), it reaches
       the manager through `unzip_on_instance(note=...)` and the step text reads `<name>: <note>` while it unpacks.
     - Cancelling the send there calls `unzip-stop --name <final>` once (`rulz_files.stop_unzip`, best effort: its
       failure never replaces the cancel), so the detached child does not publish the dataset after the cancel.
- **Agent** (`rulz_agent.py`, all three commands short): `dataset-unzip` answers `done` when `datasets/<name>` already
  has the mark, refuses when it exists without it, otherwise (under a lock, once) starts `UNZIP_PROGRAM` detached and
  hands it the job, password included, through a pipe (the program itself comes first on that pipe, read by the short
  `UNZIP_BOOT`: it is too long for a Windows command line).
  - The child unpacks into `datasets/.rulz_incoming/<name>-<8 hex>` (touched every minute, so the 6-hour sweep of
    `rulz_remote.send` leaves it), writes the mark there, renames it to `datasets/<name>`, deletes the zip and its
    record.
  - Its state file is `output/_fetch/unzip-<key>.json` (pid, done, size, error, kind, and `note` when Python decrypts
    ZipCrypto), so the watchdog counts a running unzip as arriving.
  - An AES zip without pyzipper there runs `python -m pip install pyzipper` once.
  - `unzip-stop --name <name>` (under the same lock; it waits up to 10 s for a starting child's pid) kills the child
    and what it started (pid with its create time: a reused pid is not killed), marks its state `failed` kind
    `cancelled`, and removes `datasets/.rulz_incoming/<name>-<8 hex>` (and `.raw`); the zip and its record stay for a
    later Send, and `datasets/<name>` is never touched (a child that already renamed it answers `done`).
  - Its answer is unzip-state's plus `stopped`.
  - A ZipCrypto zip goes through the system `unzip` when there is one (Linux): the password is typed into unzip's own
    prompt through a pseudo-terminal (never on a command line, in the environment or on disk); a second prompt (a
    wrong password), anything else unusual (no unzip, its error, a stall, other file names) falls back to Python, and
    so does a zip whose whole content (unzip writes `__MACOSX` too) would not fit the disk.
  - When Python has to decrypt ZipCrypto, the state's `note` says so with an estimate ("old ZipCrypto encryption,
    unpacking runs at about 1 MB/s (about 2 h 50 min for 10.0 GB); AES-256 zips unpack about 40x faster").
  - The unpack rules, the system-unzip routes (`unpack`, `system_unzip`, `seven_zip_unzip`, `fast_unzipper`) and
    `zip_encryption(path) -> "aes" | "zipcrypto" | "none"` are the same code in `hfzip` and `UNZIP_PROGRAM` (a copied
    block, compared by a test): absolute paths, drive letters, `..`, `:` in a name and symbolic links refused before
    anything is written; backslashes are folder separators; `__MACOSX` skipped; a single top folder (dotfiles not
    counted) stripped; the uncompressed size checked against the free disk (+ 256 MB + 2%); any failure removes the
    stage folder.
- **On this PC, ZipCrypto** (`hfzip.unpack`, which `fetch_here` uses): Linux and macOS take the system `unzip` route
  above; Windows takes 7-Zip (`7z` on PATH, else `7-Zip/7z.exe` under Program Files) when the password is plain ASCII:
  `7z x -tzip -y -o<stage>.raw -- <zip>` with no `-p`, the password written once to its standard input (a pipe closed
  after that line, so it cannot ask twice; nothing on the command line, so it never shows in a process list), no
  console window.
  - Exit code 2 (a wrong password), any other error or a stall falls back to Python, which gives the verdict; each
    planned file is checked and moved like the unzip route; cancel kills it, and so does any exception while it runs
    (a progress callback that raised): both routes kill the child (the unzip route its whole process group) before
    waiting for it, so the busy guard and the folders are always let go.
  - Without either tool, Python unpacks it and the progress text says `<name>: old ZipCrypto encryption, ...` as
    above.
- **pyzipper on this PC**: `requirements.txt` has it (install.bat installs it; the launcher's update of a source app
  runs install.bat again, a hand `git pull` does not). `fetch_here` of an AES zip without it runs `<this Python> -m pip
  install pyzipper` once, as the instance does, and fails with what to run when that does not work.
- **Fleet** (`rulz_fleet.Fleet.plan`, every caller: the Fleet tab's queue, a split race, run again, continue, the CLI,
  check runs; not a Send to vast.ai's own entry): the fleet sends datasets only as folders of this PC (push).
  - A source's folder that is sent, or named by its full path here, must be here as it was unpacked (same sha256,
    unchanged); otherwise `Refused("<name> is a Hugging Face zip dataset: send this run with Send to vast.ai, or
    Download it here first.")` (files changed here: "... whose files changed on this PC since it was unzipped: send
    this run with Send to vast.ai").
  - A relative `datasets/<name>` not sent reads the instance's own folder (an earlier Send may have put it there): the
    entry carries `hf_zip: [names]`, and `check_entries` refuses it with the same advice unless an instance's dry run
    passed (the folder is not found there, also when another folder is being sent; no instance in reach; ssh failed;
    the dry run stopped earlier).
  - Continue (`continue_run`) does not call `check_entries`: it goes to the instance the run was on, which has the
    folder. Files 7-Zip or unzip mark read-only come out writable.
- **7z archives** (`extract_7z`, part of the copied block; `unpack` sends any archive with the 7z signature there):
  py7zr (requirements.txt, `py7zr>=1.0`) reads it, plain, AES-256, or AES-256 with encrypted names. py7zr writes
  nothing itself: it is given a writer factory, and each file's bytes go through our writer to the file's checked
  place in the stage folder (1 MB blocks, progress, cancel, never more bytes than the entry says).
  - Before anything is written the same rules hold as for a zip (absolute paths, drive letters, `..`, `:`, Windows
    names on Windows, symbolic links, junctions and special files refused; the same file name twice refused;
    `__MACOSX` skipped; a single top folder stripped; the disk checked); afterwards every planned file must be there
    at its size.
  - A wrong password (a decode or CRC error of an encrypted archive) is kind `password`; a missing one too. py7zr is
    opened on a file object, so it unpacks in the calling thread and our cancel reaches it.
  - Without py7zr, `fetch_here` runs `<this Python> -m pip install py7zr` once (`ensure_py7zr`), and so does the
    instance's child (`ensure_py7zr` in `UNZIP_PROGRAM`; ZipRefused kind `7z` when that fails).
  - Speed (2026-12-04, Linux container, 200 MB of random data, AES-256, LZMA2): about 340 MB/s.
- **Speed** (2026-12-03, this PC, 300 MB of random data, stored): AES-256 through pyzipper 34 MB/s, plain zip 79 MB/s,
  ZipCrypto in Python (pyzipper or the standard library) under 1 MB/s; 7-Zip on ZipCrypto about 100 MB/s (200 MB of
  random data). The UI recommends AES.

## 12. Model links (kind `link`)

The diffusion model (`transformer_file`; SDXL's all-in-one checkpoint) can be a Civitai or Hugging Face link instead
of a file: `transformer_link` (`rulztrainer/modellink.py`). Only that slot: not the text encoder, VAE or
`transformer_file_2`.

A config with both a link and `transformer_file` is refused, and a link needs `model_source: files`, a known family
(`model_arch`, or `model_path` naming one; never the moss_image fallback), a family read from single files, and not
Wan 2.2 A14B (two experts). A race row cannot set it (races share the model).

- **Check** (`modellink.check`, on this PC, with the tokens): Hugging Face is pinned to the commit (HEAD,
  X-Repo-Commit, X-Linked-ETag = sha256, X-Linked-Size); Civitai to the version and file id
  (`/api/v1/model-versions/<v>`: the model must be a `Checkpoint`, the file a `.safetensors` with a SHA256; size =
  `round(sizeKB * 1024)`, exact against the bucket's Content-Range on 2026-12-09) and its download must answer a
  redirect to the bucket (a signed-out, early access or paid file is refused here, with a plain message).
  - `baseModel` is held against the run's family with a small table (SDXL / Pony / Illustrious / NoobAI = SDXL; SD
    1.x, SD 2.x, SD 3.x, Flux.1, Stable Cascade, SVD are not trained); other values pass.
  - The pinned source: `{kind, link, name, size, sha256}` plus `repo_id, path, commit` (hf) or
    `version, file, model, base_model` (civitai). No token, no address.
- **Plan** (`plan_send(..., links=)`): `SendManager.preview` asks `rulz_plan.check_links(config)` once (network);
  `plan_send` itself stays offline and turns each checked link into one `files` entry `{"keys": ["transformer_link"],
  "path": <pinned link>, "name", "bytes": <size>, "kind": "link", "standard": None, "source", "dest":
  "models/sent/<sha256[:12]>/<name>"}`, or a blocker (not checked, its check's message, the offline rules, a race
  row).
  - `total_bytes` counts it 0 (nothing uploads); the instance disk check counts its size.
  - `create` drops a pasted `token=` from the link, keeps the checked sources in the send (`links`) and every later
    plan of that send reuses them (a "latest version" or `main` link cannot move under a send).
- **Apply**: `transformer_file` = the entry's `dest`, `transformer_link` = "".
- **Send** (`_w_files`): `rulz_files.fetch_from_link` = `fetch_signed`; each signed address comes from
  `modellink.signed_address` on this PC: Hugging Face HEAD at the commit, Civitai
  `GET https://civitai.com/api/download/models/<v>?fileId=<f>`, both with the token and WITHOUT following the
  redirect; only the Location goes on, after its host is checked (Hugging Face's CDN; for Civitai only
  `civitai-delivery-worker-*.<hex>.r2.cloudflarestorage.com`, https).
  - Civitai's signature is for GET only (a HEAD answers 403): `file-fetch` reads ranges with GET (`bytes=0-0` first)
    and never HEADs it. An expired address (401 / 403 there) gets a fresh one. A file already there with its record:
    `file-fetch` answers done at once.
- **Tokens**: Hugging Face `HF_TOKEN` > huggingface_hub's login; Civitai `CIVITAI_TOKEN` > `~/.rulztrainer/
  civitai_token.json` (owner-only; `save_civitai_token`, `clear_civitai_token`, `civitai_token_status`). A token goes
  only to exactly `huggingface.co` / `civitai.com` over https, never across a redirect, never into an address
  (`?token=`), config, send, plan, log or error text (`modellink.scrub` also takes 32-hex Civitai keys and X-Amz-*
  signatures out).
- **Fleet without Send**: the link stays in the config; the instance's trainer runs the start's pre-pass itself
  (`modellink.materialize_links` in `Trainer._run`, no tokens there): a public file works, a private one fails with a
  message saying to use Send to vast.ai.

## 13. Saved dataset caches

A Hugging Face zip dataset (section 11) can keep its cache (face and body analysis, region maps, latents, text
features: everything in `<dataset>/.rulz_cache`) for later runs on other instances: "Save cache for reuse", a setting
per source.

After a vast.ai run the instance packs that cache into a zip with the dataset zip's own password, this PC uploads it
to the same repository next to the dataset zip, and every later Send of the dataset puts it back before the run, so
nothing is computed again.

Training code is not changed: the cache's file names are hashes of each picture's path, size and modification time, so
the pack records every picture's relative path, size, mtime_ns and sha256, and putting it back gives each matching
picture its recorded time again (the instance folder is always `/workspace/RulzTrainer/datasets/<name>`; a different
folder path at pack time is rewritten in faces.json / bodies.json).

- **Source record** (`rulztrainer/hfzip.py`, `datasets/.rulz_hf_zips.json`): `"save_cache": bool` (default false) and
  `"cache": {"path", "sha256", "size", "commit", "saved"}` (absent until a pack was uploaded).
  - `set_save_cache(name, on, root=None)` (off keeps a saved pack: it is still put back),
    `set_cache(name, info | None, root=None)` (checked: path ending `.rulzcache.zip`, 64-hex sha256, positive size,
    40-hex commit; `saved` = now unless given), `cache_path_for(source)` = the zip's path with its `.zip` / `.7z`
    ending replaced by `.rulzcache.zip`, `CACHE_REVISION = "main"` (the branch a pack is uploaded to and looked for).
  - `list_sources` / `_view` add `save_cache` and `cache` (the record, or None).
  - `refresh_source` also HEADs the pack on `main` when there is one: a 404 (`hfzip.NotFound`, a ValueError) drops the
    record, another sha256 or size there (another PC saved a newer one) replaces it, any other answer leaves it.
- **API** (`rulztrainer/app/datasets.py`, `datasetroutes.py`): `GET /api/v1/datasets/hf` sources add `"save_cache":
  bool` and `"cache": {"size" (bytes), "commit", "saved" (unix time or null)} | null`. `PUT
  /api/v1/datasets/hf/{name}/save_cache` `{"on": true | false}` -> `{"name", "save_cache", "cache"}`; 400
  `bad_request`, 404 `hf`; `remote_note` off the local viewer, as the other hf routes.
- **Plan** (`rulz_plan.plan_send`): an hf_zip entry's `source` carries `"cache": {path, sha256, size, commit}` when a
  pack was saved, and the entry `"save_cache": true` and `"protected"` (the zip has a password here) when the source
  saves one; these keys are left out otherwise.
- **Pack format** (`<zip stem>.rulzcache.zip`): AES-256 with the dataset zip's password (a plain zip when the dataset
  has none); `rulzcache.json` ({"version": 1, "dataset", "root", "made", "pictures": {rel: [size, mtime_ns,
  sha256]}}) and `cache/<path inside .rulz_cache>`; nothing else at the top, so the unzip's single-top-folder rule
  never fires.
- **Agent** (`rulz_agent.py`):
  - `cache-pack --name <folder>` (password in the sent config only; a detached child writes
    `output/_cachepack/<name>.rulzcache.zip` via `.part`), `cache-pack-state --name` ({"state": none | starting |
    running | done | failed | interrupted, "done", "size", "kind" (empty | disk | pyzipper | error), "error", and when
    done "path", "bytes", "sha256"}), `cache-place --name <folder> --pack <unpacked pack folder>` (hashes the pictures
    in the call: no short timeout; answers {"mark", "placed", "matched", "changed", "root_same", "kept", "missing",
    "unrestored", "pictures", "at", "listing", "note"?} and writes `.rulz_cache/rulzcache_placed.json`; removes the
    pack folder; idempotent).
  - A picture counts as matched only when a fresh stat after `os.utime` shows the recorded `mtime_ns`; one the file
    system did not keep counts under `unrestored`, and `note` says so.
  - `listing` = a digest of what a pack would take from `.rulz_cache` right after placing (each file's relative path
    and size, sorted; the placed record and `*.tmp` / `*.part` left out).
  - `cache-state --name` ({"name", "mark", "listing" (now), "placed_listing" (the record's)}).
- **Transfers** (`scripts/vast/rulz_files.py`):
  `pack_on_instance(remote, name, password, *, progress, cancel, sleep, poll, restarts=2)` (cache-pack, then
  cache-pack-state polled; an interrupted pack starts again; the done answer is checked: `path` must be
  `output/_cachepack/<file>.rulzcache.zip`, `bytes` > 0, a 64-hex `sha256`; every good poll answer gives the
  dropped-connection budget back; FilesError kinds `empty`, `remote`, `ssh`, `cancelled`).
  - `pull_pack(remote, rel, dest_dir, *, size, sha256, progress, cancel)`: one `cat -- <rel>` over ssh into
    `<file>.part` (its own ssh process, so a cancel kills a hung copy at once; more bytes than `size` stop it), then
    size and sha256 checked and renamed (kinds `ssh`, `checksum`, `remote`, `cancelled`).
  - `upload_pack(source, local_zip, *, api=None, progress=None, name=None, check=None, sleep)`:
    `HfApi(token=<this PC's token>).upload_file` into the source's repo_id / repo_type at `cache_path_for(source)`,
    revision `main`, message "RulZ AI Trainer: saved cache for <name>"; then `hfzip.check_remote` at the commit made
    (read up to `CHECK_TRIES` = 3 times, `CHECK_PAUSE` = 5 s apart): the sha256 and size must be the file sent;
    returns {"path", "sha256", "size", "commit"} (kind `hf`, scrubbed: no token, no address).
  - `place_cache(remote, name, pack, *, timeout=1800, tries=2)` (asked at most twice: it can be repeated),
    `cache_state(remote, name)` -> {"mark", "listing", "placed_listing"}, `cache_mark(remote, name)`. cache-pack,
    cache-pack-state and cache-state are short commands (`rulz_remote.SHORT_COMMANDS`); cache-place is not.
- **Putting it back** (`SendManager._hf_zip`, in the datasets step, right after the dataset is on the instance, also
  when it was already there): only when the plan entry's source has `cache`.
  - `cache-state` of the instance folder equal to `hfzip:<pack sha256>`: nothing.
  - Else (text `<name>: putting back the saved cache`) `fetch_from_repo` of the pack (pinned to its commit) into
    `models/sent/<pack sha256[:12]>/<file>`, `unzip_on_instance` into `datasets/<folder>.rulzcache` with mark
    `hfzip:<pack sha256>` and the DATASET's password (read at that moment), then `cache-place` (its timeout = what is
    left of the budget, at least a minute).
  - All of it within `RESTORE_LIMIT` (20 minutes): past it the restore stops (the unpacking there is stopped too) with
    a warning.
  - Any failure is a warning on the send ("The saved cache of <name> could not be put back (...): the run computes it
    again."), never a failed send; a cancel of the send goes through.
  - `root_same: false` (the pack was made in another folder, e.g. a renamed `<name>_<sha8>`) adds the warning "<name>:
    the saved cache was made in another folder, so only face and body analysis and text features are reused." (latents
    and region maps are keyed by the full path).
- **Saving it: the `cache` step** ("Save dataset caches", between `download` and `after`).
  - A send has it only when, at `create`, one of its hf_zip datasets' sources had `save_cache` on (the send keeps
    `caches: [{"name", "source": {repo_type, repo_id, path}, "protected"}]`); every other send, and every send saved
    before this step existed, has the old steps (`OPTIONAL_STEPS`; the views list only the steps a send has).
  - Turning save cache on during a run does not add the step to that send; turning it off is honoured (the source is
    read again when the step runs, and so is whether it still points at the same zip).
  - Skipped (step text says why) when the run did not reach training (not `done`, and no training step past its
    caching stage), or when the run config or a race row sets a relative `cache_dir` (also a warning: the cache is
    not in the dataset folder there).
  - Per dataset, not saved (step text, no pack): the dataset sits in a renamed folder on the instance (`renames`:
    `<name>_<sha8>`), whose cache would not match later; nothing new was computed (`cache-state`: mark =
    `hfzip:<the source's saved pack sha256>` and `listing` = `placed_listing`, text "cache unchanged: nothing to
    save"); a password-protected zip (`protected` at create, or `has_password` now) whose password `password_for` no
    longer gives (also a warning: such a cache is never uploaded unencrypted).
    - A zip without a password packs plain.
  - Otherwise a worker (lane mark `("cache", send id)`), per dataset in turn: `pack_on_instance` with the zip's
    password read at that moment, `pull_pack` into `<state folder>/cache_uploads/<send id>-<n>` (sha256 checked).
    - `empty` -> "nothing to save" (no warning). A dropped connection (`ssh`, or ssh/OS errors) is tried `CACHE_TRIES`
      (2) times in all; anything else, and the last try, is a warning "The dataset cache of <name> was not saved: ..."
      and the next dataset.
    - Each dataset's result is kept in the send (`cache_saved`), so a restart does not do a finished one again.
  - **The upload does not keep the instance**: once every pack is here the step ends (text "<name>: uploading to
    Hugging Face") and "after" goes on.
    - Each upload (`upload_pack`, then `hfzip.set_cache`, then its folder deleted) runs in a thread of this PC's
      process (`SendManager.uploader`); its end rewrites the cache step's text ("<name>: saved (N MB)" / "not saved")
      and a failure adds the warning, also on a send that has ended.
    - A process that exits mid-upload records nothing (the next run saves again); the next holder of `send.lock`
      deletes the leftover folders below `cache_uploads`.
  - **Bound** (money rule 6 unchanged: nothing here rents, starts, stops or destroys): the after-run action acts only
    on sends at `after`, and a send at `cache` counts as not over for every other send of the instance, so the stop /
    destroy waits for this step (pack and copy only).
    - It never waits longer than `CACHE_LIMIT` (60 minutes) from the step's start, counted across restarts: then the
      step ends with a warning and its worker stops at its next look (a hung copy is killed).
    - The instance stopping or leaving vast.ai during the step ends it (`_late_guard`: "not saved: ..."), and the
      30-minute unreachable rule of the download step applies.
    - The watchdog (section 6) is a backstop that may stop the instance during the step when its idle minutes run out
      first; the step then ends unsaved.
- **Secrets**: the password only in the sent configs of cache-pack and dataset-unzip, never in a command line, the
  send record, an event, a warning or the pack's name; the Hugging Face token only in `HfApi` and the HEAD on this PC.

## 14. The boot timer (a machine nobody reached)

Decided by the owner, 2026-12-20. Until 4.152 the watchdog (section 6, amendment 1) was armed by the PC, and only once
RulZ Trainer was installed there. A PC that went off or lost its connection between the rent and that moment left a
machine billing with nothing to stop it. Since then every rental this app makes with after-run **stop** or **destroy**
carries a timer in its own start command.

It only ever stops its own instance (money rule 7), never destroys it. Nothing in section 2 is loosened.

- **How long**: `rulz_boot.wait_minutes(idle_minutes)` = the send's idle minutes, never less than 30.
- **Leave running**, and a rent from the Rent GPUs tab (no run, no after-run choice): no timer. Both dialogs say
  `rulz_boot.LEAVE_TEXT`.

### On the machine (`scripts/vast/rulz_boot.py`, `BOOT_PROGRAM`)

Folder `/root/.rulz-boot` (the container's disk: it survives a stop and start). vast.ai's `onstart` is limited to 4,048
characters, the template's own start command included, so this is not the watchdog itself (9,516 characters packed) but a
small program that guards until the watchdog does, and again whenever the watchdog does not.

The start command is: the template's shebang line when it has one, our part, then the template's own start command
unchanged (the built-in one: `BUILTIN_ONSTART`). Our part unpacks the program and starts it detached, in a loop that
starts it again when it crashes. It never waits, never fails the rest, prints nothing and holds nothing secret. vast.ai
runs the start command at every start of the container, so the timer is there after every restart too.

One look every 15 seconds, at files only (every state is read again at each look; nothing is remembered in the process
that a crash could lose or a restart of the program could reset):

| File | Written by | Means |
| --- | --- | --- |
| `boot` | the program | when this start of the container was first seen, keyed by the first process's start time and the host's boot id: the same key keeps its time, another key is a new start |
| `contact` | the PC (shell line or agent) | touched at every look of the PC |
| `used` | the program | touched while the machine is in use or the watchdog guards |
| `off` | the PC | there as long as the owner wants the machine left running |
| `state.json` | the program | `{"v", "pid", "minutes", "phase", "since", "last", "asked"}` for the PC |

Phases, in this order:
1. `off`: the file `off` is there. Nothing is stopped. `used` is touched, so that a full wait begins when it is taken
   away.
2. `standby`: the idle watchdog guards: its `state.json` is armed and not fired, and its process lives. `used` is touched.
3. In use without the PC: a live python process of this start of the container named by a job file of any RulZ trainer
   beside this install (`/workspace/*/.webui_*job.json`: a run here, or a run, race, preparation or encode of the Music
   Trainer on a shared machine) or by an unfinished `output/_tests/*/status.json` (a LoRA test). `used` is touched.
   Anything unreadable counts as not in use.
4. `waiting`: less than the wait since the latest of this start, `contact` and `used`. A time in the future (a clock that
   was set back) does not count, and a clock that jumped by more than a minute gives a full new wait.
5. `stopping`: the wait is over. The phase is written FIRST, then `off` and `contact` are looked at once more
   (changed: back to waiting), then the stop is asked for as the watchdog does it (`{"state": "stopped"}` with
   CONTAINER_API_KEY in a header).
   - Only `success: true` is accepted. Anything else, or no key or id here: asked again every 60 seconds, for ever;
     `last` says why, never with the key or an address.
   - Accepted but still running: asked again after 10 minutes while still nobody is in contact.

Trouble on the disk: a file that is missing is missing, but a `contact` or `off` that is there and cannot be looked at stops
nothing at that look. A disk that takes no writes does not keep the timer from stopping (the process has its own copy of
every time); the PC may then not read `stopping`.

The PC writes `contact` or `off` first and reads `state.json` after. So either the timer sees the PC, or the PC sees
`stopping`; they cannot both miss.

A second copy of the program ends at once (a lock). The program reads nothing of the trainer's code.

### Takeover

- **Contact** is every look of the PC: the agent's `snapshot` touches `contact` (only when the folder is there) and
  returns `boot_timer` (the state, or None).
  - While there is no install yet (the snapshot fails), the manager sends a shell line that needs none: it touches
    `contact`, removes `off`, and prints the state and whether the program lives.
  - It is sent at `reach`, and at every look without a snapshot, unless the machine itself said `standby` in the last
    10 minutes. What the PC believes about the watchdog does not count, only what the machine says.
- `watchdog arm` (it succeeded) removes `off`; `watchdog disarm` writes it.
- **Keep running**, after-run changed to leave, and a cancel that keeps the instance write `off`: through the agent
  and, as that needs an install, through a shell line too (it makes the folder when ssh answers before the start
  command ran).
  - It is kept in `sends.json` first (`timer_offs`, also for a send that has ended), because ssh can take a minute to
    give up and the app may be closed in that minute.
  - Then it is tried at each look until it worked or the instance left vast.ai; a stop and start in between does not
    end it. While another live send on the machine wants it stopped or destroyed, its guards stay on, and this waits
    until that send is over.
- A cancel with **stop** whose stop request fails switches nothing off: the machine's own guards are then what stops it.
- **Started again later**: the same rules from the beginning of that start.
  - A machine rented with stop or destroy that is started again therefore stops itself when this PC does not connect
    and nothing runs on it, for the same wait.
  - Every look of the Fleet is a contact, so this is for a PC that is off or the app that is closed: see "What it
    cannot do".
  - That is what the armed watchdog always did after a restart; a watchdog that had fired (section 6: spent) did not,
    and left a machine that was started again unguarded.

### On the PC

- `Market.rent(..., boot_minutes=None)`: None gives exactly the body it always gave.
  - With a number the start command goes into the body: for a template its own `onstart` is read fresh from the
    account's template list, used for this body only, never logged, saved or shown (it may hold secrets, as `env`
    does: rule 8).
  - `template_hash_id` stays; `onstart` in the request overrides the template's (vast.ai's rule for single values).
    The list could not be read: refused before the PUT, nothing rented.
- `Market.boot_timer_problem(template) -> str`: "" when the timer can be added, else one sentence why not (its start
  command is too long, is not a shell script or was not in vast.ai's answer, the template does not use one, or it is
  not in the account's list).
  - Both dialogs show `rulz_boot.covered_text(minutes)` or `rulz_boot.uncovered_text(problem)` before the rent. Such a
    template is still rented. A refusal of vast.ai that repeats any of the template's start command is shown without
    vast.ai's reason.
- The rental's record (and the intent, so that a lost answer keeps it) has `boot_timer: {"minutes", "state", "why"}` or
  None: `set` (the instance vast.ai shows carries our start command), `missing` (it shows another one), `unknown` (it shows
  none), `uncovered` (`why`: the problem). `Market.boot_timer_of(instance_id)` returns it. Anything but `set` is a warning
  on the send at once; the first contact replaces it with what the machine says.
- An `off` outlasts a stop and start (a host reboot must not end a Keep running), so the rental remembers what the machine
  said last (`boot_timer.off`) and `boot_timer_of` then answers the state `off`, until a contact or an arm took it away.
- **Start and send** of a stopped instance: its confirm says `covered_text` when its rental is `set`, else `NO_TIMER_TEXT`.
  The start command of an instance cannot be changed without making the instance anew, so nothing is added there.
- **It stopped itself before the watchdog took over** (vast.ai shows it stopped on request, no stop of ours, and
  either the whole wait went by since the start or the last contact before it was first seen at rest, or it said
  `stopping` at the last contact or in the 5 minutes before it: a machine whose stop is accepted may answer once more,
  as `waiting`, before it goes down): the send fails with that reason and what to do (start it on the Rent GPUs tab
  and press Retry, or destroy it), not with "did not start within 25 minutes" or "interrupted".
  - One that somebody stopped earlier stays "interrupted", however long ago.

### What it cannot do

- Without a working CONTAINER_API_KEY nothing on the machine can end the billing. The timer keeps asking; at contact the
  send warns "cannot stop itself: keep this PC on", and a PC that comes back stops the machine by its own deadlines. The
  warning stays for a reason that stays (no key or id, refused, a 4xx but 408 and 429); one that passes (the network, a
  busy vast.ai) counts only while the timer is still trying.
- A stopped machine still bills its disk.
- While the app is open and the Fleet looks at a machine, the timer does not stop it: the PC is there. A machine that was
  started by hand and has no send keeps billing then, as it always did, until it is stopped or the app is closed for the
  whole wait.
- Other work on the machine (a terminal, Jupyter, ComfyUI) is not seen, by the timer as little as by the watchdog. With the
  app closed for the whole wait, the machine stops under it; with the app open it does not.
- An image without python3, base64 or gunzip has no timer, though the record says `set`. The first contact says so; the
  trainer could not be installed there either.
- A contact in the very second in which vast.ai accepts the stop does not take it back. The send then says that the machine
  stopped itself.
- A disk that takes no writes keeps `contact` and `off` from getting through too: the timer then stops a machine on which
  nothing runs, though the PC is there.

## 15. A workflow's rental (an approval, an hour limit, a hold, a proof)

A workflow asks once, before it starts, and then rents, trains, tests and deletes without a further click. So everything
the click used to decide is kept in an **approval**, and `Market` and `SendManager` hold every rent and every delete to it
from the send's own record, whoever calls them. Nothing in section 2 is loosened, and a send made by hand asks vast.ai, the
machine and the user exactly what it asked before.

Nothing in the UI offers any of this. It is for callers in Python (the workflow runner).

### The approval and the choice of a machine (`rulz_market.py`)

`{gpus, pricePerHour, hours, diskGb, mostTraffic, lookHours, mostCost}`, money in dollars. `approval_limits(approval,
down_gb, up_gb, key) -> limits` checks every number and adds the planned gigabytes, the start key and `cap` (minutes, see
below). A number that is missing or odd rents nothing.

`offer_problem(offer, limits, ignored) -> (code, why)` refuses an offer that is not one on-demand GPU of exactly a named
model, is gone, is on the ignored list, has too small a disk, does not stay for the hours and the reserve, or does not fit
the money:

- The price per hour with the disk (`dph_total` for the approval's disk) is at or under `pricePerHour`, without a tolerance.
- Price per GB x planned GB, down and up, is at or under `mostTraffic`.
- Worst case = price x (hours + 30 minutes) + **all** of `mostTraffic`, at or under `mostCost`. The disk is in the price.
- A price that vast.ai does not show (hour, disk, traffic) never fits.

`choose_offer(offers, limits, ignored) -> {"offer", "worst", "refused"}` takes the cheapest that fits, or a favorite at most
15% dearer that fits too. `Market.choose(limits, filters)` searches and chooses; an ignored list that cannot be read chooses
nothing.

### The rent

`SendManager.rent_and_send(job, config, root, offer=, limits=, then=, on_asked=, idle_minutes=, choices=, update=, links=)`,
with `then` `hold`, `stop` or `delete`.

- Built-in template, on-demand, the approval's disk, always with the start-up timer and the hour limit.
- The fresh offer (money rule 3) is held to the whole approval again right before the PUT; the 0.5% of rule 3 does not apply.
- `on_asked(record)` runs after the intent is on disk and before the PUT. When it raises, nothing is sent, the intent and
  the send are gone, and the caller gets a definite `aborted`. The PUT is sent once and settled by its label only (rule 2).
  An ending asked for meanwhile has the same effect: it wins over a rent that was not sent yet, however late that is. Then
  the send stays, `cancelled`, to say so, and can be dismissed. The same after a definite no with an ending pending.
- A start key rents once, for good. `rent_keys.json` keeps it when the send is dismissed, the intent is dropped or the
  machine is gone. Only a definite no, or a rent that was called off, frees it. The order is: intent, key, `on_asked`, PUT.
  So an intent whose key is not in that file was never sent, and dismissing it leaves the key free; any other one leaves
  its key used. A key that cannot be saved rents nothing.
- The contract's real price is read before anything else happens there, for up to 5 minutes. Over the approval, or still
  unknown then: the rental ends.

**Ended before use.** A machine nothing can be on is deleted, not stopped (rule 5 is for machines that may hold
something): this app never sent anything there, knows of no run there, and a look right before the delete finds nothing in
`output/` but the programs' own notes (a run can be started there by hand). One that does not answer is deleted only when
it never answered this app at all; else it is waited for 10 minutes and stopped. "Sent" is noted before the first step that
sends. When the delete does not go through it is stopped.

`rental(key)` is the record of the rental, or None:
`{key, label, state, instance, gpu, pricePerHour, diskPerDay, mostTraffic, startedAt, timerEndsAt, held}`. `state` is `asked`,
`unclear`, `none`, `starting`, `running`, `stopped` or `deleted`; times are in ms. `pricePerHour` is the higher of the
offer's and the contract's. `deleted` is said only of a machine that is **gone** (below). `diskPerDay` is null when it is not known. A machine is `starting` until the first contact gave
`timerEndsAt`, and again while it is down and waits to start.

One rule says whether a machine is **stopped** (`rulz_market.at_rest`, also for sends made by hand): vast.ai reports a resting
status (`exited`, `stopped`, `offline`, `inactive`) and does not mean it to run. One that is down with `intended_status`
`running` (a start that waits for a GPU, a lost bid) starts later and bills then: it is not stopped, so a stop is sent to it.
One whose actual status is empty cannot be judged: a stop is sent to it once, and then it is only looked at until vast.ai says
more, with one alert after 10 minutes
(and one before it when vast.ai does not say whether the machine still runs).

### The hour limit on the machine (`rulz_boot.py`)

The start command carries a second argument, `cap` = hours x 60 + 30 minutes, and the program of section 14 with one class
more (`cap_program()`). Without a limit the command is byte for byte what it was. With the built-in template it is 3803
characters (2845 without), of 4048.

- Running time is added up from the monotonic clock at every look and written (fsync) to `ran`; `state.json` has a second
  copy. It goes on after a restart of the container or the program, and a clock that is set does not touch it. The time a
  machine is stopped does not count. Every new start of the container adds 120 seconds: nobody knows how long the last one
  ran after its last count, at most a sleep of 15 seconds and two requests of 30. So restarts make the limit earlier, never
  later. A `ran` that is there and cannot be read, without the other copy, means the limit is reached.
- On a full disk both files are written over in place. While `ran` cannot be written at all, a restart would forget the time
  since: the machine then stops half an hour of running after the first count it could not save, unless it can save again.
- The limit is looked at **first**. Nothing outranks it: not `off`, standby, a contact, a run or a test.
- At the limit it asks for the stop: every 60 seconds while refused, every 10 minutes while accepted but still running.
- **Started again after that**, it runs for 30 minutes (`CAP_WINDOW`), to save files, and then stops itself again. The limit
  stays reached for good. The count at which this start ends is `end`, kept with the running time in both files and set once
  per start of the container: a restart of the program, a clock that is set, a contact, standby or a run never renews it. Only
  a new start does, one in which the 120 seconds use up the last of the limit included. The start in which the limit is reached
  gets none. When both files cannot be read, there is one from then on. A machine that cannot tell its starts apart (no boot id
  of the host in its `key`) gets no new time, and neither does the first start that can be told again; what is left goes on.
- The program cannot see who started the machine: a reboot at the host also gives the 30 minutes. The cost is
  at most half an hour of its price for each start, and downloads, possibly above the workflow's `mostCost`.
- **No code starts such a machine by itself**: only a click does (Start, Reboot, or a send made by hand with `start`).
  `create()` refuses it **once this app knows** that the limit is used up: from the machine's own answer, or from what was
  left when it was last seen running. A machine that ran on while the app was closed may have used up more: then `create()`
  only warns that the time may be used up already, the start gives the 30 minutes, the machine says so at the first contact,
  and the send fails without a run.
  While it runs it takes no new work: `create()`, `retry` and `add_test` refuse, the Fleet queue passes it over
  (`past_limit`) and refuses a run for it alone or a continue, and the machine itself refuses too (`rulz_agent.py start`,
  `test-start`, `queue resume`). A send that was on it fails and does not stop it. The proof, the fetch, a stop, a delete and
  `delete-anyway` work.
- **Proof at start-up**: the machine reads its own instance with its own key, the key and the address the stop uses, until
  that worked once. `state.json` gains `cap`, `ran` and `end` (seconds), `key`, `mono` and `proof` (`ok`, or why not).
- At the first contact `cap_check(state, minutes)` says `ok`, `wait` or `bad`. Nothing is sent before `ok`. `wait` (vast.ai
  refuses a good key now and then) is asked again for the 10 minutes of `reach`, then it counts as `bad`, which ends the
  rental: a machine whose limit was reached is `bad`, also in its 30 minutes. `cap_ends_at(state, now)` gives `timerEndsAt`,
  refreshed at later contacts and the Fleet's looks: the end of the 30 minutes when the limit was reached before.
  `cap_reached(state)` and `cap_window(state)` tell the two apart. `rental(key).held` is false once the limit is reached.

### `hold`

A fourth after-run choice, only for these sends: the machine stays up for the workflow's next step.

- Milder than `leave` in the order of rule 6. Unlike `leave` it switches nothing off: the watchdog, the timer and the hour
  limit stay on. So **the watchdog still stops a held machine on which nothing happens for `idle_minutes`**.
- Every kind of file is downloaded, as for a destroy (all of a workflow's sends do that).
- It outlives its send, until the machine is gone or an ending is over. Meanwhile no other send stops it, destroys it or switches its guards off,
  and it stays reserved: the Fleet queue gives it nothing else.
- Refused for a workflow's send: `keep`, `set_after`, a cancel that keeps the machine, `retry`, and `dismiss` while the
  machine exists. Stop on the Rent GPUs tab still works: it is the user's.

### Gone

vast.ai can answer about one machine with nothing although it runs, and one list can come back without it. So a workflow's
machine is **gone** only when the account's list was read twice, at least 20 seconds apart, without it and its own
page does not have it either (one that no list ever showed: not before 10 minutes after the rent). Only then the rental is `deleted`, `rentals.json` says `destroyed` and
the send can be dismissed. An accepted delete is a request: while the machine is listed it is asked again, 5 times in all,
then the machine is stopped. A `delete` is asked again only with a proof that still holds. A machine that runs is looked at,
and proven, as before the first time. For one that rests by then the first proof does only when no list showed it running
since the delete, that delete is at most 2 minutes old, and the files of this PC are as the proof read them (after a restart
nobody knows); else it stays stopped, `files-missing`. When the machine's own page is empty, `Market` takes its row from the
list and still sends the stop or the delete.

A machine that is listed again after it was taken for gone is not gone: `destroyed` is taken back, a held one goes on being
held, and an ending that had said "deleted" **begins again** with the same `then`, but a `delete-anyway` as `delete` when the
machine runs: the user's yes was for the files that were on it then. So `ending(key)` can go from `done` back to `going`, and
`rental(key)` from `deleted` to `running` or `stopped`. Not when somebody used or started the machine since (a send, a run, the
Start button, or another start time in vast.ai's list): it is left alone then. The alert for a machine that no send uses works
again for it, as for any send that failed or was cancelled, also when its send was dismissed meanwhile.

### Endings

Every decision to end a machine is saved in the send (`flow.end`) before anything is done for it, in the same write as the
failure or the cancel that caused it. `tick()` of whichever process runs the sends then carries it out until the list shows
it, also after a restart, and one ending's trouble does not hold up another. How it ended and that the machine is no longer the
workflow's are one write too; the rest (the rental's record, the reservation, the end of the send) is made up for by the next
`tick()` when the program was closed in between. There is one:

- when the send fails or is cancelled, for whatever reason, also for a machine that turns up after everybody gave up: a
  machine that was never used is deleted, any other is stopped when nothing is going on there. One in the 30 minutes after its
  hour limit is left to stop itself, but only when its proof at start-up is `ok` and no stop of its own failed: without a key it
  is stopped at once, and one that vast.ai still refuses after 10 minutes too;
- after the run, for `then` = `stop` or `delete`: like `end_rental`, but it waits as long as something is going on there. A
  machine that is silent for 30 minutes is stopped. The countdown of rule 6 is for sends made by hand;
- by `end_rental(key, then, confirm=None)`. It saves the request and returns. A send that is still going ends with it, and
  so does a rent that was not sent yet ("No machine was rented."). It takes the place of any other ending.

`ending(key)` tells how it stands: `{then, state: going|done|failed, text, error: null|files-missing|not-deleted|unclear,
missing, missing_count, left_out, foreign, kept, rental}`, also for an ending nobody asked for (its `then` is `stop` after a
failure or a cancel, although a machine that was never used is deleted: `rental.state` says what became of it).

- `stop`: stopped, and followed until vast.ai says so.
- `delete`: only with a whole proof (below) at most 2 minutes old, and nothing going on there. A machine that is busy or
  silent is waited for 10 minutes. Else it is **stopped**, the state is `failed`, and what is missing is named.
  - A machine that is stopped already cannot be proven and is not started for it: it stays stopped, `failed`.
  - One that was never used needs no proof.
- `delete-anyway`: with the files on it. Only from the user's own click; `confirm` is the instance id the question named.
- A rent whose answer never came: the machine that turns up under its label is ended; `unclear` when none does.

**Afterwards** the machine, if it still exists, is no longer the workflow's: it is not reserved, and a send made by hand can
start it, use it and stop it again, **as long as its hour limit has time left**. Such a send says how much that is at most
(`warnings`), and is refused when there is none. A machine that runs is asked itself. For one that rests it is what was left
when it was last seen running (`ran_seen`, saved about once a minute), less the 2 minutes a new start counts for: the time it
rests takes nothing away, and what it ran while the app was closed is not known, which the warning says. Before the
ending is over, `create()` refuses a send made by hand to the machine, stopped or not, and names the workflow's run.

A Start by hand on a machine the workflow holds and that is stopped frees it too, also when the list shows it running by the
time `clear_stop()` is called (a start of the last 5 minutes is on record in `instance_actions.jsonl`). On one that ran already
nothing is started, and it changes nothing. `end_rental` still works later, but leaves a machine alone that is by then in use by
somebody else's run. A `destroy` chosen by hand on such a machine needs the proof below, with the runs of the sends made by
hand counted as known.

### The proof (`rulz_agent.py proof`, `rulz_proof.py`)

The machine lists **everything** below `output/` with size and SHA-256: hidden files, `*.part` and training states too. Links,
files that cannot be read and files that changed, came or went while it hashed are `problems`. This PC then compares, reading
its own files anew each time; one that changes while it is read does not count. What is missing is fetched once, into a
folder of its own (`.proof-<instance>`), and what arrived whole goes to its place (a run's files to its folder, everything
else below `<downloads>/<instance>/`), also when the copy broke off, or with the next proof when the program was closed. One
that arrived whole and cannot be put there (the place is in use) stays in that folder, which the error names, and the next
proof tries again. A file of this PC that differs is never written over: it stays beside as `<name>.pc-copy-<n>`, named in
`kept`. Then everything is hashed again.

Not proven either: a machine without an `output/` folder, and a run this rental's sends started of which nothing is listed.

Right before the delete the machine lists `output/` once more without hashing (`proof --list`: names, sizes, times). When
that differs from what was proven, but for the programs' notes, everything is proven again (5 times at most, then the machine
is stopped). A machine that does not answer this look is not deleted. After that look, the files of this PC the proof read are
looked at again too (size, time, identity, as they were before they were read): one that changed or went means proving again.
What they were is kept in memory only, so a restart means proving again as well.

A proof may take as long as it needs while it moves: a step of it, a file compared, or bytes that arrive. The machine is stopped
when nothing moved for 40 minutes, or when a proof that took more than 10 minutes comes within 10 minutes of the machine's own
hour limit. The idle watchdog is told every 2 minutes that somebody is there. There is one proof of a machine at a time: a
`delete` that took the place of another waits for the proof of that one, under the same limits. A proof cut off by a restart is
not one of the 5.

For a workflow's send, right after the run or later, the proof replaces "every run ended as done", the tree and "no LoRA test
in `output/_tests`" of rule 6. The rest of that rule stays. A list that cannot be read, a time-out (25 minutes for the hashing,
the two limits above for all of it) or an agent that does not know the command: not proven, so stopped.

| Below `output/` | |
| --- | --- |
| Runs this rental's sends started; `_tests/<id>` named with `add_test(key, id)`; anything not in this table | Has to be here, byte for byte |
| `state_N` before the newest whole one (with `train_state.pt`) of the same folder | Left out and named, but only when that newest one is proven here. The newest states of a race's arms are needed too |
| `_queue.*`, `_update.*`, `_autostop.json`, `_autotests.json`, `_vram_measured.json`, `_test-start.lock`, `_model_cleanup.lock`, `_watchdog/`, `_fetch/`, `_cachepack/`, `_history/`, `_crops/`, `_regions/`, `_face_refs/`, a run's `remote_render/` | The programs' own notes: left out and named |
| Any other run or test | Not this workflow's: no delete |

What is left out is in `left_out` (`{what, why, files, size}`), for the workflow's result to show.

### Which program runs the sends

An older program that holds `send.lock` would treat these sends as made by hand. So the holder also locks `send.rules.lock`
and writes `send.rules.json` (`{"rules": 1, "pid", "since"}`), which it takes away when it ends. `holder_state(home)` answers
`free`, `new` or `old`. A note counts only while that lock is held and its program runs; looks go one at a time
(`send.probe.lock`), and any doubt is `old`. `rent_and_send` and `end_rental` raise `SendBusy` while it is `old`.

### What it cannot do

- The machine counts from the start of its own program. What vast.ai bills before the container starts is not in it.
- A machine whose key works at start-up and is refused later cannot stop itself. It keeps asking, and says so at contact.
- An older program that takes `send.lock` after a rent does not know these rules, and nothing here can stop it. So a
  workflow's `delete` is kept as `after: "stop"` with `flow.then: "delete"`: such a program stops the machine, it never
  deletes it without the proof. A `hold` it takes for "leave running" and switches the watchdog off: then only the hour limit
  ends the machine.
- The traffic is planned, not measured: `mostTraffic` is counted in full, and vast.ai's bill is not compared with it.
