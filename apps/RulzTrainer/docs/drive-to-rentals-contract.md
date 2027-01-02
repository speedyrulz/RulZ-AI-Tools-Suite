# Google Drive to rentals: datasets, LoRAs and saved caches

The other direction of [fleet-drive-contract.md](fleet-drive-contract.md): a rental downloads a file that this app keeps
in the user's Google Drive. The user's decisions (2026-12-26):

- A rental gets a file by a **temporary link to that one file** (to a throwaway copy of it, section 2). It never gets a sign-in, an access token or anything
  else of the account. Sharing ends when the download ends.
- Datasets: the app makes the zip (with an optional password), or the user picks a zip of their own.
- LoRAs: the ones Fleet saved to Drive, and any LoRA file of this PC uploaded through the app. No new permission: the
  scope stays `drive.file`.
- A LoRA from Drive is used to continue training from, and to make test images with.
- A dataset's cache is saved to Drive after a run and put back on the next rental.

## 1. What Google does (tested 2026-12-26 with made-up files of 3 MB and 130 MB)

- `files.download` gives an address that still needs the sign-in (403 without): of no use for a rental.
- `permissions.create {type: anyone, role: reader, allowFileDiscovery: false}` works under `drive.file`. Google allows no
  `expirationTime` on such a permission, so ending it is this app's job.
- `https://drive.usercontent.google.com/download?id=<id>&export=download&confirm=t` then answers `Range` with 206 and the
  right bytes, without a redirect. Without `confirm=t` a large file answers with a warning page (200, text/html).
- A file that is not shared (any more) answers **200 text/html**, not 401 or 403. Sharing took effect after 0.5 s and
  ended within 0.8 s.
- `files.copy` of 100 MB took 1.9 s and gave the same size and sha256. The copy, once shared, came whole over 8 connections
  (twice, 40 and 65 MB/s, to this PC) while the original stayed private. `files.list` finds shared copies by
  `appProperties` and by `visibility='anyoneWithLink'`. A deleted copy answered 404 within 0.2 s.
- From a rental (2026-12-26, GTX 1070 Ti in South Korea): 2 GB four times and 8 GB twice, each checked by sha256. All six
  were right; 1,434 answers were 206 without a redirect, plus one timeout that a retry mended. 8 connections gave 7, 18,
  29, 34 and 35 MB/s, 16 gave 39. A copy of 8 GB took 1.5 s and was open 0.5 s after it was shared. Daily limits were not
  reached; larger files and more downloads a day are untried.

## 2. Lending a file (`rulz_drive.py`)

The kept file is never shared. Each download gets its own **copy**, which is shared and then deleted.

- `with drive.lend(entry, seconds) as address:` is the only way to share. `address()` returns the copy's address, and may
  be called again: when the copy is gone it makes another. Leaving the block deletes the copy, on every way out.
- Order: `files.copy` into the folder `Lent` with `appProperties {rulz: "lent", until, pc, pid, began}`; check that the
  copy's size and sha256 are the entry's; then the permission; then a look at the address from this PC (`bytes=0-0`, up to
  30 s) before it goes to the rental. A copy is private until its marks are on it.
- `until` is a hard end, set once: 15 minutes + size at 2 MB/s, at most 12 hours. After it the copy is deleted, whatever
  the rental says, and the download fails with a readable line.
- **Google is the ledger.** Nothing about a lend is kept on this PC. `sweep_lent()` lists the files with the mark and
  deletes each one that is past `until`, or whose program on this PC has ended (`pc` is a random id of this PC kept in the
  Drive state file; pid and its start time as elsewhere). Another PC's live lend is left alone.
- The sweep runs at the first use of Drive in each program, right after a sign-in, and from the Fleet's loop: every minute
  while this program has a lend, else every 10 minutes while connected.
- Inside `disconnect` and `set_client` themselves (not in a route): delete every lent copy first. If that cannot be done
  they refuse with the reason; a second, explicit choice leaves them and names what stays shared.
- A copy needs its size again in Drive for that time: `room()` is asked first, and too little is a readable refusal.
- `lent()` gives the live lends (name, since, until) for the page.
- An id is as good as the address while a copy is shared. Copy ids are never kept, logged, shown or put in an answer. Ids
  of kept files stay out of settings, answers, logs and errors too.

## 3. The rental's download (`rulz_agent.py` FETCH_PROGRAM, `rulz_files.py`)

- Both allow lists take the Google address only in this exact form: https, host `drive.usercontent.google.com`, port none
  or 443, no user info or fragment, path `/download`, query exactly `id` (file id pattern), `export=download`,
  `confirm=t`. Redirects from it are followed only to the same form.
- For that host an answer of type `text/html` (any status), and 401, 403 or 404, is the state `withheld`: at the probe, in
  a range worker and in the single stream, **before** any byte is written, so finished ranges are kept.
- `fetch_signed` asks `address()` for a new address on `withheld`, as it does on `expired`. For Drive it waits 2, 4, 8 ... 60 s between
  rounds. When the rounds run out the message says that Google did not hand out the file (its daily limit for a shared
  file is a likely reason).
- At most 8 connections for that host.
- Cancel needs no new command: deleting the copy ends the detached download as `withheld`.
- One function builds the address and one test holds the allow lists of the PC and the agent to the same answers.
- A `DriveError` that waits (`rate`, `offline`) is tried again by the send like an ssh error; the others end it readably.
- When Google keeps refusing and the file is on this PC, the send offers the upload from this PC instead.
- `Drive` entries know size and sha256, so the existing checks and sent records hold. A file that the instance has already
  is not lent: `fetch-state` says done and `file-state` that it is there, with its size and sent record. The first alone
  may be that of an old download whose file was deleted there since.

## 4. Uploads from this PC (`rulz_drive.py`)

- `Drive.put(path, to, *, sha256, size, progress, cancel, began, pending) -> entry`: a resumable upload in 8 MB pieces with a
  time limit that fits a slow line (10 minutes a piece),
  asking Google where it got to after an error. The entry (id first) is recorded before the first byte, as for rentals.
  Done only when `confirm` says size and sha256 match. The file is refused when it changed while it was read.
- Every kept file carries `appProperties {rulz: kind, uid}`, so the library can be rebuilt from Drive.
- The session address stays in memory. After a restart an unfinished upload starts again; its record is settled as in
  the fleet contract (a file that Google has whole is taken).
- Free space is asked first (`room()`); too little is refused before anything is sent.

## 5. The library (`rulztrainer/drivelib.py`, `~/.rulztrainer/drive_library.json`)

Everything in Drive that is not a run's own file: `{"version": 1, "items": {uid: item}}`, own cross-process lock, written
through a temporary file. Item: `{kind: "lora" | "dataset" | "cache", name, id, parent, size, sha256, at, state:
"uploading" | "ready", ...}`. No passwords in it.

- The uid is the first 16 hex of the file's sha256: the same for a run's LoRA and after it moved to the library. The library
  is the only owner of a file's id, size, sha256 and parent; every other record holds the uid.
- An unreadable library is never written over: it says so and offers to rebuild from Drive.
- Drive folders below the app's folder: `Datasets/<name>/`, `LoRAs/`.
- `loras()` gives the library's LoRAs and the ones in run records (`drive_files` with kind `loras` or `best`), newest
  first, one row per sha256. When a run is forgotten or removed, its Drive LoRAs are written to the
  library before the record goes, so they stay in the list.
- `check(items)` asks Google (`confirm` + `problem`) before a file is offered for a send. A file that is gone, trashed or
  different is shown with that reason and cannot be picked.
- Removing an item deletes the file in Drive, always after a confirmation that names it. A file that a dataset, a saved
  draft or a send in progress uses is refused, as is one that is lent. One that this account's Drive does not have is only
  taken off the list, and the answer says so. Fleet's own removal of replaced run files waits for a lend to end, and for
  a send that names the file (`drive_uids`) to queue its run or end: the Fleet reads `sends.json` itself, and removes none
  while that cannot be read. The sweep of lent copies comes back to the ones that waited.
- A send finds a LoRA that its run replaced meanwhile by its sha256 in the run's `drive_old`. When the file is gone all the
  same, or Google keeps refusing, the same bytes on this PC go up instead, with a warning.

## 6. Datasets (`hfzip.py`, planner, send)

A Drive zip keeps the plan kind `hf_zip` with `source.store = "drive"`, so that a place that was missed fails loudly
instead of uploading a folder. It has **its own record file**, `datasets/.rulz_drive_zips.json`: an older app version then
sees a plain folder and sends it as before, and never asks Hugging Face about a Drive file.

- Entry: `{store: "drive", uid, path: "<name>.zip", size, sha256, encrypted, packed?, unzipped?, save_cache, cache?}`. In
  the plan `commit` is there and empty. The lock works across programs. A name is in one of the two files only.
- `packed = {digest}` says that the zip was made **from** the folder here. `unzipped` keeps its meaning: the folder came
  out of the zip. Only a folder with `unzipped` may ever be deleted with its source. Never one with `packed`.
- Password key: `drive:<dataset name>:` in the existing file. It does not change when the zip is saved again. The password
  of a replaced zip stays under `drive:<dataset name>:<uid>` until the library no longer has that zip: a send that was made
  with it asks by its uid. What is left of these keys is forgotten at the end of every save and sweep.
- `encrypted` is set from the zip itself. An encrypted source whose password is missing is refused in the plan, and its
  cache is never packed.
- `rulz_files.fetch_zip(remote, source, dest, drive=...)` is the only way in for Drive; `fetch_from_repo` refuses
  `store: "drive"`. Unpacking, marks, passwords and the disk check stay as they are.
- **From a dataset here** ("Save to Google Drive"): zip it (ZIP64; pictures stored, text deflated; with a password AES-256
  through pyzipper), wrapped in one top folder `<name>/`, hidden files and folders left out, into the app's temp folder
  after a check of free space. The folder's digest is taken before and after: changed in between is refused. The zip is
  then **read back** (opens, password right, every member's name, size and CRC) before it is uploaded.
  - The planner uses the Drive zip while the folder is unchanged, and sends the folder from this PC when it changed. The
    page then says so and offers **Save again**.
  - Save again uploads a new file and switches the record. The old zip is removed only when nothing uses it, else at a
    later sweep. The saved cache stays: it is matched picture by picture when it is put back.
  - A dataset that has a Hugging Face zip keeps it: the action is not offered.
- **From a zip here** (.zip only): name, file, optional password, checked with the existing safe-unzip planning before it is
  uploaded. The route takes a path of this PC and is for this PC only.
- Without a password the dialog says that anyone who had the temporary link could open the zip while a rental downloads it.
- Removing the source asks separately about the file in Drive.
- Colab and workflows: the folder here is used as a plain dataset; without it, a readable refusal.

## 7. Caches

- "Save cache for reuse" works for Drive sources. Pack on the instance as now, then the **rental uploads the pack straight
  to Drive** through an upload session, and the PC confirms size and sha256 with Google before the step ends. The cache
  step comes before stop or destroy and a pack that is being uploaded blocks both, within the existing one-hour limit.
  The pending pack is recorded before the address leaves, and settled at the next start when the limit ran out.
- A pack larger than the dataset's zip times 20, or than 200 GB, or than the room in Drive, is not uploaded.
- Agent: `drive-put`, `drive-hash` and `drive-state` take a pack as `--cachepack <name>`: exactly
  `output/_cachepack/<file>.rulzcache.zip` as `cache-pack-state` named it, nothing else outside a job folder.
- The cache record gets `store: "drive"` and `uid`. The previous pack is removed from
  Drive after the new one is recorded. While the datasets' record file cannot be read, nothing is recorded or removed: the
  next look tries again.
- A protected dataset's cache is packed with the dataset's password or not at all (as now).
- Putting back: `fetch_zip` with the cache record, the rest as now. A failure is a warning and the run computes the cache.
- A dataset from Hugging Face keeps its cache on Hugging Face.

## 8. LoRAs

- Value in a setting: `drive-lora:<uid>/<file name>`, with the uid of section 5. Allowed in `resume_from` only. One
  function recognises it, and the planner asks it before it looks for a file.
- Planner: a `files` entry of kind `link` with `source {store: "drive", uid, size, sha256, name}` and
  `dest models/sent/<sha12>/<name>`; a value that is not in the list or not checked is a blocker. `_w_files` fetches it
  through the Drive. The checked source is pinned in the send as a model link's is, so a restart plans without a network.
- Training on this PC, the Fleet queue, Colab and workflows refuse such a value with one readable line ("This LoRA is in
  Google Drive. Use Send to vast.ai, or download it to this PC first."), and the picker offers **Download to this PC**
  (`Drive.get(entry, path)`: with this PC's sign-in, to a `.part` file, checked, then renamed).
- An expert pair (`_high_noise` / `_low_noise`) is not offered for continuing in this version.
- **Test images on an instance** (built last, after a trial that shows that the settings in a file pass
  `loratest.validate`): a pick key `drive:<uid>`. Its settings come from the run record, else from the file's own
  `rulztrainer_config`, read when it is uploaded; a LoRA with neither is shown but cannot be tested, with that reason.
  Before `test-start` the file is fetched to `models/sent/<sha12>/<name>` and its settings are uploaded beside it. This is
  a job with progress and cancel; the start stays idempotent on `start_key`.

## 9. What the user sees

- GPUs > Automation keeps the connection. A **Google Drive** page or panel lists what is there by kind, with size, date,
  and Remove, and says when a copy is lent right now.
- Dataset page: Save to Google Drive, Save again, Keep the prepared cache in Google Drive. Datasets: add **Zip to Google Drive**.
- Train page, continue from a LoRA: **From Google Drive** beside the file button. Test images: Drive LoRAs in the list when
  an instance is the target.
- Send dialog: a Drive dataset reads "Google Drive zip, downloaded by the instance"; nothing of it counts as an upload.
- Privacy page, help and wiki say that a file is shared by link while a rental downloads it, who could use the link, and
  what happens when this PC goes off meanwhile.

## 10. Not in this version

Files that the user put into Drive outside this app, unpacking a Drive zip on this PC, 7z, the classic page (it shows Drive datasets, but does not make them),
`merge_loras` and other settings from Drive, Drive LoRAs in the Fleet queue, SaladCloud.

## 11. Order of building

1. Measure on a real rental (section 1; done). 2. Lending, the rental's download, uploads from this PC, the library. 3. Datasets.
4. Continue from a LoRA. 5. Caches. 6. Test images.

## 12. Interfaces fixed before parallel work

```
# scripts/vast/rulz_drive.py (standard library only)
lent_address(fid) -> str                      # the one builder; lent_address_ok(url) -> bool: section 3's exact form
lend_seconds(size) -> int                     # section 2's hard end
Drive.lend(entry, seconds=None)               # context manager -> address: Callable[[], str]
Drive.sweep_lent() -> int                     # copies deleted; Drive.lent() -> [{"name", "since", "until", "here"}]
Drive.put(path, to, *, size, sha256, marks, pending, began=None, progress=None, cancel=None) -> entry + {"at"}
Drive.get(entry, path, *, progress=None, cancel=None) -> None       # to this PC, checked, then renamed
Drive.marked(kind=None) -> [entry + {"marks"}]                      # files with an appProperties "rulz" of this app
Drive.begin(path, size, sha256, marks=None)   # as now, with marks
Drive.disconnect(leave=False), Drive.set_client(id, secret, leave=False)
    # DriveError kind "lent" when copies could not be deleted; leave=True goes on. .names has the names.
entry = {"id", "name", "parent", "size", "sha256"}; marks = {"rulz": "dataset"|"lora"|"cache", "uid": uid}
progress(done, total); cancel is a threading.Event or None; a cancel raises DriveError("cancelled", ...)

# scripts/vast/rulz_files.py
fetch_signed(...)                             # as now; state "withheld" asks again after 2, 4, 8 ... 60 s
fetch_from_drive(remote, drive, entry, dest, *, progress=None, cancel=None, sleep=...) -> {"dest", "size", "sha256"}
    # FilesError kinds: "withheld" (Google kept refusing), "expired" (the hard end), as now otherwise
fetch_zip(remote, source, dest, *, drive=None, entry_of=None, **as fetch_from_repo)   # entry_of(uid) -> entry

# rulztrainer/drivelib.py (~/.rulztrainer/drive_library.json; RULZ_DRIVE_LIBRARY_FILE overrides it for tests)
class Library(path=None): items(kind=None), get(uid), entry(uid), add(kind, entry, state, **more) -> uid,
    update(uid, **fields), drop(uid), rebuild(drive) -> int, loras(runs) , problem() -> str
uid_of(sha256) -> str                         # its first 16 hex
lora_value(uid, name) -> "drive-lora:<uid>/<name>"; parse_lora(value) -> (uid, name) | None    # the one predicate
class LibraryError(ValueError)                # its text may be shown
```

## 13. Interfaces for the features

```
# rulztrainer/drivezip.py: datasets/.rulz_drive_zips.json (section 6); QueueLock across programs
list_sources(root=None, digests=True, strict=False) -> rows with every key of hfzip._view's rows (repo_type "drive", repo_id "",
    revision "", link "", commit "") and: store "drive", uid, encrypted, packed (bool), missing_password (bool)
source_containing(path, root) -> row | None            # as hfzip's; the planner asks both modules
    # strict: ValueError when the record file cannot be read, instead of no rows
password_for(name, root=None, uid="") -> str | None; set_password(name, password, root=None)
    # uid: that very zip's, also after a newer one replaced it
save_dataset(name, password, *, drive, library, root=None, progress=None, cancel=None) -> row   # Save, and Save again
add_zip(path, name, password, *, drive, library, root=None, progress=None, cancel=None) -> row
remove_source(name, root=None, delete_folder=False) -> bool     # delete_folder only with "unzipped", never "packed"
set_save_cache(name, on, root=None); set_cache(name, {"uid", "sha256", "size", "saved"} | None, root=None)
uses(uid) -> [dataset names]                           # over the datasets folders the app knows
# plan entry of a Drive zip (rulz_plan.py)
{"path", "name", "kind": "hf_zip", "files": 0, "bytes", "protected", "save_cache"?,
 "source": {"store": "drive", "repo_type": "drive", "repo_id": "", "path", "commit": "", "uid", "sha256", "size",
            "encrypted", "cache"?: {"store": "drive", "uid", "path", "sha256", "size"}}}
# plan entry of a Drive LoRA: as a model link's
{"keys", "path": <drive-lora value>, "name", "bytes", "kind": "link", "standard": None, "dest",
 "source": {"store": "drive", "uid", "name", "sha256", "size"}}
# rulz_drive.py
class CachePack(str)       # as `job` of hash_files and send_file: the agent's --cachepack <dataset name>
send_file(..., marks=None)
```

## 14. The web API (for the page's builder)

All paths are below `/api/v1`. A refusal is `{"error": <code>, "message": <a sentence that may be shown>}` with the HTTP
status; more keys are named here. Every POST, PUT and DELETE wants the page's token. **PC only**: 403 `local_only` from
another device. **Not on an instance**: 403 `instance`. No answer holds a file id or an address of Google; files are named
by their uid (16 hex). Times are seconds since the epoch.

### The connection (`driveroutes.py`; PC only, not on an instance)

- `GET /fleet/drive`: as before, and `"note"`: what the user has to know about the last sign-in that worked, or "". A new
  sign-in for another account first deletes what is lent in the one before; when Google no longer accepts that one, the
  note says that a copy may still be open there. In the same account the downloads go on.
- `DELETE /fleet/drive`, body empty or `{"reset"?: bool, "leave"?: bool}`:
  - 409 `in_use` (without `reset`): `{"error", "message", "uses": [{"run": key | null, "job", "kinds": [..]}],
    "datasets": [name], "caches": [name]}`. `uses` are the download rules (as before), `datasets` the datasets with their
    zip in Drive, `caches` those of them with a saved cache there. Nothing has changed. `reset` sets the rules to This PC;
    datasets and caches stay listed and can be used again after the next sign-in with the same account.
  - 409 `lent`: `{"error", "message", "names": [file name]}`: a copy that a rental downloads now could not be deleted.
    `names` is empty when Google could not be asked. It is still connected; the rules are already reset if `reset` was
    given. Send the same body again with `"leave": true` to go on with the copies left shared.
  - 200: `GET /fleet/drive` and `"message"`.
- `PUT /fleet/drive/client`: the body as before plus `"leave"?: bool`; 409 `lent` as above.

### The library (`drivelibroutes.py`)

`GET /drive/library` (any device; empty with `line` on an instance):

```
{"state": "off" | "waiting" | "ready" | "again", "connected": bool, "local": bool,
 "line": text ("" when connected), "problem": text | null (the list cannot be used: offer Rebuild when it says so),
 "items": [{"uid", "name", "kind": "lora" | "dataset" | "cache", "size", "at": time | null,
            "from": job name | "" , "state": "uploading" | "ready",
            "problem": why Google no longer has it so | null (the last check's answer),
            "used_by": [{"kind": "dataset" | "settings" | "send", "name": dataset name | "", "text": sentence}],
            "removable": bool, "reason": why not | null,
            "dataset": dataset name | null, "value": the setting's text for resume_from | null, "pair": bool}],
 "checked_at": time | null,
 "lent": [{"name", "since": time | null, "until": time, "here": bool}] | null (null: Google could not say, see lent_error),
 "lent_error": text | null, "jobs": [job]}
```

Newest first. LoRAs of runs are in it too (`from` = the job, `removable` false). `value` is null for everything that cannot
be continued from: other kinds, an unfinished upload, one half of an expert pair. `lent` is up to 20 s old.

- `POST /drive/library/check` `{}`: asks Google about every file and settles unfinished uploads. Answer: the list.
- `POST /drive/library/rebuild` `{}`: takes in what Drive has with this app's mark. Answer: the list and `"added": n`.
- `DELETE /drive/library/{uid}` `{"confirm": true}` (after a question that names the file): the list and `"message"`. 409
  `in_use` with `"uses"` (as `used_by`, also the kinds `lent` and `unknown`: it cannot be read what uses it), 409
  `run`, 409 `busy` (an upload goes on), 409 `library`
  (damaged list), 409 `drive` (Google's refusal), 404 `not_found`. A file that the user renamed or moved stays in Drive;
  one that this Google account does not have is only taken off the list. `message` says which.
- These three: any device, not on an instance; 409 `not_connected` when Drive is off.
- `POST /drive/loras` `{"path": a .safetensors file of this PC}` (PC only, not on an instance): `{"job"}`; 400 `file`
  (not such a file), 409 `not_connected`, 409 `library`. The result: `{"uid", "name", "already": bool}`.
- `POST /drive/loras/{uid}/download` `{}` (PC only, not on an instance): `{"job"}`; the result `{"uid", "name", "path",
  "already"}`. It goes to `Google Drive/` below the downloads folder; `path` can go into `resume_from`. 409 `folder`: the
  downloads folder is not there.
- `GET /drive/jobs/{id}` and `POST /drive/jobs/{id}/cancel` `{}`: `{"job"}`; 404 `job` after 10 minutes or a restart.
- job: `{"id", "kind": "upload" | "download", "state": "running" | "done" | "failed" | "cancelled", "progress": 0..1,
  "text", "name", "uid": uid | null, "result"?, "error"?}`. The same press while it runs answers the same job.

### Datasets (`datasetroutes.py`; not on an instance)

`GET /datasets` has one more key at the top: `"drive": {"available": bool, "connected": bool, "line": text ("" when
connected: why not), "jobs": [job]}` (the saves, newest first; `available` false on an instance). Every dataset has two
more keys, always there:

```
"drive_save": "save" (no zip yet) | "again" (the folder changed since the zip was made) | "same" (nothing changed;
              saving once more can still give it another password) | null (do not offer it)
"drive": null | {"name", "uid", "size", "encrypted": bool, "has_password": bool, "missing_password": bool,
                 "packed": bool (false: a zip of the user's own), "changed_here": bool, "save_cache": bool,
                 "cache": {"size", "saved": time} | null, "note": text | ""}
```

- A dataset with its folder here keeps `source: "folder"` and has `drive` as well. `source: "drive"` is one whose folder is
  not on this PC: `exists` false, `images` null, `deletable` false; only the routes below work on it.
- `missing_password`: ask for it (PUT password); until then the dataset cannot be sent. `changed_here`: a send uploads the
  folder from this PC instead of the zip.
- `note` is a line to show beside the zip ("The zip in Google Drive was not made from this folder.").
- The plan of `POST /datasets/{id}/delete` says in `why` that the zip stays in Google Drive, and when the folder has changes
  that the zip has not. After it, the dataset stays in the list with `source: "drive"`.

Routes (each PUT, and Remove with `apply`, answers `"datasets"`, the new list, as well). `remote_note` can be in the answers
that take a password, as with Hugging Face.

- `POST /datasets/{id}/drive` `{"password"?: text | null}`: Save, and Save again. Left out or null: the zip keeps the password
  it has (a first save has none). `""`: no password. The page asks for it twice and sends it once. Answer `{"job"}`. 409
  `refused` (on Hugging Face already, not in the datasets folder, a folder name that Windows cannot take), `not_connected`,
  `busy`; 404 `missing` (no folder here); 503 `unavailable`.
- `POST /datasets/drive-zip` `{"path": a .zip of this PC, "name", "password"?: text}` (**PC only**): `{"id": the new dataset's
  id, "job"}`. 400 `file`, 400 `name` (not a possible name), 409 `name` (taken), 409 `not_connected`. The dataset is in the
  list when the job is done.
- job: that of `GET /datasets/jobs/{job}` with `kind: "drive"` and `"name"` (cancel: `POST /datasets/jobs/{job}/cancel`).
  `result`: `{"name", "id", "size", "encrypted"}`. A failed one has `error` and often `error_kind`: `"password"` (the zip needs
  one, or it is wrong: ask again), `"disk"`, `"zip"`, or Google's (`"quota"`, `"again"`, `"offline"`, `"rate"`, ...).
- `PUT /datasets/{id}/drive/save_cache` `{"on": bool}`: `{"id", "name", "save_cache"}`.
- `PUT /datasets/{id}/drive/password` `{"password": text}`: the password this PC keeps for the zip (`""` forgets it; the zip
  does not change): `{"id", "name", "has_password"}`. 409 `drive` with the reason (the zip has none).
- `POST /datasets/{id}/drive/remove` `{"delete_file": bool}` answers the plan: `{"id", "name", "folder": bool (it is on this PC),
  "size", "cache_size": n | null, "changed_here", "message", "token"}`. Then the same body with `"apply": true, "token"`:
  `{"id", "name", "deleted_file": bool, "message", "draft_rev": n | null}`. The folder is never deleted. When Google does not
  delete the zip or its saved cache, `deleted_file` is false and `message` says why, and what became of each: refused files
  are still in the library's list; one that was renamed or moved there, or that this Google account does not have, is
  taken off it. Without a folder
  here the dataset leaves the list and the settings (`draft_rev`: the draft's new rev). 409 `in_use` (a send may still need
  it, or the sends cannot be read), `changed` (ask for the plan again), `not_connected` (with `delete_file`; nothing was forgotten), `busy`.
- 404 `drive`: that dataset has no zip in Google Drive (the last three).
- No other answer about a dataset (pictures, look, check, undo) has these keys: its page reads them from the list.

### Send (`sendroutes.py`)

`POST /sends/preview`, for files of Google Drive only; everything else is as before:

```
datasets: {"name", "path": folder here | null, "files": 0, "bytes": the zip's, "kind": "hf_zip", "uploads": false,
           "label": "Google Drive zip, downloaded by the instance",
           "source": {"store": "drive", "uid", "size", "name": file name, "encrypted": bool, "cache": bool}}
files:    {"key", "name", "path": null, "keys": ["resume_from"], "bytes", "kind": "link", "standard": null, "default": "link",
           "options": [{"key": "link", "label": "The instance downloads it from Google Drive"}],
           "source": {"store": "drive", "uid", "size", "name"}}
```

- Neither counts in `datasets_upload_bytes`, `files_bytes` or `upload_text`, and with nothing else to send `needs_confirm` is
  false. A zip counts twice in `datasets_disk_bytes`, a LoRA once in `link_bytes`.
- Google is asked now whether the files are still there. One that is gone, or a Drive that is not connected, is a blocker
  (`key` `datasets`, `path` the dataset's name; or `key` `resume_from`), and `POST /sends*` with that preview answers 409
  `blocked`: nothing is rented for it. When Google does not answer, `zip_notes` says so about the zips.

### Test images with LoRAs of Google Drive (`testroutes.py`)

- `GET /tests/options` has `drive`, always:
  `{"loras": [{"key": "drive:<uid>", "label", "name", "job": text | null, "size", "at": time | null, "ok": bool,
  "reason": text | null, "note": text | null}], "error": text | null, "note": text | null}`.
  A row with `ok` false cannot be picked: show `reason`. Expert pairs are left out. For This PC `loras` is empty and `note` is
  one line ("LoRAs in Google Drive are tested on an instance only: choose one under Run on."), or null when there are none.
  `error`: the list is damaged, or (when there are rows) Drive is not connected; no Drive LoRA can be picked then. The list is
  up to 30 s old; a start reads it fresh.
- `POST /tests/check`: `{"key": "drive:<uid>"}` in `picks`. Such a pick's row also has `note`, and `driver` is filled when the
  first pick is one. 400 for the target `pc` or a key that is no longer listed.
- `POST /tests` with such a pick answers **202**, also on a repeat of the same `start_key`:
  `{"started": false | true | null (it may have started), "test_id": null | text, "where", "url": null | text, "repeat": bool,
  "message", "start": job}`. 409 `not_started`: the check failed, or another such start is on its way to that instance (one
  at a time). Without such a pick nothing changes.
- job: `{"id", "state": "fetching" | "starting" | "started" | "unknown" | "failed" | "cancelled", "cancelling": bool,
  "can_cancel": bool, "instance", "name", "pictures", "created", "bytes", "size", "frac": 0..1 | null, "file",
  "file_number", "files", "note" ("Trying again in N seconds"), "error", "message", "test_id", "url"}`.
- `GET /tests/starts`: `{"starts": [job]}`, newest first. `GET /tests/starts/{id}`: the job, or 404 (also after a restart).
  `POST /tests/starts/{id}/cancel` `{"confirm": true}`: the job, or 409 `too_late`.
- `GET /tests/{where}/{tid}`: such a contestant has `"source": "drive"` as well (its `run_id` can be null).
- `GET /tests/{where}/{tid}/pick/{cid}` of a LoRA in Drive: the usual fields and `"source": "drive"`, `"job": "drive-<uid>"`;
  `run_id` can be null (hide what acts on a run). Its download goes to `<downloads>/<instance>/drive-<uid>/` with a
  `config.yaml`.

### The Train page

- `resume_from` takes a library item's `value`. A start or a queue on this PC answers its usual refusal with "This LoRA is in
  Google Drive. Use Send to vast.ai, or download it to this PC first."
- `GET /train/datasets`: a dataset whose folder is not here has the `mark` "in Google Drive, not on this PC" (as Hugging Face
  zips: `images` null); a run on this PC with it is refused with a sentence that names it. Its other `mark` is "changed here
  since it was saved to Google Drive".
