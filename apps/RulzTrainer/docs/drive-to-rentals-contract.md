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
- `Drive` entries know size and sha256, so the existing checks and sent records hold.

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
  draft or a send in progress uses is refused, as is one that is lent. Fleet's own removal of replaced run files waits for
  a lend to end.

## 6. Datasets (`hfzip.py`, planner, send)

A Drive zip keeps the plan kind `hf_zip` with `source.store = "drive"`, so that a place that was missed fails loudly
instead of uploading a folder. It has **its own record file**, `datasets/.rulz_drive_zips.json`: an older app version then
sees a plain folder and sends it as before, and never asks Hugging Face about a Drive file.

- Entry: `{store: "drive", uid, path: "<name>.zip", size, sha256, encrypted, packed?, unzipped?, save_cache, cache?}`. In
  the plan `commit` is there and empty. The lock works across programs. A name is in one of the two files only.
- `packed = {digest}` says that the zip was made **from** the folder here. `unzipped` keeps its meaning: the folder came
  out of the zip. Only a folder with `unzipped` may ever be deleted with its source. Never one with `packed`.
- Password key: `drive:<dataset name>:` in the existing file. It does not change when the zip is saved again.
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
  Drive after the new one is recorded.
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
- Dataset page: Save to Google Drive, Save again, Save cache for reuse. Datasets: add **Zip to Google Drive**.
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
list_sources(root=None, digests=True) -> rows with every key of hfzip._view's rows (repo_type "drive", repo_id "",
    revision "", link "", commit "") and: store "drive", uid, encrypted, packed (bool), missing_password (bool)
source_containing(path, root) -> row | None            # as hfzip's; the planner asks both modules
password_for(name, root=None) -> str | None; set_password(name, password, root=None)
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
