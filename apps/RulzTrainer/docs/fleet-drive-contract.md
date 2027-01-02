# Fleet downloads to Google Drive: contract

The user picks, per kind of file, where the Fleet's downloads go: this PC, Google Drive, or both. Drive files go
straight from the rented instance to Drive; they never pass through this PC. This PC stays the default, and a user who
never connects Drive sees no change.

A rented machine belongs to a stranger. It gets no reusable credential, and nothing it says is proof of anything.

## 1. Settings

- `settings["download_to"]`: `{kind: "pc" | "drive" | "both"}` in the Fleet's state.json, for
  `DRIVE_KINDS = ("samples", "maps", "best", "loras", "states")`. A missing kind is `"pc"`. A run's record may carry its
  own `download_to`, which wins kind by kind.
- `logs`, `probes` and the manual kind `tree` always go to this PC. `set_download` refuses another destination for them.
- *When* a kind is copied stays the existing rule (`settings["download"]`).
- A file in two kinds (a best LoRA is also in "every LoRA") goes to the union of their destinations.
- Drive can be chosen only while it is connected. Disconnecting is refused while a rule or a live run's own rule names
  Drive, unless `reset` is sent, which sets those to `pc`.
- A workflow's send pins every kind to `pc` on the run's record when it is made (`rulz_send._entry`), so nothing else has
  to know about workflows.
- Training state set to Drive only: the page warns that a lost run cannot be continued on another machine from it, and
  more strongly for interruptible rentals.

## 2. The Google side (`scripts/vast/rulz_drive.py`, standard library only at its top level)

- OAuth 2 for an installed app: the user's own client ID and secret (type "Desktop app"), PKCE (S256), a random `state`,
  a loopback redirect `http://127.0.0.1:<free port>` answered by a listener that lives for one sign-in, 5 minutes at
  most. Only scope: `https://www.googleapis.com/auth/drive.file` (the app sees only files it made).
- Client, refresh token and folder ids are in `~/.rulztrainer/google_drive.json`, written whole and owner-only where the
  system has file modes. Access tokens stay in memory. No value is logged, returned, put in an exception's text, or sent
  to an instance.
- A damaged or unreadable `google_drive.json` is an error that names the file. It is never read as "not connected", and
  never written over: the user deletes it and sets Google Drive up again. Uploads wait until then, as with `signed_out`.
- Errors have a kind: `signed_out` (invalid_grant), `quota`, `rate`, `offline`, `gone`, `refused`. The first four are
  "Google could not take it now".
- Folder: `RulZ AI Trainer` in My Drive, below it `<instance>/<job>/<path below the job>`. Folders are made under one
  lock shared by all programs on this PC, and their ids kept. A trashed or deleted folder is made again.
- **Every upload is a new file. An existing file's content is never replaced.** An old session address can then leave a
  stray file at worst.
- `begin(path, size, sha256)`: this PC asks Google for the file id first (`files.generateIds`), then makes the session
  with that id, the name, the parent folder and `X-Upload-Content-Length`. Returns the id and the address.
- `confirm(ids or a folder)`: id, name, parents, size, `sha256Checksum`, trashed, asked with this PC's own token; many
  files of a folder in one listing.
- `remove(id, name, parent)`: permanent, after Google's answer shows that name and parent.

## 3. The instance's side (`rulz_agent.py`: `drive-hash`, `drive-put`, `drive-state`)

- Built as `file-fetch` is: a detached program, the job as one JSON line on stdin, state file and lock in
  `output/_fetch` (the idle watchdog and the proof already know that folder).
- The session address is never on a command line, on disk, or in an answer or error text.
- `drive-hash` gives `{path, size, mtime, sha256}` from one open handle per file. `drive-put` opens the file once, checks
  it against that and sends from that handle. A file that changed is `changed`: the PC hashes it again.
- PUTs of a multiple of 256 KiB, `Content-Range`; the 308 answer's `Range` decides where it goes on. 5xx, 429 and a
  dropped connection are waited out, then asked with `bytes */size`. 404 or 410: `expired`. 401 or 403: `refused`, with
  Google's reason word only.
- No progress for 30 minutes ends it as `stalled`, so it cannot keep a rental awake.
- Several small files in one call: `drive-put` takes `{"files": [...]}` and `drive-state` `{"paths": [...]}`, and both
  answer `{"files": [...]}`, one state per file. One detached program sends the list, 4 files at a time; every state
  file names it before the first upload. When one of the files is refused, none is started.
- Allowed address: https, host `www.googleapis.com`, path under `/upload/drive/v3/files`. No redirect is followed.
- Paths: the checks of `files` (below the job's folder, no symlink).
- The snapshot reports `drive_running`.

## 4. The Fleet

- The caller splits a run's kinds by destination. `pull()` keeps its meaning (to this PC). `drive_push(inst, key, kinds)`
  is the Drive part, in its own lane `drive`, with an exclusion that holds across programs.
- Small files go together (`rulz_drive.send_small`: up to 50 files and 64 MB), all others one after the other. One call
  asks Google for the ids; all records are written before the one `drive-put` that has the addresses; only the files that
  `confirm` then shows are on record as saved. A file that is not simply done there (still missing, changed, no checksum
  yet, a full Drive, an answer that cannot be used), and one whose upload was going when a program ended, goes the
  single way (`send_file`), which asks Google about it first.
- The run's record, all written by this PC:
  - `drive_pending: {path: {id, parent, name, kinds, size, mtime, sha256, began}}`, written before the address is sent.
    After a restart these are asked about first.
  - `drive_files: {path: the same + at}`, only after `confirm` gave the same id, name, parent, size and SHA-256, not
    trashed. The instance's "done" is only the hint to ask.
  - A newer version of a file: the old id is removed after the new one is confirmed.
- The final pass hashes every file again; passes during a run go by size and time.
- `folder`, `downloaded`, `downloaded_files` keep describing this PC only.
- `final_pull` and the two parts:

| | this PC | Drive |
| --- | --- | --- |
| to do | `final_pull` | `drive_final` |
| done | `pulled_final` | `drive_done` |
| gave up | `pull_fails >= PULL_RETRIES` | `drive_fails >= PULL_RETRIES` |

  Each part has its own flag, so today's code for `final_pull` does not change. Wherever `final_pull=True, pull_fails=0`
  is set, `drive_final=True, drive_fails=0` is set as well when the run has a Drive destination, through one helper.
- "Google could not take it now" is no failure that counts: one event `drive_waiting`, then tries with a growing wait
  (1 minute up to 30). Only `gone`, `refused` and errors on the instance count into `drive_fails`; at the end the event
  `drive_failed`. Nothing goes to this PC in silence.
- Training states: `drive_states` holds a state whose files are all confirmed. `drive_states_final` and
  `drive_state_fails` stand beside `states_final` and `state_pull_fails`, and `_states_due` / `_states_failed` read both
  for the destinations the run has. After a newer state is confirmed and its files are asked for once more, the older one
  is removed from Drive permanently (trash would still fill the quota), as the older one on this PC is today. The last
  confirmed state is never removed.
- `downloading(key)` is true for a Drive upload too, and the checks before a stop, a destroy and a reboot also read
  `drive_running`. A move of the downloads folder and a pull of the same run do not wait for a Drive upload.
- `downloads.json`: PC entries keep their key. A Drive entry's key and `run` are `<run>#drive`, with `to: "drive"` and
  `of: <run>`, so an older program keeps them apart.

## 5. Before a destroy

- A file is safe when it is on this PC at its size (as today), or when its ledger entry holds, asked at that moment: the
  instance's file still has the entry's size and SHA-256, and Google's answer has the entry's id, name, parent, size and
  SHA-256, not trashed. The newest training state gets the same check when Drive is its only destination.
- What it proves: a whole, unaltered copy of what the instance sent. As with a copy to this PC, the content is the
  instance's word.
- Google says a file is not there, or it differs: only the files named are fetched to this PC, and the event
  `drive_fell_back` says so. When that fails the instance is stopped, not destroyed.
- Google cannot be asked: the destroy waits, one hour at most, then the instance is stopped, not destroyed.
- The after-run text names files that are not on Drive.

## 6. Routes (`rulztrainer/app/driveroutes.py`, `fleetroutes.py`)

- `GET /fleet/drive`: `{connected, state: "off" | "waiting" | "ready" | "again", folder_url, local, line}`.
- `PUT /fleet/drive/client`, `POST /fleet/drive/connect`, `DELETE /fleet/drive`: only from a browser on this PC and never
  on an instance (the key routes' rule). `connect` answers the Google address to open.
- `GET` and `PUT /fleet/downloads` gain `to` and `drive_kinds`. Download now (both routes) takes `to`, default `pc`.

## 7. Screens (new UI only)

- GPUs > Automatic downloads: a *Google Drive* block (state, Connect, Disconnect, Open folder, setup steps, which say to
  publish the Google project, because a sign-in of a project in testing ends after 7 days), and beside each kind's rule
  *Save to*. Logs and probe images say why they stay here.
- The Download dialog: *Save to*.

## 8. To prove with a real account before release (`scripts/vast/drive_probe.py`)

The probe uses small files of its own in the app's folder, removes them, and prints no secret:

1. a session address takes PUTs without an Authorization header, from a process that has no token;
2. an id made first is accepted by a resumable create;
3. more bytes than declared are refused;
4. `sha256Checksum` is there right after the upload, and how long it takes if not;
5. a second session, never finished, leaves the finished file as it was;
6. `trashed` is true for a file whose parent folder was trashed.

If 1 fails, the direct route does not work without a login on the rental. No access token is ever sent there instead: the
user decides again.

Not in this version: the classic UI, and removing Drive files when a run is removed. Getting files back from Drive inside
the app came later: see `drive-to-rentals-contract.md`.

Result, 2026-12-26, a real account: all six passed (4 at the first look; 6 after 5 seconds).

## 9. What the Fleet offers the routes (`rulz_fleet.py`)

- `DRIVE_KINDS` (tuple of kinds), `DESTINATIONS = {"pc": "This PC", "drive": "Google Drive", "both": "Both"}`.
- `Fleet.drive`: the one `rulz_drive.Drive` of this Fleet, made when first used.
- `Fleet.set_download(modes, every=None, run=None, to=None)`: `to` is `{kind: destination}`; `modes` may be `{}`.
  Raises `Refused` for a kind that stays on this PC, an unknown destination, and Drive while it is not connected. The
  answer gains `download_to`.
- `Fleet.pull_now(key, kinds, to="pc")`: `drive` and `both` only for `DRIVE_KINDS`, else `Refused`. A Drive result is
  `{"to": "drive", "sent", "mb", "error"?}`; `both` answers the PC's keys and `"drive": <that>`.
- `Fleet.drive_uses()`: `[{"run": key or None, "job", "kinds"}]`, the rules that name Drive (None: the general ones).
- `Fleet.drive_reset()`: sets all of those to `pc`.
- `downloads()` entries carry `to` (`"pc"` when missing) and, for Drive, `of`: the run's key.
- Events: `drive_waiting`, `drive_failed`, `drive_fell_back`, each with instance, job, run and a safe text.

## 10. After the reviews (2026-12-26)

- A last upload or download ends only when it covered every kind that the rules name by then; else it goes once more.
- When a rule changes, a run whose upload was given up is asked for again, each kind at its place of now.
- An upload by hand of a given-up run is followed by a normal last upload, which looks at every file.
- One upload may take `QUIET + size / SLOWEST` seconds at most, whatever the instance says.
- The newest training state listed with fewer files than on record is refused; nothing is removed.
- The hour that a destroy waits for Google starts anew once Google has answered a check.
- Known limit: a run that a program older than 5.27.0 saw to its end and downloaded is not sent to Drive afterwards. Its
  files are on this PC.

## 11. Tried on a real rental (2026-12-26)

One vast.ai instance (GTX 1650, Python 3.11), made-up runs, the Fleet's own code, a real account.

- LoRAs of 230 MB and 2.5 GB, sample images, an empty file and a training state (930 MB) reached Drive; the 2.5 GB file
  went at about 28 MB/s. "Both" put the images here too.
- The proof before a destroy passed for them, named the logs as not in Drive, and caught a file changed afterwards.
- No part of the sign-in and no upload address was found on the instance or in the Fleet's files.
- Not tried there: the automatic destroy itself, a run that really trained, a full Drive, Google's daily limits.
- As with downloads to this PC, the training state of a run that had ended before the Fleet first saw the instance is
  not fetched.
