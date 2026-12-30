# The reference library

How reference images are listed, analysed once and remembered. This is the specification for
`posematch/library/` and the `python -m posematch` command line. A person is the `Person` record
of [joint-format.md](joint-format.md). The engine is any `PoseEngine` from
[posematch/contract.py](../posematch/contract.py).

A library is a named set of sources. A source is one folder (with or without its subfolders) or
one image file. The images of a library are analysed by an engine, and the result is saved. A
later search reads the saved numbers and does not run the engine on the reference images again.

## 1. Five rules

1. **Reference files are only read.** Nothing is written, renamed, moved or deleted in a source
   folder, and nothing is written next to the images.
2. **A scan never deletes saved analyses.** A folder that is missing (an unplugged drive) lists
   as empty, and a folder that cannot be read lists only part of its files. Treating either as
   "the files are gone" would throw away the analysis work. A scan only changes which files
   belong to which source. Saved analyses, people and thumbnails are deleted only by
   `library remove` and `prune`.
3. **A source that is missing, or could not be listed completely, loses no files** and is
   reported. Any error while listing a source, in any of its subfolders, counts as "not listed
   completely". The images that were found are still added.
4. **One transaction per analysed image.** A stop or a crash loses at most the image in
   progress.
5. **Saved numbers of different engines are never mixed.** Every read of analyses or people
   filters by `engine_id`.

## 2. The data folder

Default: `%LOCALAPPDATA%\RulZ Pose and Body Match\`. The command line and the window use
this default when `--data-dir` is not given; an empty `--data-dir` is refused. Every function in
`posematch/library/` takes the data folder as an argument.

| Path | Content |
| --- | --- |
| `library.sqlite` | The database (SQLite, WAL mode; the files `library.sqlite-wal` and `-shm` belong to it) |
| `thumbs/` | Thumbnails, section 7 |
| `index.lock` | The lock file, section 6 |
| `marks.json`, `marks.lock` | What the user marked, and its lock file, section 13 |

The window also keeps `settings.json`, `inputs/`, `handover/` and `logs/` in this folder.

## 3. The database

Every connection sets `PRAGMA foreign_keys = ON`. Writes are grouped with `BEGIN IMMEDIATE`.

### meta

`meta(key TEXT PRIMARY KEY, value TEXT)` holds `schema_version` (1) and `format_version` (the
contract's `FORMAT_VERSION`). A database whose stored values differ from the code's is not
opened: the error names the stored and the expected values, and nothing is migrated or
overwritten. A database with tables but no `meta` table is refused too. A damaged file gives a
`LibraryError` that names it and the way out: close the app, rename `library.sqlite` together
with its `-wal` and `-shm` files, then add the libraries again. The app never does that itself.

### libraries

| Column | Meaning |
| --- | --- |
| `id` | Primary key |
| `name` | Unique, compared case-insensitively (`COLLATE NOCASE`) |
| `created_utc` | ISO 8601 time |

### sources

| Column | Meaning |
| --- | --- |
| `id` | Primary key |
| `library_id` | The library; deleted with it |
| `path` | Absolute path as the user gave it, for display |
| `key` | `os.path.normcase(os.path.abspath(path))`; `(library_id, key)` is unique |
| `kind` | `folder` or `file` |
| `recursive` | 1 if the folder's subfolders are included; 0 otherwise, and for a file |

### files

One row per image file, even when several sources or libraries contain it.

| Column | Meaning |
| --- | --- |
| `id` | Primary key |
| `key` | `os.path.normcase(os.path.abspath(path))`; unique. On Windows `C:\A\b.jpg` and `c:\a\B.JPG` are the same file |
| `path` | The spelling found on disk at the last scan, for display and for opening the file |
| `size`, `mtime_ns` | From the last scan or analysis; NULL if the file could not be stat-ed |

### source_files

`source_files(source_id, file_id)`, primary key on both; deleted with either side. It is the
membership of a source: the files of its last complete listing, plus those found since by listings
that were not complete. The files of a library are the union
over its sources; a file in two sources counts once.

### engines

`engines(engine_id TEXT PRIMARY KEY, has_joint_conf INTEGER)`. A row is written when an engine
first analyses something.

### analyses

One row per file and engine, primary key `(file_id, engine_id)`; deleted with its file.

| Column | Meaning |
| --- | --- |
| `size`, `mtime_ns` | The file's size and modified time (nanoseconds) when it was analysed, read just before decoding |
| `status` | `ok` (people found), `no_person`, `unreadable` (could not be stat-ed or decoded), `engine_error` (the engine failed, or the file could not be read for a temporary reason, section 4) |
| `error` | The error text for `unreadable` and `engine_error`, else NULL |
| `width`, `height` | Pixels of the decoded, upright image; NULL if it was not decoded |
| `analyse_s` | Seconds in `engine.analyse` (for `unreadable`, seconds until the failure); the model load is never included |
| `analysed_utc` | ISO 8601 time |

### people

One row per person of an analysis, primary key `(file_id, engine_id, idx)`; deleted with its
analysis. `idx` 0 is the most prominent person (`sort_by_prominence`).

| Column | Meaning |
| --- | --- |
| `joints3d` | BLOB, 17 x 3 float32 little-endian (`astype('<f4').tobytes()`) |
| `conf` | BLOB, 17 float32 |
| `joints2d` | BLOB, 17 x 2 float32 |
| `x0`, `y0`, `x1`, `y1` | The person's box, REAL |
| `det_score` | REAL |

NaN is stored as NaN. `load_people(conn, file_id, engine_id)` reads the blobs back with
`np.frombuffer(...).reshape(...)`; each returned `Person` passes `validate_person`. A person that
fails `validate_person` when the engine returns it makes the image an `engine_error`.

Indexes: `source_files(file_id)`, `analyses(engine_id)`, `people(engine_id)`.

## 4. When an analysis is valid

An analysis is valid for a file and an engine when all three hold:

- it exists for that `engine_id`;
- its `size` and `mtime_ns` equal the file's (NULL equals NULL, so a file that cannot be stat-ed
  and was recorded as `unreadable` stays valid until it can be stat-ed);
- its `status` is not `engine_error`.

An `unreadable` analysis is valid like any other: the image is not tried again until its size or
modified time changes. An `engine_error` is tried again on the next run.

Apart from a failed `os.stat` (section 6), only damaged or unknown content makes a file `unreadable`. When reading fails for a reason that
can pass (`ImageReadError.temporary`: an error from the system, such as a file locked by another
program or a network failure, too little memory, or a missing pillow-heif package), the image is
saved as `engine_error` with the error text, so the next run tries it again. A file that can never be
opened is therefore tried on every run. Files that an older version saved as `unreadable` for such a
reason stay so until they change or the saved results are cleared.

## 5. The scan

The scan is the first step of `index`, with the lock held.

For each source of the library:

- A folder source lists the supported image files (`imageio.SUPPORTED_EXTENSIONS`, upper or
  lower case), in its subfolders too if `recursive`. The listing walks with `os.scandir` and
  records every error. Symbolic links to folders are not entered, and a folder reached twice is
  listed once.
- The app's own `thumbs/`, `handover/` and `inputs/` folders in the data folder are never listed, so the app
  does not analyse its own pictures when the data folder is inside a source.
- A file source is that one file, if it exists and has a supported extension.
- A source that does not exist is reported as missing. A source that hit any listing error is
  reported as not listed completely (on Windows a drive or a user folder often has subfolders that
  may not be listed). A missing source keeps its `source_files` as they were. For a source not listed
  completely the files that were found are added and none is removed.
- A source listed completely gets its `source_files` made equal to what was found; only the
  difference is written.
- Every file found is stat-ed and its `files` row is added, or updated if it differs (`path`, `size`,
  `mtime_ns`; a damaged modified time outside the range of a signed 64-bit number is held at the
  end of that range).
- The files are stat-ed one by one on a fast disk; when that turns out to be slow (a network
  drive), up to 16 at a time (`library/files.py`). `load_reference_set` does the same.
- A file that is already known but cannot be stat-ed now keeps its row and its saved analysis;
  without a valid analysis it is counted as "not listed". If the source itself is gone by then (a drive
  that dropped), the source is reported as missing and nothing of it changes.
- A file whose name cannot be saved (half a UTF-16 pair, which Windows allows) is skipped and
  reported.

The scan deletes nothing else. A file removed from a folder that was listed completely leaves
the library at the next scan; its `files` row, analysis, people and thumbnail stay until `prune`.

## 6. Index

`index_library(data_dir, library_name, engine=None, device="cpu", *, runner=None,
should_stop=None, on_progress=None)`. Give exactly one of `engine` and `runner`. With `engine`
the engine runs inside this process (an `InProcessRunner`, closed at the end). With `runner` (an
`EngineWorker` or an `InProcessRunner`) that runner is used and never closed: the caller owns it.
The command line uses an `EngineWorker` by default, which runs the engine in a separate process
(see [worker.md](worker.md)); `--in-process` runs it inside the command instead.

1. Takes the lock on the data folder: an exclusive lock held by the operating system on a byte
   of `index.lock` (`msvcrt.locking` on Windows, `fcntl.flock` elsewhere). `index`,
   `library remove` and `prune` hold it for their whole run. A second run that cannot take it
   stops at once with a message naming the data folder. A killed process releases the lock with
   its handle; the file stays on disk and does not block anyone. `library add` and
   `library list` do not take the lock.
2. Scans (section 5).
3. Goes through the member files sorted by `key`. A file with a valid analysis for
   `engine.engine_id` is left alone. A file known only through a source that was not listed this
   run, and without a valid analysis, is skipped and counted as "not listed": the drive may be
   gone, and nothing is recorded about it.
4. Analyses each remaining file:
   - `os.stat` the file. If that fails: `unreadable`.
   - `runner.analyse_file(path, thumbnail=True)`: the runner reads the image (if that fails:
     `unreadable`, or `engine_error` for a temporary reason (section 4), with the error text, and
     the model is not loaded for it), makes the thumbnail
     bytes, loads the engine on first need, and analyses. A load error, and a
     `NotEnoughVramError` in either phase, stop the run at once and record nothing for the
     image (the cause is the card, not the image).
   - `sort_by_prominence` on the people. An exception in the engine, a person that fails
     `validate_person`, or a worker that crashed or timed out on the image, gives
     `engine_error` with `"{type}: {message}"` (the thumbnail is still written when there is
     one). Five `engine_error`s in
     a row (not counting files that could not be read) stop the run by raising the last error, marked with
     the attribute `engine_error_streak` (the count). The command line turns it into one error
     line and exit code 1, with no traceback; the images finished before were saved. No person
     gives `no_person`.
   - Write the thumbnail (section 7), then save in one transaction: the `engines` row if new,
     the `analyses` row (replacing an old one for the same file and engine), its `people` rows,
     and the file's size and mtime in `files`.
5. `should_stop()` is checked before each image, and every half second while the scan lists the
   folders (a slow drive can take minutes). When it returns True the run ends cleanly
   after the image in progress, and the summary says `stopped`. A stop during the scan leaves the
   source being listed, and those after it, as they were. Running `index` again resumes,
   because the finished images are valid. A `KeyboardInterrupt` or a crash keeps every image that
   was finished before it.
6. `on_progress(done, total, path, status)` is called after each image. `total` is the number of
   images this run set out to analyse, `status` is a `str` (`ok`, `no_person`, `unreadable` or
   `engine_error`) that also has `.people` (the count) and `.error` attributes.

The returned `IndexSummary` has: `members`, `already_valid`, `analysed` (a count per status),
`not_listed`, `missing_sources`, `incomplete_sources` (path and first problem), `unusable_names`
(files skipped because their name cannot be saved), `thumbnails_failed` (section 7), `to_do`,
`stopped`, `seconds` and `model_load_s` (None if the model was never loaded).

## 7. Thumbnails

For each image that could be decoded, whatever its status: a JPEG in `thumbs/`, longest side at
most 320 px (smaller images are not enlarged), quality 85, made from the RGB array already
decoded for the analysis. The file name is the SHA-256 hex digest of `f"{key}|{size}|{mtime_ns}"`
plus `.jpg`, using the `key` of the file and the `size` and `mtime_ns` of the analysis. It is
written to a temporary file in `thumbs/` and moved into place with `os.replace`. Nothing is
written for a file that could not be read. A thumbnail that cannot be written (on Windows, because
another program has the old one open) is tried up to three times, then counted in
`thumbnails_failed`; the analysis is saved and the run goes on. A thumbnail missing for that reason
is not made again while the analysis stays valid. `thumbnail_for_file(data_dir, conn, file_id)` returns the path
of a file's thumbnail, or None. Index never deletes thumbnails.

## 8. What `remove` and `prune` delete

Both take the lock.

- `prune` deletes every `files` row that no source references any more (its analyses and people
  go with it), and every thumbnail in `thumbs/` that does not belong to a current `analyses`
  row, and leftover temporary files. Only names the app makes are deleted (64 hex digits plus `.jpg`,
  and `tmp-*.tmp`); any other file stays, and nothing at all is deleted when `thumbs` is a link or
  junction. It returns the counts. It touches nothing outside the data folder, and no image file.
  With no database yet it returns zero counts and creates nothing.
- `remove_library` deletes the library and its sources (their `source_files` go with them), then
  runs `prune`. A file that another library still uses is kept.
- `remove_source(data_dir, library_name, source_path)` deletes one source and its `source_files`
  rows. The path is matched as `add_sources` matches it (`file_key`). It does not prune: `files`
  rows and saved analyses stay until `prune` runs, and no image file is touched. A file that
  another source of the library also reaches stays a member. An unknown library raises
  `LibraryNotFound`; a path the library does not have raises `SourceError` listing its sources.
  The `RemoveSourceResult` has `library`, `path`, `kind` and `members_left`. No command-line
  command uses it yet (the window does).
- `clear_analyses(data_dir)` deletes every `analyses` row (its `people`, for every engine, go by the
  cascade) and every file in `thumbs/` with a name the app makes, as `prune`
  does (nothing at all when `thumbs` is a link or junction),
  and keeps the libraries, sources, `files`, `source_files` and `engines`. It takes the lock (a held
  lock raises `LockHeldError` and nothing is deleted), and with no database yet it returns zero counts
  and creates nothing. Afterwards it truncates the WAL and runs `VACUUM`, so the deleted poses do not
  stay readable in the database file; if a reader prevents that, `compacted` is False and the
  deletion still stands. Once the delete is committed nothing raises: a thumbnail that cannot be
  deleted (or a thumbnails folder that cannot be listed) is counted in `thumbnails_failed` and the
  rest is still deleted; the next analysis replaces a leftover thumbnail of the same name. The
  `ClearResult` has `analyses`, `people`, `thumbnails`, `thumbnails_failed` and `compacted`. The
  window's "Clear saved results" button in Settings uses it.

## 9. Command line

`python -m posematch [--data-dir DIR] COMMAND ...`

Exit codes: 0 done, 2 bad arguments or input (a path that does not exist, an unknown engine, an
unknown library), 1 a failure the user must fix (the model cannot load, the data folder is in
use, the database has another version, `index` stopped after five engine errors in a row) with a
one-line message, and a traceback only for bugs. Output never fails on a character the console
code page cannot encode: stdout and stderr replace it with a backslash escape.

| Command | What it does |
| --- | --- |
| `library add NAME PATH... [--no-subfolders]` | Creates the library if needed and adds the paths: a folder as a `folder` source, a file as a `file` source. If any path does not exist or is not a supported image, nothing is added (exit 2). A path the library already has changes nothing and is reported. Does not scan or analyse |
| `library list` | Each library with its sources, its number of member files as of the last scan, and per `engine_id` how many have a valid analysis. Reads the database only: no folder walk, no stat |
| `library remove NAME` | Removes the library and prunes; prints what was deleted and that no image file was touched |
| `prune` | Prunes; prints the counts |
| `index NAME --engine ENGINE [--device DEVICE] [--in-process]` | Scans and analyses (`--device` defaults to `cpu`). The engine runs in a worker process that starts only when an image needs it and ends with the command; `--in-process` runs it inside the command (debugging). Prints one line per image, such as `[12/340] <path>: ok, 2 people`, then a summary. Not enough VRAM stops the run with one line (the card, free MiB, needed MiB, free MiB of each card when known; exit 1) and records nothing for the image |

Ctrl+C during `index`: the first press asks for a stop after the image in progress and the run
prints "stopped; run index again to resume" (exit 0). A second press raises `KeyboardInterrupt`
at once. The previous signal handler is restored when the command ends.

## 10. Ranking

`python -m posematch [--data-dir DIR] rank IMAGE --library NAME --engine ENGINE [--device DEVICE]
[--in-process]
[--person N] [--top N] [--pose-weight W] [--facing-weight W] [--combine average|product]
[--no-mirror] [--json FILE]`

`rank` takes an input image and a library and lists the library's references, best match first,
with groups for the references that cannot be ranked. Defaults: `--device cpu`, `--person 0`,
`--top 20`, weights 0.5 and 0.5, `average`, mirroring on. In code:
`rank_library(data_dir, library_name, engine_id, has_joint_conf, query, *, weights, allow_mirror)`
in `posematch/library/rank.py`, which returns a `RankResult`.

`rank_library` is two steps, which a window that re-scores one library on every slider move calls
itself: `load_reference_set(data_dir, library_name, engine_id, has_joint_conf)` does everything
that does not depend on the query (the read transaction, the `os.stat` calls, the groups, stacking
the saved people of each scorable file, and their facing) and returns a
`ReferenceSet`; `rank_references(refset, query, *, weights, allow_mirror)` scores it and builds
the `RankResult`. The `tick` of `load_reference_set` is called now and then during the `os.stat`
calls, and an exception of it ends the load. The set keeps no database connection and its arrays are read-only;
`rank_references` never changes it, so one set can be scored again and again, from any thread.
With `last=LastComparison()` (one per thread, kept by the caller) a call that changes only the
weights reuses the comparison of the call before, with the same result. `enough(people)`, for a
caller that shows only the top, is asked with the best entries so far (512 first, then more); once it
says True no more are made, and `people` and `ranked` end there.
Reload the set when the library, its files or the engine change. `RankedEntry.file_id` is the
`files` row; it is not part of `to_dict()` or the JSON file.

### What `rank` reads and writes

`rank` changes no saved data. It opens `library.sqlite` read-only (it does not create the
database or the data folder, and it does not take the lock), changes no row, makes no thumbnail
and does not walk the library's folders. One side effect comes from SQLite itself: to read a
database in WAL mode it needs the two helper files `library.sqlite-wal` and
`library.sqlite-shm` next to it, and a read-only connection creates them when they are missing
and cannot remove them when it closes. They hold no data of `rank`'s; the next command that
writes to the database cleans them up when it closes. It reads the library's stored membership (as of the last `index`
scan), the saved analyses and people of the engine named by `--engine`, and the `os.stat` of
each member file. It works while an `index` run is writing, and sees only committed data, all
of it from one read transaction (one snapshot). The
only file it ever writes is the `--json` file, where the user asks for it. A reference file is
only stat-ed, never opened.

Saved numbers of other engines are never read for ranking (section 1, rule 5). The engine's
`has_joint_conf` is passed to the scorer (`score_batch` and `facing_batch`), so an engine without
per-joint confidence does not get the "facing uncertain" mark on back views.

### Where each reference goes

Each member goes to exactly one place. The checks run in this order and the first that applies
wins:

1. The file does not exist or cannot be stat-ed: group `missing`, "File not found". A file that
   is gone is never in the ranked list.
2. There is no analysis for this `engine_id`, or its `size` or `mtime_ns` differs from the
   file's current values: group `not_analysed`, "Not analysed yet: run index". A file changed
   since the last `index` is not analysed by `rank`.
3. Status `engine_error`: group `engine_error`, with the stored error text.
4. Status `unreadable`: group `unreadable`, "Could not read file", with the stored error text.
5. Status `no_person`: group `no_person`, "No person found".
6. Status `ok`: the reference's person `idx 0` (the most prominent one) is scored. If the score
   is `not_enough_body` (docs/scoring.md section 9), the file goes to group `not_enough_body`,
   "Not enough body visible"; otherwise it is ranked.

Only person `idx 0` of a reference is scored, unless everyone is asked for (below);
`people_in_reference` says how many were saved.
The input image is analysed live; `--person N` chooses which of its people is the query (0 is
the most prominent, as for references).

### Order

The ranked list is sorted by `total`, highest first. Equal totals are ordered by the file's
`key`. Each group is sorted by `key`. Scoring uses the batch scorer: `score_batch` and
`facing_batch` score all the references at once (docs/scoring.md section 13), and each
reference's result equals what `score_pair` and `facing_of` give for it, within the tolerances of
the equivalence test. So two references whose totals differ by less than those tolerances (at
most 0.00001 points, near a facing angle of 0 or 180 degrees) can be in the opposite order from a
ranking made with `score_pair`. A reference's result does not depend on the other references, so
two identical references always tie and are ordered by `key`.

### Everyone in a picture

`rank_references(..., everyone=True)` also scores the other saved people. The default is off, and
off nothing differs from a ranking that knows only the main people (`idx 0`). The command line and
its JSON file have no such option.

- **Who is scored.** `load_reference_set` always loads everyone: the main people first, in key
  order, then the others by key and `idx`. `ReferenceSet.main_people` is the number of main people
  and `file_of[i]` the row of the main person of row `i`'s file. Another person is left out when
  the longer side of their box is less than `MIN_OTHER_SIZE` (0.25, a starting value) of the main
  person's; the longer side, so that someone lying beside a standing person counts. A box that is not
  usable (not finite, no width or height) leaves nobody out.
- **On their own.** Each person has their own score, mirrored state, facing and in-frame values.
- **The result.** `RankResult.people` has every person that could be compared, best first; equal
  totals are ordered by the file's `key`, and within one file by `idx`. `RankResult.ranked` has the
  best person of each file, in the same order. With `everyone` off, `people` is the list `ranked`.
- **Counts.** `scored`, `members` and the groups count files. A file is in `not_enough_body`, once,
  only when nobody in it could be compared.
- **Damage.** A saved main person whose joints have the wrong length is a `ValueError` when the set is
  loaded; another person like that is left out.
- **Again.** `LastComparison` keeps one comparison and makes a new one when `everyone` changes; a
  change of the weights reuses it, on or off.

`RankedEntry.person` is the `idx`, `box` the person's box (x0, y0, x1, y1) and `image_size` the
width and height of the picture, both in pixels of the upright picture and `None` when not usable
or not saved. `row` is the person's row in the arrays of the `ReferenceSet`; a ranking looks the box
and the size up there when they are read. None of the four is part of `to_dict()` or the JSON file.

### The order of work

1. Check the arguments: weights finite (their sum too), not negative and not both zero; `--top` at least 1;
   `--person` at least 0; `--json` ends in `.json`, is not the input image, and its folder
   exists (the folder is checked after the library). Exit 2.
2. Create the engine by name. Exit 2 if unknown.
3. Open the store read-only and check that the library exists, before the model loads. Exit 2
   if there is no data yet or no such library; exit 1 if the database has another version.
4. Load the input image. Exit 2 if it cannot be read.
5. Analyse the input through the runner: an `EngineWorker` (a separate process, started now) by
   default, or the engine inside the command with `--in-process`. Exit 1 if the model cannot be
   loaded, if there is not enough VRAM (one line with the card, free and needed MiB), if the
   worker crashes or times out or the engine fails on the input image (one line), or if no
   person is found in the input image; exit 2 if `--person N` is beyond the people found (the
   message says how many were found).
6. Close the runner, also after an error: the worker process ends and frees its memory and VRAM
   before the library is loaded and ranked.
7. Rank and print.

### What is printed

Plain ASCII. A header: the input path, "person N of M" with its facing label and yaw, the
`engine_id`, the library and its member count, and how long scoring took for how many
references. Then the top `--top` ranked entries, one per line: place, total with one decimal,
the path, `pose X / facing Y`, `mirrored` when the reference matched better flipped, `k/10
limbs`, the reference's facing label, and `(facing uncertain)` when the front/back check failed.
Then each non-empty group: its name and count, the first 10 paths and "... and K more". When
nothing was scored and the library has valid analyses by another engine, one line names it and
says to run `index` with the engine asked for, or to rank with that engine.

### The JSON file

`--json FILE`: the file name must end in `.json` (any letter case) and must not be the input
image itself, otherwise exit 2 before the model loads. It writes UTF-8 JSON through a temporary file in the same folder and `os.replace`,
piece by piece, so a large result is never one string in memory.
It holds `library`, `engine_id`, `settings` (weights, `combine`, `allow_mirror`,
`has_joint_conf`), `members`, `scored`, `scoring_seconds`, every ranked entry in full
(`path`, `key`, `total`, `pose`, `facing`, `facing_angle_deg`, `mirrored`, `limbs_compared`,
`facing_uncertain`, `reference_facing`, `reference_yaw_deg`, `people_in_reference`,
`thumbnail`), every group in full (`missing`, `not_analysed`, `engine_error`, `unreadable`,
`no_person`, `not_enough_body`; entries have `path`, `key` and `error`), `other_engines`, and
`input` (its path, the chosen person, how many people were found, and its facing). Paths are
strings, and the file has no NaN (a number that is not finite is written as `null`).

## 11. View filters

`posematch/library/view.py` chooses which ranked entries are shown, given `RankResult.people`. It
scores nothing again and changes no order. `ViewFilters` has `min_score`, `facings` (of
`FACING_GROUPS`; empty means all), `arms_in_frame`, `legs_in_frame` and `min_limbs` (compared limbs),
and `hidden`, the file keys of the pictures the user hid (section 13): none of them is shown or
counted. `hidden` is not a search option, so it does not count for `narrows`.

- `visible_entries(entries, filters, top_n)`: the people that pass every filter, of those the best
  one of each file, and of those the first `top_n`. So a file is shown when any of its scored people
  passes, with that person.
- `facing_group(yaw)`: by the size of the yaw, so left and right, and a mirrored match, are the
  same group: below 22.5 `front`, below 67.5 `three_quarter`, below 112.5 `profile`, otherwise
  `back`. An entry without a facing is in no group and is hidden when `facings` is not empty.
- `facing_counts(entries, filters)`: for each group, the number of files `visible_entries` would show
  with only that group picked, under every other filter and without `top_n`. A file whose people face
  different ways counts in several groups.

`RankedEntry.arms_in_frame` is true when the person shows both shoulders, elbows and wrists,
`legs_in_frame` when they show both hips, knees and ankles (confidence at or above
`CONF_THRESHOLD`). Neither is part of `to_dict()` or the JSON file.

## 12. New-files check

`check_library(data_dir, name, engine_id, cancelled=None)` in `posematch/library/check.py` answers
"how many images would `index` analyse now?" without doing it. It returns a `CheckResult`:

| Field | Meaning |
| --- | --- |
| `new` | Listed files with no analysis for this `engine_id` |
| `changed` | Listed files with an analysis that is not valid (section 4): another size or modified time, or `engine_error` |
| `todo` | `new + changed`, the images the next `index` would analyse |
| `unchecked` | The paths of the sources that are missing or could not be listed completely |
| `cancelled` | True when the check was stopped; the other fields are then 0 or empty |

The sources are listed and their files stat-ed as the scan does it (section 5). Each file counts
once, also when several sources reach it, and a file already analysed through another library is
not counted. Not counted either: a file whose name cannot be saved, a member that is no longer
listed, and a known file that cannot be stat-ed now. A new file that cannot be stat-ed is counted
(`index` records it as `unreadable`). Files that an unchecked source did list still count, except
when the source itself is gone while its files are stat-ed.

The check is read-only: it opens the database as `rank` does (section 10), takes no lock and loads
no model. The connection is closed while the folders are listed, so the database can be written
or the library removed meanwhile; a library that is gone at the end raises `LibraryError`.
`cancelled()` is called on the calling thread, between sources and every few hundred files.

## 13. Marks

`posematch/library/marks.py` remembers what the user marked on reference pictures: **pinned**,
**hidden** and **used**. They are kept in `marks.json` in the data folder, not in the database, so
`prune`, `remove_library` and `clear_analyses` leave them alone. The keys are the database's file
keys (`store.file_key` of the path), so a mark belongs to the picture in every library. A picture
that is moved or renamed has no marks under its new path.

```json
{"version": 1, "files": {"<key>": {"pinned": true, "used": true}}}
```

Only true marks are written, and a key without marks is removed. Pinned and hidden exclude each
other: setting one removes the other. Unknown fields and marks are kept.

`Marks.load(data_dir)` returns `(marks, warnings)` and never raises. A `Marks` object does not
change: `get(key)` returns a `Mark`, `keys("hidden")` a `frozenset`, `len()` counts the marked
pictures. `change(keys, pinned=True)` and `clear("used")` take `marks.lock` (not `index.lock`, so
marking works during an analysis; waited for up to 2 seconds), read the file again, apply only that
change, replace the file atomically and return a new `Marks`. When nothing would change, nothing is
written. They raise `MarksError` (a `LibraryError`) with a sentence for the user.

A damaged file is moved aside as `marks.json.corrupt-<UTC time>`, never deleted or overwritten; if
it cannot be moved it stays and nothing is saved. A file of a newer `version` is read as far as it
is understood and never overwritten.

The window (`posematch/ui/shortlist.py`) reads the marks at start, and again when it becomes active
and `marks.json` has changed. It writes on a thread of its own, one change after the other, shows a
change when it is saved, and at its close waits up to 10 seconds for what is still to be written.
"Used" is set after a copy of the image, a save or a dropped drag has succeeded.

## 14. Grouping similar poses

`group_similar(ids, joints3d, conf, ...)` in `posematch/library/grouping.py` folds bursts of
near-identical results. It reads no database and no file. `ids` are the results after the filters,
best first, as `(file_id, person, mirrored)`, with their saved, unmirrored joints and confidences.

- Going down the list, a result joins the first (oldest) group whose best result it is close to,
  else it starts a group. Only a group's best is compared, never the other members.
- Close: these three are all at or over the limit (`GROUP_LIMIT`, 85, from 0 to 100), less 0.00001
  for rounding, so that identical pictures fold at 100 too: the pose score, the facing score, and
  100 - (100 - the worst limb's score) / `WORST_LIMB` (2.5). The last one is there because the pose
  score is a mean over about ten limbs: a forearm turned by 40 degrees alone still gives 95. At 85 no
  limb may be off by more than about 34 degrees.
- Limbs that one of the two pictures does not show are not compared. So at most `MAX_ONE_SIDED` (1)
  of the shoulders, elbows, wrists, hips, knees and ankles may be seen in only one of them; else a
  waist-up picture would be close to a standing and to a sitting person. A pair that cannot be
  compared, or has no facing score, is not close.
- A picture that shows both hips is never close to one that does not. With a hip unseen the lean of
  the upper body is not compared, so a person bent forward with the head upright would be close to
  a standing one. A hip counts as seen as in the rule above.
- What still folds although a person may call it different: the head turned (by 45 or 80 degrees
  with both ears seen, as the head's limb runs from the neck to the middle of the ears), and a limb
  whose one end is unseen (a forearm raised straight up is close to an arm hanging down with that
  wrist unseen), and two waist-up pictures that both miss a hip, one person bent forward and one
  upright. What is kept apart although the pose is the same: two pictures of which one has lost
  both ankles at the edge of the frame.
- 85 was chosen on made-up bursts of 10 with every joint moved at random: 1 cm folds into one tile,
  2 cm into 1.3 on average, 3 cm into about 5. At 95 a 2 cm burst does not fold at all. Real bursts
  have not been measured.
- A mirrored result is compared as shown, as the mirror image of the saved person
  (`mirror_joints3d`). The scoring itself runs with `allow_mirror=False`. The group's best is the
  query; the other direction differs by rounding only. `has_joint_conf` changes nothing here.
- Only the first `MAX_GROUPED` (500) results are grouped. The rest come back in `singles`, and
  `not_checked` counts them. `groups` and `singles` hold every position of the input exactly once.
- A `GroupingCache` (one per thread) keeps how alike each pair is, so another limit or other
  weights reuse them; a pair not met before is still compared. It is bound to the caller's `token`
  and emptied by the next run with another one. It holds at most 1,500 different ids (about 20 MB) and starts
  again when a run would not fit.
- `cancelled()` is asked before each group. A stopped run returns `cancelled=True` and no groups.
- With `most` the run ends when that many groups have been started: enough for a caller that needs only
  their best results.

**In the window** (`posematch/ui/grouping.py`): "Group similar poses" in Search options, off at
start, and while it is on the slider "Similar" (`group_limit`, 50 to 100, start `GROUP_LIMIT`; the
settings file keeps both only when changed). The order is score, filters (hidden pictures too), best
person of each picture, grouping, "Show top", which therefore counts tiles. A tile that stands for
several shows its best result and a "+4" badge; the badge, Space or "Show similar" open them in the
same grid, with "Back" (or Esc) to the list. The summary counts tiles and the results they stand for,
and says when there were more than the first 500. The Pinned and Hidden chips are never folded, and
copying, saving, dragging, pinning and hiding act only on selected tiles. The comparison runs on a
thread of its own, latest request only, with copies of the saved poses of the results it compares, so
a replaced `ReferenceSet` is not kept. Until the new groups are known, and while the `ReferenceSet`
is let go, the screen is made of the groups known last and the list as it is now, without comparing:
what no longer passes leaves at once, the next of its group takes its tile and "Show top" applies. A
result that was in no group waits for the answer, and so do those after the first 500 when a better
one waits; with the set let go it is a tile of its own. With
more than `DERIVE_AT_ONCE` (2,000) tiles the answer is first given 100 ms, to redraw once. A
current or selected picture that was folded passes that to its group's tile. With Ctrl or Shift a
click on the badge selects like any other click. If the comparison fails, the plain list is shown and
a note says why.

## 15. Batch matching

Many input images, each matched against one library. `posematch/batch.py` (no Qt) has the records
and the matching, `EngineHost.start_batch` runs it, `posematch/ui/batch.py` names the files to save.
Nothing is written and no image is changed.

- **Settings.** `BatchSettings` is frozen: the weights, the mirror switch, everyone, the query
  options, the view filters, `top_n` (3, at least 1), and `group` with `group_limit`. It is taken
  when the batch starts, so a slider moved later changes nothing in it.
- **One input** (`match_input`) is matched as a search is: its most prominent person, changed by the
  query options, `rank_references`, then `visible_entries` on `result.people`. With `group` on,
  everything that passes the filters is grouped (section 14) and each group's best is kept, so
  `top_n` counts groups. Only the top of the list is grouped, more of it while that gives fewer than
  `top_n` groups, and grouping ends at the `top_n`th group; the result is the same as grouping it all.
- **Running.** `start_batch(token, library, paths, settings)` loads the reference set once, then
  takes the images one by one on the engine thread. A search is answered between two images.
  Ranking runs there too, so the scoring thread stays free for the window's sliders. `stop_batch`
  and `unload_now` end it (`unload_now` at once when the runner is a worker). It returns False while
  a batch or an analysis runs, and `start_index` returns False while a batch runs.
- **Signals.** `batch_row(token, index, BatchRow)` and `batch_progress(token, done, total)` for each
  image, then `batch_finished(token, BatchSummary)` or `batch_failed(token, HostError)`. After
  `set_engine` the rows still on their way are dropped, and the batch ends as finished and stopped.
  `shutdown` emits that end itself.
- **Rows.** `status` is `ok`, `no_person`, `not_enough_body`, `unreadable` or `engine_error`. A row
  keeps its people and its `top_n` entries, no image and no full ranking. An `ok` row with no entries
  has a sentence saying that nothing passes the filters.
- **Failures** are those of an analysis (section 6). A library that is missing or has nothing that
  can be scored, a model that cannot load and a full card fail the batch; nothing is noted on a row
  for them. A bad image stays on its own row. The fifth engine error in a row fails the batch, after
  its row. An image that reading ahead may have broken is tried once more on its own.
- **Another person** of a row: `rank_batch_row(token, row, person)` matches it on the scoring thread
  with the batch's own reference set and settings, without the engine, and emits
  `batch_ranked(token, index, BatchRow)` or `batch_rank_failed`. Only the latest request of each row
  is answered. The window's own scoring goes first. The reference set is kept for this until the
  next batch or `forget_batch`.
- **Names.** `pick_items(rows, picks, dest_dir, flip=False)` gives the items for `save_several`:
  `<input name>__<rank>__<reference name>`, the rank being the match's number in its row. A long
  name is shortened in the reference's part, and in the input's only when the input alone is too
  long, so the rank always stays. With `flip`, the mirrored matches are saved flipped.
- **The window** (`posematch/ui/batch_window.py`, its rows in `batch_list.py`) opens with the input
  panel's Batch button or with several dropped images; files that are not images are left out and
  counted. It is not modal, and closing it leaves the batch running while the main window shows how
  far it is. Closing the main window during a batch asks first. Once it has ended, closing the main window,
  Start again and Clear ask while a picked match has not been written by a save (`Item.saved`; in memory only).
  While a batch runs the main window searches as usual, but analysing, clearing saved
  results and changing libraries are off. The settings are those of the moment Start is pressed
  (`batch_settings`), grouping too, so "Matches per image" then counts groups. Every match starts picked. Changing the library or the
  engine, or clearing the list, calls `forget_batch`, so no row can be matched again. Save picks
  saves the picked matches with `pick_items` and `save_several` (one save of several at a time in
  the whole app) once the batch has ended and no row is being matched again, and marks what was saved
  as used.
