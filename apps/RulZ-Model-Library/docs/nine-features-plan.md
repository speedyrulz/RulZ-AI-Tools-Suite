# RulZ Model Library: plan for nine new features

**Status: all steps are built and released** (2026-12-25, versions 0.13.7 to 0.21.0). The text below is the plan as it was
written on 2026-12-24 against version 0.13.6, kept as a record: line numbers and "will" are from then. What was really
built is in `contract.md`; where the two differ, the contract is right.

| Step | Version | Pull request |
| --- | --- | --- |
| 0 | 0.13.7 | [PR 985](https://github.com/speedyrulz/RulZ-AI-Tools-Suite/pull/985) |
| 1 | 0.14.0 | [PR 1014](https://github.com/speedyrulz/RulZ-AI-Tools-Suite/pull/1014) |
| 2 | 0.15.0 | [PR 1155](https://github.com/speedyrulz/RulZ-AI-Tools-Suite/pull/1155) |
| 3 | 0.16.0 | [PR 1161](https://github.com/speedyrulz/RulZ-AI-Tools-Suite/pull/1161) |
| 4 | 0.17.0 | [PR 1171](https://github.com/speedyrulz/RulZ-AI-Tools-Suite/pull/1171) |
| 5 | 0.18.0 | [PR 1174](https://github.com/speedyrulz/RulZ-AI-Tools-Suite/pull/1174) |
| 6 | 0.19.0 | [PR 1176](https://github.com/speedyrulz/RulZ-AI-Tools-Suite/pull/1176) |
| 7 | 0.20.0 | [PR 1177](https://github.com/speedyrulz/RulZ-AI-Tools-Suite/pull/1177) |
| 8 | 0.21.0 | [PR 1178](https://github.com/speedyrulz/RulZ-AI-Tools-Suite/pull/1178) |

Decided later: steps 3 and 4 were released automatically too (decision 1), and step 8 was approved for tags, favourites and
Holding only (decision 2). The checks under "What only you can test, on the PC" are still open.

Part 1 is the order, what each step gives and the decisions. Part 2 is for the builder. Paths in Part 2 are under
`apps/RulZ-Model-Library/rulz_model_library/` unless they say otherwise.

# Part 1: the plan

## Order and releases

One release at a time, each finished before the next starts, because most of them change the same files (`service.py`,
`library_tab.py`, `docs/contract.md`).

| Step | Version | What | Size | Risk | Why here |
| --- | --- | --- | --- | --- | --- |
| 0 | 0.13.7 | Fix unsafe download links (a bug found while planning) | Very small | Low | A safety fix; step 1 shows many more of these links |
| 1 | 0.14.0 | Missing models list + Inbox knows which workflow needs a file | Medium | Low | Most useful; both share one piece of code |
| 2 | 0.15.0 | True free space for WSL | Small | Low | Tells you the real room left before copying large files |
| 3 | 0.16.0 | Verified backup | Large | Medium | Protects what you can't replace |
| 4 | 0.17.0 | Repair a changed file from a good copy | Large | High | Can use the backups from step 3 |
| 5 | 0.18.0 | Reliable base model and kind | Medium | Low | Independent |
| 6 | 0.19.0 | Likeness scores on the Runs tab | Small to medium | Low | Independent |
| 7 | 0.20.0 | Keep both on purpose | Small to medium | Low | Independent |
| 8 | 0.21.0 | Tick several files at once | Medium | Medium | Last, because it reverses an earlier decision of yours |

Two things are fixed: step 0 comes before step 1, and step 3 before the "repair from a backup" part of step 4. Everything
else can be reordered or dropped. Steps 3 and 4 wait for your tests on the PC (decision 1), and nothing else is built on top
of an unmerged step. If you won't be at the PC for a while, steps 5, 6 and 7 go first and the version numbers shift.

## What each step gives you

**0. Link fix.** A workflow file can contain a download address that looks like `huggingface.co` to the app but that a
browser opens on another site. **Check a workflow** would show it as a trusted link. The app will refuse such addresses
and offer a search instead. You would have to open a crafted workflow and click the link for it to matter.

**1. Missing models and Inbox.**
- A new **Missing** view lists each model your workflows name that was not found, which workflows need it, one reason
  and one action: restore it from Holding, open the Inbox, show the same-named file, or open a link or search.
- It says "not found in the scanned folders", never "deleted", because the app can't know. A banner says when the
  answer is incomplete (a folder is off, WSL did not answer, a workflow could not be read).
- The Inbox shows "Needed by" and fills in the subfolder. If workflows disagree on the folder, it lists the choices
  and leaves the file unticked.
- Not included: downloading, renaming a download to the name a workflow uses, or reading ComfyUI's
  `extra_model_paths.yaml`.

**2. WSL space.** A card on the Space tab shows the size of the WSL disk file, the space used inside it, and the free
space on the Windows drive that holds it. Moves into WSL warn when that drive is too full. It never shrinks the file or
stops WSL.

**3. Verified backup.**
- You choose another drive. The app makes a `RulZ-Model-Backup` folder there and lists your trained LoRAs, favourites
  and files Civitai doesn't know.
- You tick, see a plan and confirm. Every copy is read back and checked. The original is never touched.
- **Check the backups** re-reads them later. An unplugged drive shows "Not connected", never "Missing".
- **Copy back** puts a lost file where you choose. It never overwrites anything.
- The backup drive also holds a list of what each file is and where it came from, so it stays usable if this PC is lost.
- Scans skip the backup folder, so it can't appear as duplicates or be cleaned up by the app.
- Not included: scheduled backups, network drives, or deleting old backups.

**4. Repair.** **Problems** offers **Repair from a healthy copy** for a file marked *Changed on disk*. The app proves the
good copy is good, writes and checks the replacement, and only then sends the damaged file to Holding and puts the
replacement in its place. If the damaged file reads differently each time, it stops, because that points to failing
memory or a failing drive. If the app or PC stops halfway, the next start finishes the repair.

**5. Base model and kind.** Clear family names in the filter, with "from: header / Civitai / you" beside them. You can set
either by hand; your choice survives renames and **Rebuild index**. The first scan after this update reads all model
headers again. It does not hash them again.

**6. Likeness scores.** Each saved step shows the Trainer's own score, with a badge on the highest in that run. Nothing is
ticked for you. A step the Trainer did not test shows no score.

**7. Keep both.** Mark a duplicate group as wanted. It leaves the totals and moves to a collapsed list. An extra copy
somewhere else brings the whole group back.

**8. Tick several.** Tags, favourites and Move to Holding for many files. A filter that hides a file also unticks it, so
you never act on something you can't see. Tags are added or removed; the other tags on a file stay. It warns when you are
about to hold the last healthy copy of a file. No bulk move or rename.

## Decisions I need from you

I'd go with the recommended choice for each. Only the first three affect whether or how I start.

| # | Step | Question | Recommended |
| --- | --- | --- | --- |
| 1 | All | The repo's rules merge and release each finished step automatically. Should the steps that write model files (3 and 4) wait for your test on the PC? | Yes: leave those two pull requests open until you have tested them. Release the others automatically |
| 2 | 8 | Reverse your 2026-12-03 "No multi-select" decision, for tags, favourites and Holding only? | Yes |
| 3 | 4 | Until now the app only reports a changed file and never repairs it. Allow repair, with the damaged file kept in Holding? | Yes, and keep it until you empty it yourself. The normal 30-day clean-up would skip it, in case the change was on purpose |
| 4 | 3 | What is ticked by default for backup? | Trained files and favourites. "Not on Civitai" is listed but not ticked, because it also includes ordinary Hugging Face downloads |
| 5 | 3 | How are backups stored? | One folder per file content: names never clash. The folder names are not readable, but the list on the drive says what each one is |
| 6 | 1 | Does a file found only in the Hugging Face cache or Trainer output count as present? | Yes, the same rule as **Check a workflow** |
| 7 | 5 | Keep Pony, Illustrious, FLUX.2 Klein 4B/9B and Wan 5B/14B as separate families? | Yes: their LoRAs are not freely interchangeable |
| 8 | 7 | If you move a kept copy inside the app, should the mark follow? | No, not in the first version: the group shows again and you can mark it again |

## What only you can test, on the PC

There is no Windows, WSL or ComfyUI here, so these can't be checked in a cloud session. None of them needs a GPU.

- **Before step 3 is built:** copy one file of several GB from `\\wsl.localhost\...` to the backup drive and see that it
  works and how fast it is. The backup design depends on it. There is a fallback if it fails.
- **Before step 5 is built:** a list of layer names from a few of your real models. Without it, families can still come
  from Civitai, metadata and Trainer runs, but not from the layers.
- **Step 1:** how many "missing" rows are false alarms with your real workflows.
- **Step 2:** the numbers against Explorer and `df -h /` in WSL.
- **Step 3:** a real USB drive, pulled out during a copy and plugged back in under another letter.
- **Step 4:** a repair on a test copy, with ComfyUI holding the file open, and with the app stopped halfway.
- **Step 6:** scores against the Trainer's chart, for a plain run, a race and a run with several people.
- **Every step with a visible change:** both looks, light and dark.

# Part 2: for the builder

## Rules for every step

- Read `docs/contract.md` and add a section for the step. Update the README and `wiki/Model-Library.md` in the same
  pull request, including its version list. Keep the wiki page's line endings and stage files by name.
- After a README change run `tools/sync_catalog.py model-library` and stage its output in `catalog/model-library/` by name.
  The launcher's tests fail when the two READMEs differ.
- Bump the version in `__init__.py`, `pyproject.toml` and the version check in `tests/test_090_ui.py`.
- The UI calls only `service.Library`. Slow calls (Holding, disks, WSL) run off the UI loop. Tab classes are shared by
  both looks: test both. Read the RulZ design guide before drawing anything.
- `headers.py`, `fsops.py`, `workflows.py` and `wsl_agent.py` stay standard library only and Python 3.8 compatible.
- Text from workflows, headers and side files is untrusted: plain labels only, never HTML.
- `notes.json` accepts exactly four fields per entry (`notes._parse`); an older version treats anything else as damage.
  New stores get their own file, written atomically with a `.bak`, read-only when damaged, never overwritten then.
- A new store that affects the records needs its revision in **both** the signature at the top of `Library._assemble`
  (`service.py:1321`) and `view_version` (`service.py:1313`), or the page shows old data.
- Before step 1, install the requirements and get the full existing test suite green. During planning only
  `tests/test_070_workflows.py` was run (43 passed). Look up the NiceGUI 4 table-selection API before step 8.
- Reviews: steps 0, 2, 6 and 7 get the builder's check plus the orchestrator's; steps 1, 5 and 8 also get one
  independent review; steps 3 and 4 get the plan reviewed before building and two independent reviews after. Suggest a
  Codex review on the PC for 3 and 4.

## Step 0: link fix (0.13.7)

`workflows.missing_links` (`workflows.py:487`). Confirmed by running it: `https://evil.example\@huggingface.co/x` is
returned as "Open the download page (huggingface.co)", while browsers treat `\` as `/` and open `evil.example`. Refuse any
address with a backslash, whitespace, a control character or `@` in the host part, and fall back to the search links.
Tests: each refused form, plus normal addresses on the three allowed hosts.

## Step 1: missing models and Inbox (0.14.0)

**Core.** New pure `workflows.unmet_refs(rows, records, comfy_sides)` next to `check_refs` (`workflows.py:506`), using
`RecordIndex`. Group by cleaned name and folder kind; merge a group without a folder into the only one that has it. Leave
out Downloads-inbox rows, or they look like library files. `Library._unmet()` caches the result; the Inbox uses it too.

**Missing view.** `Library.missing_models()` returns the rows and the completeness facts. Reasons, first match wins:
1. exact match only on a side without ComfyUI
2. in Holding at that exact path
3. in the Downloads inbox
4. same name in another library folder
5. same name in Holding
6. not found, with links

- `_assemble`'s `used_by_complete` means "at least one folder was read"; this view needs all enabled folders.
- `held()` (`service.py:3719`) hides a failed side in the log. It also skips WSL without a word when WSL does not
  answer. Return both cases and show them.
- New `ui/missing_tab.py`, modelled on `problems_tab.py`; hook it into `ui/app_page.py` and `CLEAN_UP` in
  `ui/new/frame.py`. Read on open, on Refresh and after a scan or file action, not on every one-second poll.
- Footnote: small `.bin`/`.pt`/`.pth` files (under 1 MB) are never listed, and muted nodes still count as using a model.

**Inbox.** `inbox.ref_folder(ref)` checks the raw text **before** `clean_name`, which strips leading slashes. Refuse absolute
paths, drive letters, more than four levels, and `headers.SKIP_DIRS`; pass each part through `fsops.check_segment`. Use
the workflow's folder only when it is in `MODEL_DIRS`. `inbox_list` gains `needed_by`, `needed_folders` and `needed_note`.
- Pre-fill only when all workflows agree. Leave unticked when they disagree, when the kind differs from the header or
  Civitai, or when neither gives a kind. "Already have" still wins.
- The existing plan and confirm are unchanged and check the folder again.

**Tests.** Every reason and its priority; a file held and then restored; incomplete scans; hostile folder text (`../x`,
`C:\x`, `con/x`, `.git/x`); disagreement; a user's edit surviving a refresh; no network use.

## Step 2: WSL space (0.15.0)

- New `wslhost.py` (Windows only, not imported by the agent): find the distro under
  `HKCU\Software\Microsoft\Windows\CurrentVersion\Lxss`, read `BasePath`, `VhdFileName` (default `ext4.vhdx`) and
  `Version` (WSL 1: nothing to show). Use the size on disk (`GetCompressedFileSizeW`), as the file can be sparse. Any
  error means no card. These names are from general knowledge: confirm them on the PC.
- `Library.wsl_disk()`; host figures added to `disk_space` (`service.py:1571`), which should also skip `/mnt/` folders
  when it picks the WSL one. Card in `ui/space_tab.py`; the meter in `ui/new/frame.py` must include the host figure in its
  change check or it will not redraw.
- Warn, never refuse, in the single move plan and once per inbox plan. No warning for `/mnt/x` targets. Keep warnings out
  of the fingerprints.
- Tests: a fake registry reader, each missing or odd value, the warning around the limit, unchanged fingerprints.

## Step 3: verified backup (0.16.0)

**Main choice: the backup folder is never a source and never gets index rows.** Duplicates, Keep one copy, Space, re-check
and Delete work on index rows, so they can't reach it.

- New `backups.py`; thin methods in `service.py`. The folder holds a marker file with an id. The app writes only when the
  marker's id matches the settings, so another drive under the same letter is refused.
- Copy with the existing `fsops.op_copy` (`fsops.py:2293`), run on the Windows side, into
  `RulZ-Model-Backup\<first 16 hex of the SHA-256>\<name>`. Do **not** go through `_do_copy` (`service.py:3389`), which holds
  the original afterwards.
- Protection: add the folder name to `headers.SKIP_DIRS`; refuse it, on the written and the resolved path and without
  regard to case, in `add_root`, `add_detected_roots`, the inbox folder check and `_plan_move`.
- On the drive, a manifest per backup: full SHA-256, name, original side and path, kind and date. The app can rebuild its
  records from these on a new install.
- **Copy back**: `op_copy` with the backup as source, checked against its SHA-256, through a normal plan. Once built, the
  Missing view gets the reason "in your backup".
- Before each copy, record the partial's path. `remove_partial` (`fsops.py:696`) reports "removed" when the whole drive is
  gone, so clear that record only after a success, or when the right drive is readable and the partial is not there.
- Store: `backups.json` in the data folder, by backup id and SHA-256, written after every file. Not in the index, which
  **Rebuild index** replaces. `save_settings` must carry the two new settings over, as it does for the inbox.
- Refuse: no current hash; a flag in `batch.PROBLEM_FLAGS` (*Unsafe pickle* only warns; *duplicate* and *Copies differ* are
  fine); a Hugging Face cache or inbox file; over 4 GB on FAT32; not enough space; a file already on the backup drive.
  Judge that last one with `batch.physical`, because a WSL file can sit on that drive as `/mnt/x`. For a link, back up
  the real file, as `op_copy` refuses links.
- UI: new `ui/backup_tab.py`, with a dialog based on `BatchDialog`. Say that two partitions of one disk do not protect
  against that disk failing, and that WSL's disk is itself a file on a Windows drive.
- Fallback if `\\wsl.localhost` reads fail on the PC: copy from inside WSL to `/mnt/x`. Then `op_copy` must check the
  marker first, or an unmounted `/mnt/x` would silently become a folder on WSL's own disk.

| What fails | What is left | What the app does |
| --- | --- | --- |
| Drive unplugged before the run | Nothing changed | "Not connected"; earlier results stay |
| Files or drive changed since the plan | Nothing changed | Shows the new plan |
| Drive pulled out during a copy | Maybe a partial on the drive | Stops; lists the leftover when the drive is back; never deletes it itself |
| App or PC dies during a copy | A partial on the drive | Lists it at the next start; never deletes it itself |
| Drive full, cancel or read error | Partial removed | Stops with the reason; finished copies stay recorded |
| Copy does not match | Partial removed | Records no backup; suggests a re-check of the original |
| Crash after the copy, before it is recorded | A good copy without a record | The next run reads it again and records it if it matches |
| Crash between the side files and the model | A folder without the model | Uses a new folder name; overwrites nothing |

Tests: every row above; the original unchanged; two different files with one name; the same content twice; the backup
folder unreachable by scan, duplicates, Keep one copy, Space, re-check and auto-empty.

## Step 4: repair (0.17.0)

Only for *Changed on disk*. *Damaged?* and *Copies differ* have no trusted hash, and the Hugging Face cache is look-only.
This amends the contract's rule that a re-check never leads to a repair (`docs/contract.md`, 0.6.0): change that text too.
New `fsops.op_repair`, run on the side that owns the damaged file (F). D is the healthy copy, E the expected hash, X the
hash the re-check found.

1. Check both files against the plan, change nothing. Holding must be possible for F. **Refuse when F is a link**, here and
   again before step 7: links to a damaged file carry the flag too, and a repair would replace the link and leave the
   real file damaged. Point to the real file's row instead.
2. Read F again with `fsops._open_verify`, which reads the disk and not the file cache (`sha256_file` does not). Equal to E:
   stop, it is healthy. Neither E nor X: stop, it is unstable. If an uncached read was not possible, say the result is
   not proof.
3. Copy D to a partial in F's folder and verify it against E.
4. Give the partial F's modified time (and mode on Linux).
5. Last point where Cancel works.
6. Write a durable repair record in the data folder: F, E, X, size, time, the partial's path and identity, the Holding
   entry's id.
7. Hold F alone, marked so that auto-empty never removes it. `hold` needs two additions: `model_only` (it always takes the
   side files today) and the reason `repair`.
8. Rename the partial to F's name with `rename_noreplace`. Never overwrite.
9. Check that F's path is the new file. Mark the re-check ok with `put_verify` for every row of that physical file, on both
   sides. **Not** `set_verify_ok`, which would store X as the expected hash. Then remove the record.

For a WSL file, step 6 is written by the app before it lets the helper go past step 5.

**Finishing after a crash.** At start, **before the first scan**, handle each repair record. F missing: hash the partial
against E, rename it into place, store E. F present: read it again. This order matters: a scan that finds F missing drops its
row and with it E; if the user then restored the damaged file, it would be hashed as new and look healthy. If WSL does
not answer, keep the record, so E is not lost, and try again later. Putting the damaged file back is the second choice,
and must bring back E and the flag.

**Other changes this needs**
- `accept_new_contents` (`service.py:1742`) only compares size and time, which the repaired file shares with the damaged
  one. Make it refuse while a file action runs or a repair record exists, and read the file and find X before it accepts.
- `fileops.run_wsl` lets only `copy` finish cleanly on Cancel; every other operation is killed at once. Add `repair`, and
  never report "Cancelled, nothing changed" without looking at F, the partial and the Holding entry.
- `copy_verify` refuses when its final name exists, so give it the name `<F>.rulz-repair`.

**Which copies may be used.** Same hash E, current, no flag in `batch.PROBLEM_FLAGS` (*duplicate* is normal here), and not F
through a link, hard link or other path; then backups from step 3. A Hugging Face cache file may be used, as it is only
read. A Windows file repaired from a WSL copy depends on the `\\wsl.localhost` check of step 3; refuse it until then. If F has
other hard links, warn that only this name is repaired.

| What fails | What is left | What the app does |
| --- | --- | --- |
| F or D changed since the plan | Nothing changed | Shows the new plan |
| D is damaged too, disk full, or cancel | Partial removed, F untouched | Says why; offers another copy if there is one |
| F is open in another program | F untouched, partial removed | "Close the program that uses it" |
| Another file takes F's name | F in Holding, partial removed | Overwrites nothing; says so |
| The last rename fails otherwise | F put back from Holding | If that fails too, keeps the partial and the record, and names both paths |
| Crash between steps 7 and 8 | F in Holding, verified partial in F's folder | Finishes at the next start, before any scan |
| Crash after step 8 | F is good, still flagged | Reads it again at the next start and clears the flag |
| The WSL helper stops answering | Unknown | Looks at F's path; claims no success; keeps the partial and the record if F is gone |

Tests: one for every row, with crashes at each boundary, also followed by a full scan; a link as F; Cancel just before and
after step 5 on the WSL side; **Accept** during and after a crash; auto-empty with old entries. After each: D is intact, no
file was overwritten, and F's original bytes still exist.

## Step 5: base model and kind (0.18.0)

- New pure `family.py`, applied in `_assemble`, so the index keeps the raw value.
- Order for the family: your override, Civitai, `modelspec.architecture`, the linked run, layer names, other metadata.
  No match keeps today's text. LLM files keep their raw value.
- Layer names are not in the index: detect them in `headers.compact` **after** the signature is made, so *Copies differ*
  does not change. Store the result and a rules version under reserved `rz_` keys in the row's existing `meta` text, which
  avoids a schema change: drop such keys when they come from a file, and hide them in the detail panel.
  `scan._unchanged` reads a header once more when its rules version is old.
- Add only rules proven on real headers. If none are available, leave the layer part and the header re-read out.
- Add the missing ComfyUI folders to `FOLDER_KINDS` (for example `model_patches`, `latent_upscale_models`,
  `audio_encoders`, `style_models`), each with **its own kind**: `workflows._same_dir` treats folders of one kind as the same
  place. Unchanged files keep their stored kind (`scan._from_row`), so work out the folder kind again there; this must
  not depend on the header re-read.
- Overrides in a new `overrides.json`, by SHA-256; copied to the new hash by **Accept the new contents**.
- Tests: each level of the order, all the Trainer's model names, unchanged signatures, one re-read with hashes kept,
  `notes.json` untouched.

## Step 6: likeness scores (0.19.0)

- Read `probes` from the run record in `runs.py`; `batch.runs_view` (`batch.py:981`) adds a score to each file.
  These are the smoothed values the Trainer's chart and its own best-step choice use. Say so in the help text.
- Match by the step in the file's metadata (`ss_steps`), else the step in its name. No nearest-step guessing.
- `<job>_best` carries its own value (`likeness_best`). Face-only, body-only, held-out and per-person best files have other
  keys or scales: label what they are, or show no score, and never give them the "highest" badge.
- Race files use their own racer's series. In a run with several
  people the series is the weakest person's: label it.
- No percent sign, and no comparison between runs: the scale can differ.
- Tests: plain, best, race, several people, missing and malformed records.

## Step 7: keep both (0.20.0)

- New `keeps.py` and `keep-both.json`: SHA-256 plus the exact physical locations (the record's `real_id`). A group is kept
  only while all its copies are in the stored set.
- Honour it in `_assemble` (duplicate flag), `totals`, `space.space`, `batch.keep_one_plan` and the badge. The Space
  tab's total size does not change, because the space is really used.
- Do not add a new flag for it: **Problems** lists every flag except *duplicate*.
- Refuse a click on a card whose copies changed meanwhile.
- Tests: all totals agree; a third copy; a move; undo; a damaged store.

## Step 8: tick several (0.21.0)

- `NotesStore.set_many` adds and removes tags on top of what each file has and saves once. `NotesStore.set` replaces the
  whole list, so do not build on it. Favourite is set or cleared, never toggled. Files without a hash, or that would pass
  the tag limit, are skipped and reported.
- Holding uses the existing `open_batch`, `plan_batch` and `delete_many`. New: a warning when no healthy copy would
  remain. A copy counts only if it is another physical file, not a link to a ticked one, with a current hash and no flag
  in `batch.PROBLEM_FLAGS`: a file changed on disk keeps its old hash, so counting by hash alone is wrong.
- Selection in `ui/library_tab.py`, pruned to the rows the filters show. The checkbox column shifts the column rules in
  `ui/theme.py` and `ui/new/style.py`.
- Tagging one copy tags its identical copies too, as today: say so in the result.
- Tests: one save, existing tags kept, pruning by filter and search, exactly the ticked files in the plan, the last-copy
  warning with one good and one changed copy.

## Not in this plan

Changing workflow files, cleaning up unfinished downloads, bulk move or rename, scheduled backups, and any new network
request.
