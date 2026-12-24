# RulZ Writer for Android: new features plan

From the review of 2026-12-13 (Writer 0.13.0 local, 0.15.0 on `main`). The owner asked for all ten ideas and took the
recommended picks on 2026-12-14. Each release takes the next free version number when it merges.

## Owner's choices (2026-12-14)

- #10, the built-in QR scanner, is dropped: the phone's camera app already pairs.
- #8, working while the computer is off: read **and** write, synced through the existing conflict screen.
- One release per round, four releases.
- The computer-side change for #9 and #4 was allowed, but is not needed: both are built on the phone alone (see
  below), so RulZ LLM Suite is not changed and the phone reaches nothing new.

## Why #9 and #4 need no computer change

- The scene check already sends the summaries of the earlier scenes (story so far), so checking the scenes of a
  chapter one after another catches contradictions with earlier scenes. The desktop has no chapter check either.
- The computer keeps at most 50 jobs per project and drops the oldest finished ones, so the phone keeps its own copy
  of a chapter check's findings (per scene and text hash). Dismissing still uses `novel:dismissFinding`.
- `novel:readFile` is a plain read. Its only side effect is one history version the first time a file is read in a
  session, skipped when identical. Search reads the scene files a few at a time and caches them by hash; the cache is
  dropped on every reconnect (change events are missed while offline) and is built so #8 can reuse it.

## Releases

### Release 1: reading and the editor

- **#2 Text size, line spacing, focus mode.** Phone only. Level 1.
- **#3 Undo and redo**, including undo of an AI Accept. Phone only. Level 2.
- **#1 Scene history and restore** in the Write tab, built after #3 so a restore can be undone. Uses `novel:history`
  and `novel:readSnapshot`, which the computer already allows. A restore goes through the normal save and conflict
  check. Level 2, advisor question on the restore design.

### Release 2: around the writing

- **#5 Word goals and streaks.** Phone only. Words written on the phone count toward the daily goal.
- **#7 Read aloud.** Phone only; probably an Android speech plugin (checked against current docs first).
- **#6 Quick capture.** Share text from other apps, or a home-screen shortcut, into a project's bible or notes; notes
  wait on the phone until the computer is reachable. Uses `novel:createEntry` and `novel:saveFile`.

### Release 3: search and the chapter check

- **#4 Search the project**, and find and replace. Replace across several scenes is level 3: a list of every change
  before anything is written, each scene saved through the conflict check, undo afterwards.
- **#9 Chapter check.** A resumable loop of scene checks: the scene list is kept in prefs and reconciled with
  `writing:jobs` on resume; scenes with a finished check for the same text are skipped; a busy computer pauses the run,
  an error on one scene moves on, Stop cancels the rest; one notification per chapter run.

### Release 4: while the computer is off

- **#8 Read and write offline.** Level 3: the advisor reads the plan first, Opus builds, two reviewers from two
  providers. Tests first: offline mid-edit, the same scene changed on both sides, the app closed before it syncs, a
  scene deleted on the computer while offline. AI jobs and Guided mode stay computer-only.

## Checks for every release

Unit tests, type check and a debug APK build (no GPU). Nothing is tried on a phone unless the owner does it.

## Follow-ups from the Release 1 reviews (older than 0.16.0, nothing lost in normal use)

Release 1 took four review rounds on the save code. What was left then (the points marked
*fixed* were done in 0.19.0, see [PLAN-offline.md](PLAN-offline.md)):

- *(fixed)* Opening a scene the computer can't save from (not plain UTF-8) deletes its unsaved draft; keep it and offer it once
  the file is writable again.
- Accept does not save unsent typing first (Restore does), so that typing lives only in Undo until the next save.
- Stale text marked as saved (no text lost): a change event during a save that is refused or fails; an automatic re-read
  that fails and is not retried; "Use the computer's text" after the file changed twice during a conflict; and
  "Use the computer's text" while an ordinary save is in flight does nothing.
- *(fixed)* Keep my text on a draft of a changed file: typing back to the computer's text reads as saved on an old base.
- *(fixed: now at most about 2 seconds)* Draft writes are debounced 500 ms: a kill during continuous typing loses typing
  since the last write.
- The random-sequence test (tests/save-fuzz.test.ts) gives plain typing a 500 ms grace before a kill and counts a
  snapshot taken before a rollback as keeping the rolled-back text; directed tests cover both cases.
