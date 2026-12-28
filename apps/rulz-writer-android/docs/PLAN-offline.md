# Release 4: read and write while the computer is off

Goal: with the computer unreachable, the owner opens the app, opens a project used on this phone before, reads every
scene and bible entry, and writes in them. When the computer answers again, the text is sent by itself. Where the
file changed on the computer meanwhile, the owner chooses in the conflict screen. Nothing typed is ever lost or
written over something newer.

Only the phone app changes. RulZ LLM Suite and `src/shared` stay as they are.

Out of scope: new scenes, chapters or entries while offline, outline edits, AI jobs, Guided, Check, State,
Interview, History, Search. They need the computer and say so.

## Facts this rests on

- `novel:saveFile` writes only when `baseHash` is the hash on disk; otherwise it answers `conflict` with the disk text.
  A file that is gone answers `conflict` with hash `''`. A save with base `''` for a scene no longer in the outline is
  refused; for a bible entry it makes the file again.
- The same text as on disk answers ok and writes nothing. `snapshot: true` keeps the text that is replaced. Reading a
  file never makes a duplicate snapshot.
- `refuseIfJournal: true` refuses (`journal`) when the desktop has unsaved edits of the file.
- Nothing lists the hashes of a project's files. The project state has a word count per scene; change events carry hashes.
- The editor already keeps a draft (`text`, `baseHash`, `savedAt`) in Preferences per computer, folder and path for
  everything the computer has not confirmed, and offers it when the file is opened again.

## 1. Two kinds of data, two places

- **The copy** (what the computer held): can be lost without harm. IndexedDB, one record per file, so a change writes
  one file and not a whole book. Not Preferences: Android rewrites that whole file on every change.
  `src/lib/offlineDb.ts`: a small interface (get, put, delete, list by project) with an IndexedDB implementation and an
  in-memory one for tests. Every failure means "no copy", never an error on screen.
- **The owner's text**: the existing drafts map in Preferences, unchanged in format except for optional fields. It is
  the only place unsent text lives. There is no second queue. It stays one key: Android writes the whole Preferences
  file for any key, so one key per draft would save nothing and would need a migration of unsent text.
- **A failed read of the drafts is not "no drafts".** Today `loadPref` answers the fallback when the read throws, and the
  next write would replace every draft. The drafts get their own read that says: read, empty, unreadable (damaged JSON,
  first put aside under a key of its own, never over an earlier one), or failed. After `failed` nothing is written to
  that key; the next use reads again and merges what was typed meanwhile; the owner is told.

Rule A: a copy record's text and hash always come from one answer of the computer (a read, or a save answered ok).

## 2. Keeping the copy up to date (`src/stores/offline.ts`)

- On by default, for every project opened on this phone. Settings has a switch and "Delete the copies" (drafts stay).
- Project state: written when the project store gets one from the computer that differs from the record. One that only has
  other word counts (as after every save of a scene) is written up to 30 seconds later, or when the project or the app is
  left. Project list: written with each list.
- Files: after opening a project or reconnecting, in the background, two at a time: files with no record, files whose
  word count differs from the record's, files a change event named; all files when the last full pass is over 30 minutes
  old. Files gone from the project are removed from the copy. A pass stops when the connection or project changes.
  The read names the hash of the copy, and a computer that still has that text answers without it (one with an older
  RulZ LLM Suite sends the file).
- The editors are watched through a store subscription (as goals does): a buffer that holds nothing unconfirmed puts its
  saved text and hash in the copy.
- A stale copy costs a conflict question later, never text.

## 3. Opening and reading without the computer

- The Connecting page gets "Work offline" as soon as there is a copy for the chosen computer. It sets `offline` in the
  app store; a connection or another computer clears it. The same pages are used, with the existing banner worded
  "Offline: your text is kept on this phone".
- `project.loadList` and `project.open` fall back to the copy when there is no connection; the store then has
  `fromCopy: true`. Opening it on the computer is a reaction to "connected and `fromCopy`", not only to the connected
  event: the link is looked at again after the fallback's wait, so a connection made in that moment is not missed. It is
  one run at a time. Until it succeeded the editors and the sender send nothing for that project (a request would be
  refused: not open on this phone). When the computer refuses (the project is gone), the copy stays open, the text stays
  in drafts marked "needs you", and the owner is told.
- Deleting a scene, chapter or entry is refused without a connection before anything else happens. With one, the editor
  lets go first (as today), but the draft is forgotten only after the computer deleted it (today: before).
  `project.ts` `deleteOpen` and the Delete button in `BibleTab.tsx`.
- Write and Bible work. The other tabs show "This needs your computer" while `fromCopy`. When the connection drops in
  mid-session the tabs stay as they are today (unsaved Guided forms must not be unmounted).

## 4. The editor (`editor.ts`, `autosave.ts`): high-risk

- `open()`: the file comes from the computer, or from the copy when there is no connection, or the read failed because
  it was lost. A refusal from the computer (RemoteError) never falls back to the copy.
- From the copy, a draft is continued at once, without the offer: text and base from the draft, marked unconfirmed so it
  stays unsent until the computer answers. From the computer, the offer works as it does now.
- A draft is never forgotten by an open from the copy, nor for a read-only file (an older follow-up).
- A save that never went out: `remote.ts` gets an error class of its own (`NotSentError`) for its two cases (not
  connected; `ws.send` threw). `runSave()` does not look at the link first; its catch tells the two apart. Not sent: the
  draft is written at once and the buffer stays unsaved with `waiting: true` (badge "On this phone"), no error and no 5 s
  retry, and it is not "unconfirmed". A reconnect sends it (`resync`).
- Accept, Restore and a replace on the open scene that could not be sent take the text back out, as after a failed save,
  and say that the computer is needed.
- A draft that can't be written to Preferences is told to the owner (today the failure of a delayed write is silent).
  Drafts are written at once when the app goes to the background.
- Connection lost while a save was under way: the computer may hold an earlier text of the owner's, and their newer text
  would come back as a conflict with themselves. The buffer and the draft remember the texts sent without a clear
  answer (`unanswered`, the last three; also after the answer `error`, which can come after writing). They are written
  to Preferences before the request goes out. A conflict whose disk text is exactly one of them is the owner's own save:
  the buffer moves to that hash and saves again, with a snapshot. Any other disk text is a conflict as before. Any clear
  answer empties the list.
- A conflict with hash `''` means the file is gone. The sheet says so and shows no empty text as a choice: for a scene,
  "Keep it on this phone" (the file closes, the draft stays and waits in the list), Copy text, and Throw away (asks
  first); for a bible entry also "Make it again" (today's Keep mine). Today Keep mine on a removed scene is refused by
  the computer over and over.
- `restoreDraft()` of a changed file marks the buffer unconfirmed (an older follow-up: typed back to the computer's text,
  it read as saved on an old base).

## 5. Sending what waits (`src/stores/draftSync.ts`): high-risk

After a connection (after `reopen()` and the open editors' own `resync()`), and after a project is opened: every draft of
the linked computer, any project, one at a time:

1. Skip a file an editor has open, is opening or is leaving: the editor sends that one.
2. Take the file's lock (per computer, folder and path). Every save of an editor holds it too, so a save still under way
   after `drop()` counts, and `editor.open()` waits for it before it reads. A file is never sent by two at once.
3. Open the project (as quick notes do), and hold it open until the sending ends (see "What is open on the computer"). A
   project or computer that is not there: the draft stays, marked "needs you".
4. Read the file.
   - Its text is the draft's: already there. Forget the draft.
   - Its hash is the draft's base, or its text is one of the draft's `unanswered`: save on the hash just read, with `snapshot`
     and `refuseIfJournal`.
   - Anything else (changed, or gone): nothing is sent; marked "needs you". A bible entry that is gone is never made again
     by itself.
5. Saved ok: forget the draft only if it is still the same one (text, base, time); put the saved text in the copy; count
   its words for the daily goal. No clear answer: the draft stays (the text was added to its `unanswered` before sending), stop until the next
   connection.
   A refusal: the draft stays with the reason.

Bound to the connection: after every wait the computer, the connection number and the draft are checked again.
Opening a scene marked "needs you" shows the offer, then the conflict sheet (both exist).

Quick notes: a note for an entry that has a draft waits until the draft is sent, or the note would make the draft conflict.

## 6. What the owner sees

- Projects page: "3 texts wait for your computer", opening a list: project, scene, when written, state (waiting, sending,
  needs you with the reason). Per row: Open, Copy text, Throw away (asks first).
- A scene deleted on the computer: its text is in that list, with Copy text, and a line saying that restoring the scene
  from the trash sends it.
- Chapters and scenes: a mark on scenes with unsent text.
- Forgetting a computer with unsent text says how many texts can't be sent any more, waiting quick notes included.

## 7. Tests (written first)

Directed: offline mid-edit then reconnect; changed on both sides; app killed before it syncs; scene deleted while
offline; entry deleted; project gone; connection lost with a save under way, landed and not landed, then more typing;
editor opening a file being sent; draft changed while its save is under way; two computers; Preferences write refused;
IndexedDB missing; note and draft on one entry; deleting a scene or entry offline; drafts unreadable, then typing;
a connection made while the copy is being read; two lost saves in a row; a save still under way after `drop()`; Accept,
Restore and replace with nothing sent; every choice for a file that is gone.

Random sequences: `tests/offline-fuzz.test.ts`, several files, two editors, the sync, a pretend computer with another
writer and deletes, connections dropped at any moment, kill and restart. After each run every text the owner had last is on
the computer, in a conflict on screen, or in a draft; and no save replaced a text the phone had not seen without the
computer keeping it. `tests/save-fuzz.test.ts` gets a "not sent" answer and also runs at 20,000 seeds; the quick notes one runs at 2,000. Both
save tests count the saves that went out and fail a batch in which too few did, so a test that sends nothing can't pass.

## Added after the first review

- A draft carries `projectId`. Another project in the same folder never gets the text; it is listed as "needs you".
- Typing without a pause is written to Preferences at least every 2 seconds.
- Drafts that could not be read when a file was opened are offered as soon as they can be.
- Quick notes and the writing goal also write nothing until their stored value was read.
- A message over 4 MiB (the computer's limit) is refused on the phone with a reason, and is not tried again until the
  text changes.
- A draft in the old format (no computer id) is always offered, never sent by itself.
- Editors and the sender check that the connection belongs to the chosen computer.

## Added after the second review

- Deleting a scene, chapter or entry saves the unsent text of the open file first. What the computer did not take stays
  as a draft marked as gone, and is sent when the file is restored. If the text can be kept neither on the computer nor
  on the phone, the deletion is refused and the owner is told to copy the text.
- A project state with another project id never replaces the open project. File copies belong to a project id: those of
  another project in the same folder are deleted before new ones are kept.
- When an editor refuses to let go of its file, the screen goes back to that file, so no text stands under another title.
- A draft the computer has confirmed is removed from Preferences at once.
- A stored value that is JSON but not the expected shape is put aside like a damaged one, not used and not overwritten.
- A file that could not be saved because it was not plain text is looked at again before the next save.
- "The copies were deleted" is only said when they were. Turning copies on reads the project list too.
- In the workspace a lost connection is a line under the top bar; the floating notice covered the buttons under the text.

## What is open on the computer

The phone holds open on the computer exactly the project on screen and what running background work needs. This replaces
the earlier rule that quick notes never closes a project: that rule was there because the phone has one owner id per
connection, so one close closes a project for everything on the phone.

- `src/stores/projectUse.ts` is the only place that sends `novel:openProject`, `novel:closeProject` and
  `novel:createProject`. It counts who holds each project: opening it, opening it again, going live from the copy, the
  sending of waiting texts, quick notes, and reading a list of entries.
- A project is closed when nothing holds it and it is not on screen, if this phone asked for it on the present
  connection. Looking and sending are one step, so an open asked for later arrives later. Work that opens a project lets
  go of it only after the project is on screen.
- "Asked for" counts, not "answered": an answer can be lost, or come when the owner has already gone on.
- While a new project is being made no close goes out: its folder is not known yet, and can be one this phone asked for
  before.
- A close never goes over another connection than the open did. The next one may belong to another computer with a
  project at the same path.
- A project that can't be used because another one is in its folder is not wanted open, and is closed.
- Computers before LLM Suite 0.67.2 can run a close before an open that is still reading the project, and leave it open
  until the phone disconnects. The project on screen is open on those too.
- A new project whose answer is lost stays open until the phone disconnects: the phone never learns its folder.

Both random tests check this whenever the phone is connected and nothing is under way, against both kinds of computer.

## Order of work

1. Opus: `offlineDb`, `offline` store, editor changes, `draftSync`, project store fallback, the quick notes hold, tests.
2. Sonnet, after 1 is checked: the pages, list, badges, settings, the sheet for a file that is gone, README. Both builds
   at high effort.
3. Reviews: Codex and a fresh Sonnet.
