# RulZ Writer for Android: plan for ten features

From the review of 2026-12-23 (Writer 0.20.5, commit `6eb83b5`). The owner asked for a plan for all ten ideas on
2026-12-24. Nothing here is built yet. The features are called F1 to F10, because `PLAN-new-features.md` already uses
#1 to #10 for an older set.

## In short

| Release | Features | Level | Main risk |
|---|---|---|---|
| **0.21.0** At hand while writing | F1 story bible lookup, F2 export and share, F3 pick up where you left off | 2 | An export that silently misses text |
| **0.22.0** AI results | F4 keep parts of a result, F6 retry and saved instructions | 3 | Wrong text put in a scene |
| **0.23.0** Finding and alerts | F5 alerts for adventures and Guided, F8 search offline and in the bible, F10 outline for long books | 2, F8's guard 3 | Replace running on a project opened from the phone's copy |
| **0.24.0** Listening and play | F7 listen to a chapter, F9 adventure play | 2 | Voice behaviour that only a phone can show |

- Only the phone app changes. RulZ LLM Suite is not edited; three of its shared files are copied over.
- No new dependencies and no new Android permissions.
- Each release is one pull request, usable by itself. The order can change, except: F4 before F6, and F7 before F9's
  read aloud. If the order changes, version numbers follow the merge order.

Two existing bugs are fixed on the way:

- **Share only copies** (0.21.0). Adventure Export and Guided's Share buttons use `navigator.share`, which Android's
  WebView does not have, so they fall back to the clipboard (`src/pages/AdventurePlay.tsx:67`,
  `src/stores/guidedScene.ts:1303`). Found in the code; not tried on a phone.
- **Stopping an AI job hides what it already wrote** (0.22.0). The computer sends finished alternatives with status
  `stopped`, but the phone shows the result only for `done` (`src/components/JobCards.tsx:273`). Found in the code.

## Choices made for the owner (say so to change one)

| # | Choice | Default |
|---|---|---|
| 1 | F2: a scene changed on both the phone and the computer | The phone's text goes in the file, and the summary says so |
| 2 | F2: a scene that can't be read | Named; you must tap **Export without them** |
| 3 | F3: at start | A **Continue** card to tap; nothing opens by itself |
| 4 | F3: the cursor is restored too, so Continue writes there | Yes |
| 5 | F4: parts you leave out | Dropped with the result, and the card says so |
| 6 | F4: what you tick | Paragraphs for Continue, Draft and Dialogue; sentences for Rewrite, Expand and Condense |
| 7 | F6: saved instructions | One list for all projects; a tap adds to the note, never replaces it |
| 8 | F5: which Guided jobs alert | Chapter plans and scene jobs, not the short wizard help |
| 9 | F5: after the connection drops during a job | Keep the phone awake for up to 10 minutes (uses some battery) |
| 10 | F10: a scene moved to another chapter | Goes to the end of it |
| 11 | F7: switching apps or locking the phone | Pauses and keeps the place (today it stops) |
| 12 | F9: reading new passages by itself | Off until switched on; choices are not read |

## Rules for all of it

1. The save, conflict and draft rules stay as they are. Scene text changes only through `applyText` and `edit` in
   `src/stores/editor.ts`.
2. Anything the user types (a result being edited, a retry note, a saved instruction) is kept on the phone. A failed
   read of a stored list never leads to writing over it.
3. Reading features (F1, F2, F7, F8) never save, forget or change a draft.
4. Copy only the named files into `src/shared`. A full `npm run sync-shared` would also bring in two unrelated desktop
   changes (`adventure.ts` and `voice.ts` differ today). Add the names to `scripts/sync-shared.mjs`.
5. New screens use the app's existing components and the RulZ design guide's tokens.

---

## Release 1: 0.21.0

**First, by the orchestrator:** copy `novelTriggers.ts`, `frontMatter.ts` and `guidedBook.ts` from the desktop (they
import only types), and add a read-only `unsentDraft(folder, path, projectId)` to `src/stores/draftSync.ts` that ignores
drafts of another computer or another project, and reports old drafts that don't say which computer they belong to.
F1, F2, F7 and F8 use it.

**A missing file must never look empty.** The computer answers a missing scene with empty text and `hash: ''`, not with an
error (LLM Suite `src/main/novel/store.ts:1305`). F2, F7 and F8 treat that as missing and name the scene; a planned
scene that was never written is told apart by its outline status and word count.

### F1 Story bible lookup while writing

A **Story bible** button beside the scene title opens a sheet over the text.

- `src/lib/bibleLookup.ts` (new): groups the desktop's `matchEntries` over the whole scene and its beats into **In this
  scene** (point of view, present, named), **Kept** and **Always**. Links between entries are left out. A filter by name
  or alias also finds the rest of the bible under **Not in this scene**.
- `src/components/BibleLookupSheet.tsx` (new): a tap opens the entry's text and the facts true at this scene
  (`factsForScene`, `factLine`). Unsent text of an entry wins and is marked. Read-only; works from the copy.
- `src/components/WriteTab.tsx`: the button. Matching runs only while the sheet is open.
- **Tests first:** name, alias, trigger, name across a line break, no match inside a longer word, non-English names,
  deleted entry ids, draft over copy, facts for this scene only.

### F2 Export or share any manuscript

**Export** in Chapters and scenes: whole story or one chapter, Markdown or plain text, as a file through Android's
share sheet.

- `src/stores/manuscriptExport.ts` (new) picks each scene's text in this order: unsaved text in the open editor, unsent
  draft, the open scene, the computer, the phone's copy, otherwise missing.
- `src/lib/manuscript.ts` (new) builds the text with the desktop's `guidedBook.ts`, so headings and breaks match.
- `src/components/ExportSheet.tsx` (new) shows a summary before anything leaves the phone: unsent, changed on both
  sides, from the phone's copy, missing, unsaved in the desktop app (`journal`), not plain UTF-8, files outside the
  outline (`orphans`), old drafts left out. If the drafts can't be read, it refuses and says why. `buildBook` refuses a book
  with one unreadable scene, so **Export without them** takes those scenes out first.
- `ShareOutPlugin.java` (new; registered in `MainActivity.java`): writes to `cache/exports/` and opens the share sheet
  through the existing FileProvider. Files older than a day are removed at the next export. `file_paths.xml` is
  narrowed from the whole cache and storage to that one folder.
- `src/lib/share.ts` (new): short text goes as text, over 100,000 characters as a file. Adventure Export and Guided's
  Share use it, which fixes the first bug.
- Project or computer changed while collecting: stop. Connection lost: the rest comes from copies and is counted so.
- **Tests first:** the source order, offline, another project's drafts left out, unreadable drafts refuse, a
  missing file is named, nothing is saved and drafts are unchanged, order and file names. `tests/guided-s4.test.ts` stays green.

### F3 Pick up where you left off

- `src/lib/resume.ts` and `src/stores/resume.ts` (new): the last project and scene per computer, and the place in up to
  200 scenes. It replaces today's `lastScenes` (`src/pages/Workspace.tsx:102`, `:118`), which is kept per folder only, so
  there is one answer to "where was I"; the old value is read once and carried over. Kept in memory at once, written after 15 seconds and when the app goes to the background.
- A **Continue** card on Projects; hidden or disabled when the project is gone or has no copy offline.
- `BufferTextarea` (`src/components/EditorParts.tsx`) restores scroll and cursor each time the scene editor appears
  (so also after another tab), without taking focus, so the keyboard should stay down. Only the scene editor asks for
  this; bible entries don't. While unsent text is being offered back it waits, and restores after the choice. A place picked by Search or Check wins.
- The cursor is saved only after a tap or typing. If the user only scrolled, only the scroll is saved, so where
  Continue would write does not change by surprise. Only a cursor is restored, never a selection.
- About 40 characters on each side of the cursor are saved too. The cursor goes back only where they still match, or to
  the one other place they do; otherwise only the scroll is restored. Without this, an edit made on the computer could make
  Continue write in the middle of a word.
- A changed text size scales the scroll; a deleted scene falls back to the first one.
- **Tests first:** per computer, the 200 limit, text changed before the cursor, back from another tab, unsent text brought back, scroll-only, another project in the folder, failed writes.

**Who:** one Sonnet for F1 then F3 (both edit `WriteTab.tsx`), one Sonnet for F2, in parallel. One fresh Sonnet
reviews.

---

## Release 2: 0.22.0

This decides what goes into a scene, so it is level 3 and ships alone.

### F4 Keep only the good parts of an AI result

- `src/lib/partial.ts` (new, pure) splits a result into parts to tick and joins the chosen ones. These always hold:
  1. Everything ticked gives exactly the text Accept gives today.
  2. Nothing ticked gives exactly the original scene.
  3. Text before and after the changed region is never touched.
  4. **Draft scene** can be split only when the scene was blank. A draft replaces the whole scene, so ticking one paragraph
     over an existing scene would delete the rest.
  5. If the result can't be split safely, or the text it was written from is unknown, the card works as it does today.
- `src/lib/wordDiff.ts`: its comparison is made reusable; its results don't change.
- **Edit** opens just the new part in a text box. While an edit exists the ticks are locked; going back to them asks first.
- `src/stores/resultPicks.ts` (new) keeps ticks and edits per job and alternative, through closing the sheet and
  restarting, together with the original text, action and range. A job counts as forgotten only after the same computer
  answers for the same project without it (the computer keeps jobs in memory, at most 50). Its text then appears as **Your kept text** with Copy and Delete.
- Accept keeps today's check that the scene hasn't changed, today's save, and one Undo step. A failed or conflicting
  save keeps the result and the picks. A changed scene offers **Copy my text**. Accept is off when the outcome equals
  the original scene; today's code would drop the result and say "Added to the scene."
- `src/stores/jobs.ts`: a failed read of the remembered originals must not lead to overwriting them, as it can today.
- Stopped jobs with results show their card (second bug), also summaries and outline proposals.
- **Tests first:** the five rules for every action, with random ticks and cursor positions; one Undo step; conflict,
  failed save and changed scene; restart; a failed read never overwrites.

### F6 Retry and saved instructions

- `src/lib/retry.ts` (new): **Retry** on a result, failed or stopped card, with the note ready to change. If the scene is
  the same as when the job started, it runs with the same passage. If not, it asks for the passage again and keeps the
  note; old positions are never used on changed text. The old result stays until accepted or rejected.
- `src/lib/savedNotes.ts`, `src/stores/savedNotes.ts`, `src/components/NoteChips.tsx` (new): saved instructions as
  buttons under the note, in Write with AI and in Retry.
- Disabled while a job runs, offline and for read-only scenes.
- **Tests first:** same request apart from the note, for every action; changed text never reruns directly; a refused
  start keeps the note and old result; a chip never removes typed text.

**Who:** Opus builds F4, high effort. After its checks, Sonnet builds F6 (same files, so not in parallel). Two fresh
Sonnets review separately: one the merge and the save path, one kept text and restarts.

---

## Release 3: 0.23.0

### F8 Search offline, and search the bible

**The guard goes in first, with its tests.** Replace and undo in `src/stores/search.ts` do not check whether the project
was opened from the phone's copy; only the search screen blocks it (`SearchSheet.tsx:375`), and this feature removes that
block. So `leaseNow()` and `live()` must refuse such a project before anything else changes. They also refuse while the
project is being opened again after a reconnect, and check the project's id, because the folder may hold another project.

- Search reads the computer only when `leaseNow()` allows it; otherwise drafts and copies. (Being connected isn't enough:
  a project the computer refused is open from its copy while connected.) Open unsaved text always wins. Scenes without a
  copy are listed as "Not on this phone yet".
- Bible entries are searched too, in a group of their own, as a separate type that Replace can't receive.
- Offline, Replace and Undo are hidden, and a line says the copies are being searched.
- A tap on an entry opens it at the passage. The request to open an entry moves to `src/stores/ui.ts`, because today
  `BibleTab` reads it only when it first appears.
- **Tests first:** replace, preview and undo send nothing for a project from the copy, also when it becomes one midway;
  undo has its own tests; a reconnect in the middle; a missing file is not "no match"; offline search sends nothing and leaves drafts and copies unchanged; a preview never lists a bible file.

### F5 Alerts for adventures and Guided

- `src/lib/jobWatch.ts` and `src/stores/jobWatch.ts` (new): one list of running jobs of every kind. Alerts, keeping the
  phone awake and quick reconnecting all use it, in place of Writing jobs only (`src/stores/alerts.ts:63`,
  `src/App.tsx:69`).
- Each job alerts once. Stopped jobs don't alert. Adventure passages alert only if started on this phone. Jobs that
  continue into another alert at the end of the chain.
- The list listens to the connection itself and remembers which jobs this phone started. The adventure store can't be used:
  it drops events for an adventure that isn't open and forgets its jobs on leaving. An end that arrives before the answer
  to the start is handled.
- Guided jobs of a project that isn't open don't keep the phone awake, since their end never arrives. The 10 minutes run
  from the first drop, are not restarted by a flapping connection, and are enforced in `ConnectionService.java` and
  `KeepAlivePlugin.java`; today's only stop is 3 hours.
- After a reconnect the lists are asked again. A job the computer no longer knows gives a neutral "ended, open to see".
- **Limit:** the computer sends Guided events only to a phone that has the project open. If you leave the project, you
  see a message in the app when you open it again, not a notification.
- **Tests first:** exactly one alert, job ended while disconnected, refused list, chains, adventure
  left, wake lock released after leaving a project and after repeated drops.

### F10 Easier outline for long books

- Opens at the current scene. A filter by text (title, beats, summary, chapter) and status, with "N of M scenes". It
  works offline and is cleared on closing. Move up and down are off while filtered.
- **Move to chapter** in the scene menu, with a separate Move button. It uses the computer's existing `moveScene`, which
  also refuses to empty a chapter. File names don't change, so drafts and copies stay attached.
- In a Guided story the move asks first. Scene ranges and the scene's own work stay attached, but a proposed scene list
  waiting for either chapter no longer fits and must be planned again. The message also warns that **Replace anyway** on
  such a list can move a planned, unwritten scene to the trash, and that moving a written scene into an unwritten chapter
  marks that chapter as written.
- **Tests first:** filter with status, original chapter numbers kept, last scene, destination grown meanwhile.

**Who:** three Sonnets in parallel; the features share no source files (F8 also owns `WaitingTexts.tsx`,
`BibleTab.tsx` and `src/lib/waiting.ts`). A fresh Sonnet reviews the release and a second
one reviews F8's guard alone.

---

## Release 4: 0.24.0

### F7 Listen to a whole chapter

- `src/lib/speech.ts` becomes one reading session for scenes, chapters and adventures: pause, resume, skip by paragraph
  or scene. Resume starts the current paragraph again, because the plugin has no pause.
- **Listen** on each chapter in Chapters and scenes, also offline. It says each scene's title, then the text, using F2's
  order for picking text. Scenes that can't be read are skipped and named.
- `src/lib/chapterListen.ts`, `src/lib/speechRules.ts` (new); `ReadAloud.tsx` becomes a bar shared with adventures. In a
  project it moves from the Write page to `Workspace.tsx`, so Stop is always visible: Chapters and scenes opens from every tab.
- `TtsPlugin.java`: keeps the screen on while reading, and only then.
- Not included: listening with the screen off. That needs a background media service and testing on your phone.
- **Tests first:** pause and skip, also over split paragraphs and scenes; speed change while paused; text order; nothing
  saved; screen flag cleared on pause, stop, end and error. The existing speech tests stay green.

### F9 Better adventure play

- A speaker button on each passage and a switch to read new passages by itself (only ones started on this phone, once).
- Opens at the start of the latest passage; doesn't scroll while you type an action.
- `src/lib/stateChips.ts` (new): chips such as "+ lantern" and "Health 10 → 8", from the passage before.
- `src/lib/adventureMap.ts`: two lines of text on each map row, **You are here** and **The end**.
- **Tests first:** chips for add, remove, change and the first passage; previews; auto-read once and never on opening.

**Who:** one Sonnet first builds the reading session, the shared bar and its place, the pause on leaving the app, and the
`TtsPlugin.java` change. After its checks, one Sonnet each for F7's chapter part and F9, in
parallel. One fresh Sonnet reviews.

---

## Every release

1. Work on a branch from the latest `main`. Tests before code where listed.
2. The orchestrator reads the diff and runs the type check and all tests (baseline on 2026-12-24: 1,139 pass).
3. Raise the version in `package.json`, `package-lock.json` (both places) and `build.gradle`; raise `versionCode` by one.
   Update `README.md` and `wiki/Writer-Android-App.md`, including parts that become untrue ("Search needs the
   computer", "reading stops when you leave the app").
4. Pull request; CI also builds the APK. Merge when green; the repo's workflows tag and publish it (`.claude/ship.json`).
5. Check that the tag, the release and its APK exist.

No session can run these on a real phone, and no review from another company's model is available in a cloud session.
For 0.22.0 a Codex review on the PC before installing is recommended.

## To try on your phone

Published APKs install only when you install them, so try each one before relying on it.

- **0.21.0:** confirm Adventure Export opens the share sheet; share a `.md` to Drive or Gmail and open it; export offline with unsent text; look up a character with the
  keyboard open; leave a scene and return by the Continue card (keyboard stays down, Continue writes at the cursor).
- **0.22.0:** accept two of four paragraphs, then Undo once; edit a result, force-stop the app, reopen; change the scene
  before Accept; stop a job after its first alternative; retry with a changed note.
- **0.23.0:** search in airplane mode; tap a bible result; start a passage or a scene draft and lock the phone; move a scene to
  another chapter and check it on the computer, also in a Guided story.
- **0.24.0:** listen to three scenes with a short screen timeout; pause, skip, switch apps and return; take a call while
  listening; play with reading by itself on.

## Not in this plan

Screen-off listening, new scenes while offline, editing an adventure's premise during play (needs an LLM Suite change),
widgets, tablet layout, keyboard row.
