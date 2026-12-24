# Plan: 10 more features for RulZ Coding Agent for Android

Written 2026-12-24. Status: **decisions answered 2026-12-24 (see "Decisions"); progress per release at the end.**

Starting point: `main`, phone app **0.24.5**, RulZ Coding Agent (desktop) **0.34.5**. File and function names below were
read in that code. Not checked: anything that needs a phone, Windows or a real model. `D/` is `apps/rulz-coding-agent/`,
`P/` is `apps/rulz-coding-agent-android/`.

## The 10 features

| # | Feature | Apps | Release |
| --- | --- | --- | --- |
| 1 | Send pictures from the phone | Both | A (computer), C (phone) |
| 2 | Keep the PC awake while the agent works | Computer | A |
| 3 | See my app: a picture of the web page | Both | A (computer), C (phone) |
| 4 | Faster review of changes, "Ask about this file" | Phone | B |
| 5 | Reply on the "Done" notification | Phone | E |
| 6 | Progress and Stop, in the chat and the ongoing notification | Phone | E |
| 7 | Queue and batch alerts | Phone | D |
| 8 | Remind me again | Phone | D |
| 9 | "Update available" notice | Phone | B |
| 10 | Keep unsent drafts | Phone | B |

## Releases

Each release is its own branch, PR, version bump and wiki update. Version numbers are the next free ones when built.

| Release | Features, in build order | Level | Size | Before merging |
| --- | --- | --- | --- | --- |
| A. Coding Agent 0.37.0 | 2, then the computer halves of 1 and 3 | 3 | Medium | CI; the owner tests on the PC after |
| B. Android 0.25.0 | 10, 4, 9 | 2 | Medium | CI |
| C. Android 0.26.0 | The phone halves of 1 and 3 | 3 | Medium | **Owner tests on the phone** |
| D. Android 0.27.0 | 8, then 7 | 3 | Medium | **Owner tests on the phone** |
| E. Android 0.28.0 | 6, then 5 | 3 | Large | **Owner tests on the phone** |

Why this order:
- A and B touch different apps, so they can be built side by side.
- A holds all the computer work, so the phone needs one new computer version instead of three. C needs A released: it shows
  its features only when the computer has 0.37.0 or later (0.35.0 went to the audit fixes).
- B has no native Android code, so it can ship without waiting. It also puts the update notice in place early.
- C waits for A and B. D waits for C and E for D, because they edit the same files (see "Files edited more than once").
- 5 goes last: it uses the button code from 6 and the queue and batch state from 7.

---

## Release A: computer app

### 2. Keep the PC awake

**What you get:** the PC doesn't go to sleep by itself while a task, practice batch or coding practice run is active,
including while a task waits for your answer. The screen may still turn off. A new switch in Settings, Phone access,
**Stay awake while phone access is on** (off by default), keeps it awake all the time so the phone can always connect.

**Limits:** it can't wake a PC that is already asleep, or stop a sleep you choose (power button, closed lid).

**Build:**
- New `D/src/main/keepAwake.ts`: one blocker, held while wanted. A failed start is logged, never thrown.
- Wire it in `D/src/main/index.ts` with `onBroadcast(...)`, plus one call at the end of `settings:update` (which
  broadcasts nothing) and one at start. The queue keeps its own blocker, unchanged.
- Setting `remoteStayAwake` in the shared types, defaults and `settings.ts`. **The name must start with `remote`**:
  `settingsPatchFromPhone()` drops those keys, so the phone can't change it.
- Add it to `CODING_FREE_SETTINGS` in `codingRuns.ts`, or the switch is refused during coding practice.

**Tests:** held once and released once; a failed start is retried; the phone can't set it; bad saved values mean off.

### 1. Send pictures (computer half)

Today the computer refuses pictures from phones on purpose (`pdfHandlers.ts`, `attachments.ts`).

**Build:**
- In `attachments.ts`, `images` means both "may attach pictures" and "comes from the computer's window". Rename it to
  `fromWindow` and remove the two "Only PDFs can be attached here." checks. **Don't just pass `true` for phones:**
  unsent phone files, PDFs included, would no longer be cleaned up when the project closes.
- For a phone upload whose bytes are a picture but whose name isn't, keep refusing.
- Unchanged: 10 MB, 100 megapixels, type decided by the first bytes, re-encoding, 4 pictures per message, and the check
  that the model can see pictures.

**Tests:** a phone picture is accepted and scaled down; an unsent one is removed with the project; fake, too large and
wrongly named files are refused; a model without vision gives the existing sentence.

### 3. See my app (computer half)

A new request, `run:screenshot(projectPath, view)`, returns one JPEG. `view` is `phone` (390x844) or `computer`
(1280x800). The phone never sends an address or a path: the page comes only from what **Run my app** started or opened.

**Build:**
- `pageWindow.ts`: optional window size and forced JPEG. The agent's own checks keep 1280x800.
- New `pageGate.ts`: all page checks share one browser session and clear each other's storage and filters, so only one
  may run. An agent check always wins: it stops a picture in progress and waits for its cleanup. Use the gate in
  **both** places `index.ts` passes `checkPageInWindow` (the project session and coding practice).
- New `appShot.ts`, in this order: the Browse tab's project rules (`projectFiles.ts`), the running app's address or
  opened page, the picture, a 2 MB limit, then a check that the project is still open.
- Use the address only while the app is **running**: it isn't cleared when the app stops, and another program could be
  on that port.
- **Security fix found in review:** the page filter looks only at web addresses, so a plain HTML page could show a
  picture or frame from anywhere on the PC, or a `.env` file, and it would end up in the picture. For these pictures,
  allow only files really inside the project and not on the sensitive-file list. This needs its own option: the coding
  practice filter that already does something like it also blocks web requests.

**Tests:** two at once; an agent check starting during a picture; app stopped; project switched; blocked and outside
files; oversized picture; the phone can't choose the page. One test in real Electron with an image and a frame pointing
outside the project and at `.env`.

**PC checks after release:** `powercfg /requests` lists the app during a task and not after; the PC stays reachable past
its sleep time; pictures look right at 125% or 150% display scaling and no window flashes up.

---

## Release B: phone, no native code

### 10. Keep unsent drafts

**What you get:** a half-written message survives closing the app, Android killing it, or a phone restart, separately for
each computer and project. Forgetting a computer deletes its drafts. Attached files are not kept.

**Build:** new `P/src/lib/savedDrafts.ts` (not `drafts.ts`, which is about draft models), saving from
`stores/composer.ts` 400 ms after typing, and at once on sending or leaving the app. `App.tsx` loads drafts before
computers.

**Watch for:**
- Save which question an answer belongs to. Otherwise an old answer could be sent to a new question.
- **Never filter by the computer list when saving.** That list is empty at start and after a failed read, and every draft
  would be erased. Delete only for a computer that was in the list and then left it.

### 4. Faster review of changes

**What you get:**
- After a task, a card in the chat says "5 files changed" with a **Review** button.
- The review has **Previous**, "2 of 5", **Next**, and a switch to wrap long lines.
- **Ask about this file**, in the review and in Browse, adds the file's path to your message. It never sends.

**Build:** `TaskViews.tsx` (split the diff into a part that starts fresh per file), a new `AskAboutFile.tsx`, small pure
helpers in `uiLogic.ts`, and `addPath()` in `composer.ts`.

**Watch for:** don't reuse `appendShared()`, since it stops the text counting as an answer; drop an old answer first if the
agent has asked a new question; keep the picked file in state, or every file event loads it again.

### 9. "Update available" notice

**What you get:** at most once a day, when you open the app, it asks GitHub for a newer RulZ Agent release. If there is
one, a small card offers **Open download page** and **Not now**. A switch in Settings turns it off. The app never
downloads or installs anything itself. You first see it for the version after this one.

**Build:** new `lib/update.ts` and `stores/update.ts`. Look up tags starting `coding-agent-android-v` and accept only a
full release with a `RulZ-Agent-*.apk`. Compare versions number by number. Never use "latest release": all the suite's
apps share the repository. Errors are silent.

**Watch for:** the built app's security policy (`vite.config.ts`, `connect-src`) blocks GitHub today, and it applies only
to builds, so it can work in development and fail on the phone. Add `https://api.github.com` only, and test a production
build. Update the README's Security section: this is the app's first contact outside your own computers.

**Tests for B:** each rule above; sending removes the saved draft at once; damaged data gives no drafts; 0.24.10 is newer
than 0.24.5; "off" makes no request.

**Phone checks after release:** draft survives a restart; an old answer doesn't appear under a new question; step through
a review with wrap on and off; back closes the review, not the app.

---

## Release C: phone halves of 1 and 3

### 1. Send pictures (phone half)

**What you get:** the paperclip takes PNG, JPEG and WebP as well as PDFs, and RulZ Agent appears in the share menu for
pictures. Up to 4 per message, each up to 30 MB. The phone shrinks them to 1536 px before sending, which also removes
location data. They go with a message that starts a task, not with notes, answers or the queue.

**Limits:** needs a model that can see pictures. HEIC photos are refused with a clear sentence. No camera button inside
the app and no thumbnails in this version.

**Build:** new `pictureShrink.ts`; `pdfUpload.ts`, `stores/pdf.ts`, `PdfChips.tsx`, `share.ts`, `ShareHost.tsx`,
`Workspace.tsx`, and natively `AndroidManifest.xml` and `SharePlugin.java`.

**Watch for:**
- Decide by the file's first bytes, not its name. A photo named `.pdf` would otherwise skip shrinking and keep its
  location data.
- `task:start` gives up after 2 minutes, but the computer may wait 5 for a model to load. Give it the long limit.
- `SharePlugin.java` marks every file as a PDF today, so changing only the manifest does nothing.

### 3. See my app (phone half)

**What you get:** **See my app** on the App tab opens a full-screen picture of the first screen of your web page. Switch
between Phone and Computer width, pinch to zoom, take a new picture. It works while the agent is working, and says so if
the agent is checking a page itself.

**Limits:** web pages only, not desktop programs. It is a fresh visit, so not signed in. For a plain HTML page, press
**Run my app** once first.

**Build:** new `appShotLogic.ts`, `stores/appShot.ts` and `AppShotSheet.tsx`; a button in `RunView.tsx`; add the request
to `BIG_ANSWER_CHANNELS` so a slow picture isn't taken for a lost connection. The picture is kept in memory only.

**Older computers (both):** hidden below the version that ships release A. Set both minimum versions to the number
actually released.

**Phone checks before merge:**
- Send a portrait photo, a photo over 10 MB, a screenshot with small text, and a HEIC photo.
- Share one picture, several, and a picture with a PDF; also with the app closed and while a task runs.
- Send with a model that can't see pictures: the message and picture stay in the box.
- See a running dev server and a plain HTML page; zoom; ask while the agent checks a page; try on mobile data.
- Connect to an older computer: PDFs only, no **See my app**, no errors.

---

## Release D: reminders and queue alerts

### 8. Remind me again

**What you get:** if a request, question or pause is still unanswered, its notification sounds again after 5 and 15
minutes, then stops. Swiping it away also stops it. A switch turns it off.

**Build:** timing in `notifier.ts` and `stores/alerts.ts`; a new `remind()` in `WaitingNotification.java`.

**Watch for:**
- Each reminder must restart the 1-second guard on **Allow**, before it is shown. Don't use `reshow()`: it keeps the old
  time.
- Leave at least 10 minutes between reminders. Otherwise two postponed ones sound a minute apart.

### 7. Queue and batch alerts

**What you get:** one notification when a queue or practice batch finishes or pauses by itself, with the reason or the
score. None when you stopped it yourself. Tasks in a batch no longer notify one by one; queued tasks still do.

**Build:** new `runWatch.ts`, used by the computer on screen and by every other computer's watcher; `notifier.ts`,
`alerts.ts`, `watchers.ts`.

**Watch for:**
- Between two queued tasks nothing runs for a moment. Use the queue's own state, not "is a task running".
- After a reconnect, learn the batch state before judging ended tasks, but wait at most 5 seconds so questions aren't held up.
- Start `RunWatch` before the watcher's own connection listener.
- Add `batch:state` to `BIG_ANSWER_CHANNELS`: it can hold 200 runs.

**Phone checks before merge:**
- Leave a permission request for 20 minutes: two reminders, then quiet. Repeat with the phone locked.
- Tap **Allow** within a second of a reminder: nothing is allowed.
- Keep the app open past 15 minutes, then leave it: one reminder, not two.
- A queue that finishes, one that fails halfway, and one you pause. A batch of 5: one alert.
- Flight mode while a queue finishes, then back on: one alert.

---

## Release E: progress, Stop and Reply

### 6. Progress and Stop

**What you get:** the chat's status line shows time and steps ("Editing files · 4:12 · 12 steps"). The ongoing
notification shows a running timer, the steps, a bar when the agent keeps a checklist, and **Stop**.

**Limits:** no time-left estimate. No Stop during a batch, because it would only skip one task. In a queue, Stop ends the
task and pauses the queue.

**Build:** `projectState.ts`, `watchers.ts`, `Workspace.tsx`, a new `taskPress.ts`, and natively a new `TaskAction.java`
with `ConnectionService.java`, `KeepAlivePlugin.java` and `NotificationActionReceiver.java`.

**Watch for:**
- `task:stop` names only the project. Check computer, project and task id first, so an old button can't stop a new task.
  A tiny gap remains between the check and the stop.
- Ignore a press within a second of the button moving to another task.
- Count steps by id, starting from the full state, or a reconnect counts them twice.
- The clock must not redraw the whole chat every second.

### 5. Reply on the "Done" notification

**What you get:** **Reply** on a finished task's notification starts your next task in the same project. On Android 12 and
later it asks you to unlock first; older versions open the app. If the computer is busy, your text goes into the queue,
and the notification says whether it will run by itself. Needs **Stay connected in the background**.

**Build:** `alerts.ts`, `notifier.ts`, `taskPress.ts`, `TaskAction.java`, `KeepAlivePlugin.java`.

**Watch for:**
- Prove the connection works before sending. A reply comes when nothing runs, so the phone may have slept and the
  connection may be dead without knowing it.
- Never send twice. If the connection drops while sending, say "Not sure it arrived."
- If it fails, show why and keep the typed text, hidden on the lock screen.

**Phone checks before merge:**
- The timer ticks with the app closed and ends with the task. Stop ends the right task, also with two computers.
- Reply from a locked phone, also after 30 minutes idle. Reply while a task runs. Reply after another project was opened:
  nothing starts and your text is shown.

---

## Files edited more than once

One builder at a time per file, in this order:

| File | Features, in order |
| --- | --- |
| `D/src/main/index.ts`, `D/src/shared/types.ts` | 2, 3 |
| `P/src/stores/composer.ts` | 10, 4 |
| `P/src/App.tsx` | 10, 9 |
| `P/src/pages/Workspace.tsx` | 4, 1, 6 |
| `P/src/pages/Settings.tsx` | 9, 8 |
| `P/src/lib/version.ts` | 1, 3, 7 |
| `P/src/lib/remote.ts` | 1, 3, 7, 6 |
| `P/src/lib/alerts.ts`, `P/src/lib/notifier.ts`, `P/src/stores/alerts.ts` | 8, 7, 6 (not `notifier.ts`), 5 |
| `P/src/lib/watchers.ts` | 7, 6 |
| `KeepAlivePlugin.java` | 8, 6, 5 |
| `AndroidManifest.xml` | 1, 5 |

## Rules for every release

- **Older computers:** a feature the computer doesn't support is hidden, never an error.
- **Design:** read the RulZ AI Tools design guide before any visible change, and use its tokens.
- **Tests:** `npm test` and `npm run typecheck` in each changed app. The APK must build.
- **Docs:** the README and wiki pages of each changed app. After a README change, run `tools/sync_catalog.py`.
- **Version:** Android also needs `versionCode` raised by one (35 since 0.25.0).
- **Test APKs** for C, D and E must be signed with the same key as the installed app, or Android won't install them over
  it. That key is on the owner's PC, so the APK is built there from the PR branch with `npm run android:apk`.

## Who builds and reviews

- **A, D and E:** Opus builds, at high effort (security and notification safety). **B:** Sonnet. **C:** Opus for the
  native share code and shrinking, then Sonnet for See my app.
- **Reviews:** one fresh reviewer for B; two working separately for A, C, D and E. In a cloud session they are all Claude,
  so a Codex review on the PC is recommended for those four.
- **This plan** was checked by three Claude reviewers and their findings are built in. No outside review was done.

## Decisions for the owner

**Answered 2026-12-24: the recommended answer to all 7.**

1. **Pictures:** you said "not now" on 2026-12-13. Build it now? *Recommended: yes. The reason was that the computer app
   couldn't take pictures, and now it can.*
2. **PC awake while a task waits for your answer**, even all night? *Recommended: yes. If it sleeps, you can't answer from
   the phone.*
3. **Reminders:** after 5 and 15 minutes, on by default? *Recommended: yes.*
4. **Stop from the notification** in one tap, without unlocking? *Recommended: yes, like today's Stop on a paused task.*
5. **Reply while the computer is busy:** add it to the queue, or only say it's busy? *Recommended: add it to the queue.*
6. **Update check:** contact GitHub once a day, on by default with an off switch? *Recommended: yes.*
7. **Phone testing:** merge A and B when CI is green, and hold C, D and E until you've tested them, as last time?
   *Recommended: yes.*

## Not covered by this plan

- Push notifications after Android stops the app (needs a cloud service).
- Editing files on the phone, or downloading files from the computer.
- Waking a sleeping PC, pictures of desktop programs, HEIC photos, and a camera button inside the app.

## Progress

| Release | Status |
| --- | --- |
| A. Coding Agent 0.37.0 | Merged 2026-12-24 (PR 1017). To test on the PC |
| Extra: Coding Agent 0.37.1 | Merged 2026-12-24 (PR 1023): a coding practice page could read files outside its folder through a web worker |
| B. Android 0.25.0 | Released 2026-12-24 (PR 1007). To test on the phone |
| C. Android 0.26.0 | Released 2026-12-24 (PR 1165), after the owner's test on the phone |
| D. Android 0.27.0 | Released 2026-12-24 (PR 1167), after the owner's test on the phone |
| E. Android 0.28.0 | Built 2026-12-24. Waits for the owner's test on the phone before it is merged |
