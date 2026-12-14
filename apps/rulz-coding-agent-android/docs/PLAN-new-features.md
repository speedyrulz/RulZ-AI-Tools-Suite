# Plan: 9 new features for RulZ Coding Agent for Android

Written 2026-12-13. Status: **decisions answered 2026-12-13 (see "Answers"); progress per release at the end.**

## Answers (owner, 2026-12-13)

1. Allow from the notification: **unlock first** (Android 12+; Android 7 to 11 opens the app). "Allow for this
   task" only in the app.
2. Release D: **recent projects only, plus the sensitive-file block list** (option a).
3. Quick prompts: one list for all projects (default, not objected to).
4. Images: not now (default, not objected to).
5. Several computers: **all stay connected in the background while "Stay connected" is on.**
6. Testing: **owner tests B, C and E on the phone before merge**; A and D ship automatically.
7. Five releases (default, not objected to).

Starting point: `origin/main`, where the phone app is **0.14.0** and RulZ Coding Agent (desktop) is **0.27.1**.
The local checkout at `C:\coding\RulZ AI Tools\RulZ AI Tools Suite` is on an old side branch
(`ccr-82a403da-200yjk`, phone app 0.13.0) with untracked files. It is left alone: all work happens in a new
git worktree made from `origin/main`, one feature branch per release.

## Shape of the work

Five releases, smallest and safest first. Each is its own branch, PR, merge, version bump, tag and wiki update
(`.claude/ship.json`). Later releases build on earlier ones, so each starts from `main` after the previous merge.

| Release | Features | Apps changed | Level | Rough size |
| --- | --- | --- | --- | --- |
| A. Android 0.15.0 | 2 Notes and interrupt, 3 Message actions, 6 Quick prompts | Phone only | 2 | Small |
| B. Android 0.16.0 | 1 Answer from the notification | Phone only (incl. native Java) | 3 | Medium |
| C. Android 0.17.0 | 4 Share into the agent, 7 Widget and tile, 9 QR scanner | Phone only (mostly native) | 2 | Medium |
| D. Coding Agent 0.28.0 + Android 0.18.0 | 5 Browse and read project files | Both | 3 | Medium |
| E. Android 0.19.0 | 8 Several computers at once | Phone only | 3 | Large |

Why this order:
- A uses requests the computer already serves, so it ships value fast with no risk to the computer app.
- B is the most useful feature, but needs a short test first (see B.0) because it depends on how Android hands
  notification buttons to the app.
- C is three independent native pieces that share only `AndroidManifest.xml` and `MainActivity.java`.
- D is the only release that changes the computer app and the protocol between the two.
- E reworks the connection and state code that everything else uses, so it goes last and adapts the earlier
  features to several computers in one pass instead of twice.

## Rules for every release

- **Older computers:** today the app hides a feature when the computer's answers lack the field it needs (for
  example `skillsAccess()` in `src/lib/skills.ts` hides the Skills switch when the overview has no `skills`), or
  when a probe request fails (`supported` in the batch state). There is no version comparison yet. Features that
  only add buttons for existing requests (release A) get a small new helper that compares the computer's version
  from the `welcome` message (`LinkState.version`) with the version that added the request. New requests (release
  D) use the probe style. Either way an older computer means "hidden", never an error popup.
- **Design:** every UI piece follows the RulZ AI Tools design guide (read fresh at the start of each release:
  `project/README.md`, `project/tokens.json`, and the component pages the release touches). Briefs to Codex or
  Antigravity carry the needed tokens, since they can't read the guide.
- **Tests:** `npm test` and `npm run typecheck` in `apps/rulz-coding-agent-android` (and in `apps/rulz-coding-agent`
  for D); new logic gets unit tests next to the existing ones in `tests/`. `npm run android:apk` must build.
- **Phone testing:** no Android emulator is installed on this PC, and native features (notification buttons,
  share sheet, widget, tile, camera) can't be checked in unit tests. Each release has a short checklist for the
  owner to try on the phone. `.claude/ship.json` says merge and tag automatically once CI is green, so testing on
  the phone first is a change to that rule: see Decision 6. (Installing an emulator would need the owner's OK, and
  it may use the GPU.)
- **No two agents edit the same file at once.** Where two features share a file (`AndroidManifest.xml`,
  `MainActivity.java`, `README.md`), the orchestrator makes those small joining edits itself.
- **Docs:** each release updates the app's README ("What you can do", "Later") and the wiki pages
  Coding-Agent-Android-App and, where it changes, Coding-Agent-Phone-Access.

---

## Release A: Android 0.15.0 (level 2)

### 2. Add a note during a task, and interrupt it

- While a task runs, the message box changes from "new task" to "note for the agent". Sending adds the note; a
  second button sends it **and** cuts the model's current reply short so the note applies now.
- Waiting notes show above the box with an **×** to cancel each one, as on the computer.
- Uses `task:note`, `task:cancelNote` and `task:interrupt`, which the computer already serves (since RulZ Coding
  Agent 0.11.0; hidden for older). Waiting notes arrive as the `notes` agent event (`PendingNote[]`, in
  `shared/types.ts`); the builder confirms the phone's workspace store receives and keeps it. Mirror the desktop's
  behaviour in `apps/rulz-coding-agent/src/renderer/src/stores/workspace.ts` (lines ~340-365).
- Files: `src/stores/workspace.ts`, `src/stores/composer.ts`, `src/pages/Workspace.tsx`, a test.

### 3. Message actions: Copy, Delete, Run again, Edit and run again

- Long-press (or a small ⋯) on a message opens a sheet: **Copy** on any message; **Delete** on any message (asks
  first; deleting a request takes its replies with it); **Run again** and **Edit and run again** on the **latest**
  request only, as the computer allows (`task:redo` undoes that task's file changes first, and the sheet says so).
- Uses `task:deleteItem` and `task:redo`, already served (since RulZ Coding Agent 0.12.0; hidden for older).
  Copy uses the phone's clipboard.
- Files: `src/components/TaskViews.tsx` (or a new `MessageActions.tsx`), `src/stores/workspace.ts`, a test.

### 6. Saved quick prompts

- A row of chips above the message box: tap fills the box (doesn't send), long-press edits or deletes. **Save as
  quick prompt** from the box. Stored on the phone (Preferences), not on the computer.
- Files: new `src/stores/quickPrompts.ts`, new `src/components/QuickPrompts.tsx`, one line in `Workspace.tsx`.

**Team:** one Sonnet agent builds 2, 3 and 6 together (they share `Workspace.tsx` and the workspace store).
One review by Codex. No advisor question.

**Phone checklist:** send a note during a task; interrupt; cancel a note; copy, delete, rerun, edit-and-rerun
the last request; add, use and delete a quick prompt; connect to a computer older than the note/redo feature and
check the buttons are hidden.

---

## Release B: Android 0.16.0 (level 3)

### 1. Answer "Is this OK?" and questions from the notification

What it does:
- The "waiting for you" notification gets buttons. **Approval:** Allow, Don't allow (and it shows the command or
  file it's about). **Question:** Reply, with a text box in the notification. **I'm stuck:** Keep going, Stop.
- The answer goes through the same `task:answer` request as the in-app sheet; the notification then disappears on
  the phone and the computer, as it does today when answered anywhere.
- If the prompt was already answered elsewhere, or the connection is down, pressing a button does nothing harmful:
  the notification updates to say so.

**Where the connection lives:** `ConnectionService.java` only keeps the app alive (ongoing notification, wake
lock); it holds no socket. The connection to the computer is in the app's web part (`src/lib/remote.ts`, inside
the WebView). So a button press must reach that web part, and it can only answer while the WebView is alive.

**B.0 Test first (half a day, before any building):**
- How `@capacitor/local-notifications` 8.3.1 handles action buttons on Android: does a button open the app instead
  of acting in the background, and does a reply text box work? (Not settled from its docs; to check on the phone.)
- What happens when a button is pressed while the background service is alive but Android has dropped the
  WebView: the answer must not be lost silently. Expected fallback: the press opens the app on that prompt.
- Expected outcome, to be confirmed: the waiting notifications move to native Java, posted by
  `KeepAlivePlugin.java` / `ConnectionService.java`, with Android's own reply box; a button press is handed to
  the web part, which sends the answer.

Safety:
- **Allow** needs the phone unlocked. Android can require that on a notification button only from **Android 12**
  (API 31, to be confirmed in B.0). The app supports Android 7.0 (`minSdkVersion = 24`), so on Android 7 to 11
  **Allow** opens the app on the approval sheet instead of acting from the notification. Don't allow, Reply,
  Keep going and Stop work from the notification on every version. Decision 1 below.
- The notification shows exactly what is being approved (the command or file), cut to fit, so you're not
  approving blind. If it's too long to show, the notification has only **Open** for that prompt, no Allow.
- Buttons are only offered while **Stay connected in the background** is on; otherwise the notification stays
  tap-to-open, as now.
- An answer carries the prompt's id. The computer already ignores an answer whose id isn't the prompt waiting now
  (`ProjectSession.answer()` in `apps/rulz-coding-agent/src/main/agent/session.ts`), and requests for a project
  that isn't open are refused (`requireSession()` in `src/main/index.ts`). A phone test checks a stale button press.

Files: `android/.../KeepAlivePlugin.java`, `android/.../ConnectionService.java`, maybe a new
`NotificationActionReceiver.java`, `AndroidManifest.xml`, `src/stores/alerts.ts`, `src/lib/native.ts`, tests.

**Team:** the advisor (Fable) reads this plan and the B.0 result before building, as a level 3 security-sensitive
change. Opus builds. Reviews: Codex and Antigravity, plus a background Grok review.

**Phone checklist:** with the phone locked: Allow asks to unlock, Don't allow works without unlocking; reply to
a question from the notification; answer the same prompt on the computer first and check the notification goes
away; turn the background connection off and check the buttons go away.

---

## Release C: Android 0.17.0 (level 2)

### 4. Share into the agent

- RulZ Agent appears in Android's share sheet for **text and links** and for **PDFs**. Sharing opens the app on the
  open project with the text in the message box (not sent), or the PDF attached through the existing upload
  (up to 10 files, 50 MB each).
- Images are out of scope: the computer app doesn't take images yet. Decision 4 below.
- The PDF is read from Android in pieces, not loaded whole, so a 50 MB file doesn't run the phone out of memory.
- If no computer is connected or no project is open, the shared item waits and the app says what it's waiting for.
- Files: `AndroidManifest.xml` (share targets), `MainActivity.java` (hand the shared item to the app), a small
  native reader, `src/lib/native.ts`, `src/stores/composer.ts`, `src/stores/pdf.ts`, tests.

### 7. Home-screen widget and Quick Settings tile

- A **Quick Settings tile** (the pull-down panel) and a small **home-screen widget**, both showing the agent's state:
  working, waiting for you, paused, idle, or not connected, with the project name. Tapping opens the app on that
  project.
- They read the state the background connection already keeps for its ongoing notification, so they're only live
  while **Stay connected in the background** is on; otherwise they show "Open the app to connect".
- Files: new `AgentTileService.java`, new widget provider and layout XML, `ConnectionService.java` (tell them when
  the state changes), `AndroidManifest.xml`.

### 9. Built-in QR scanner for pairing

- **Scan QR code** on the Add computer page opens the camera in the app and pairs from the code, with the existing
  typed-in fallback kept. Needs the camera permission, asked only when you press Scan.
- The scanner plugin is chosen by the orchestrator before the step is handed out (an official Capacitor scanner
  if it fits). It must work in a sideloaded APK without extra Google components, and must not send anything off
  the phone.
- Files: `package.json`, `package-lock.json`, `src/pages/Computers.tsx`, `AndroidManifest.xml` (camera permission).

**Team:** three builders in parallel on separate files: Sonnet builds 4, a second Sonnet builds 7, a third Sonnet
builds 9 (the plugin choice still has judgment in it, so not Haiku). The orchestrator makes the joining edits:
the manifest and `MainActivity` lines, and the `npx cap sync` that rewrites the `capacitor.*.gradle` files after a
plugin is added. One review by Codex over the whole release.

**Phone checklist:** share a link from Chrome and a PDF from Files; share with no computer connected; add the tile
and the widget and watch them change during a task; pair a computer by scanning.

---

## Release D: Coding Agent 0.28.0 + Android 0.18.0 (level 3)

### 5. Browse and read the project's files

What it does: a **Files** tab (next to Steps and Files changed) lists the open project's folders and files; tap a
file to read it with syntax colours. Read-only: no editing, deleting or downloading.

**The security catch:** "only inside the open project" is not a real limit on its own. The phone can already
list any folder on any drive (`fs:listFolders`, `listFolders()` in `apps/rulz-coding-agent/src/main/index.ts`
starts from the drive letters) and open any folder as the project (**Open folder**). So someone with the pairing
code could open `C:\Users\<you>` as a project and then read any text file in it, with no model and no approval in
between. (The agent's own `read_file` in a task can already reach those files, but only through the model, and
the task shows up on the computer.) Decision 2 picks the limit; the advisor reviews that choice before building.

Computer side (`apps/rulz-coding-agent`):
- Two new requests: `files:list(projectPath, dir)` and `files:read(projectPath, path)`.
- Inside the open project only: `requireSession()` already refuses a project that isn't open; reuse the agent's
  own path guard (no `..`, no absolute paths elsewhere, no links that lead out of the project). Plus the limit
  chosen in Decision 2.
- Skips what the agent's file tools skip (`node_modules`, `.git` and the like); a size limit for reading (for
  example 1 MB, then "too large to show"), and binary files say so, as the diff view does.
- Sensitive files: a fixed block list that holds whichever folder is open as the project (Decision 2).
- Added to the shared types in `src/shared/ipc.ts`, copied to the phone with `npm run sync-shared`. No change to
  the protocol number is needed (new requests, nothing changed or removed); the phone hides the tab for computers
  older than 0.28.0.

Phone side: new `src/components/FileBrowser.tsx`, a tab in `Workspace.tsx`, reusing the code view from the diff
sheet.

**Team:** the advisor reads the request design and path-guard plan before building. The interface (the two request
signatures and their result types) is written first by the orchestrator in `src/shared/ipc.ts` and `types.ts`.
Then Opus builds the computer side and Sonnet the phone side, in parallel (different apps, different files).
Reviews: Codex and Antigravity, plus a background Grok review. Two tags: `coding-agent-v0.28.0` and
`coding-agent-android-v0.18.0`.

**Tests:** path-guard tests on the computer side for `..`, absolute paths, links out of the project, a project that
isn't the open one, and the sensitive-file rule.

**Phone checklist:** browse folders, open a code file, a large file and a binary; with the old computer version,
the tab is hidden.

---

## Release E: Android 0.19.0 (level 3)

### 8. Several computers at once

What it does: every saved computer stays connected. The Computers page shows each one's state (working, waiting,
idle, offline); notifications come from all of them, named by computer; tapping one opens that computer's project.
You still work in one computer at a time on screen.

How:
- One connection per computer instead of one in total (`src/lib/remote.ts` already holds one computer per
  connection; `src/stores/link.ts` and the stores that use it change to a list).
- Workspace, alerts and model stores keyed by computer; the screen shows the selected one.
- Earlier features adapted: notification buttons (B) answer on the right computer; widget and tile (C) show the
  computer that needs you most, or the selected one; shared items (C) go to the selected computer.
- Background: Decision 5 below.

**Team:** the advisor reads the plan first (it changes how the app's state is organized). Opus builds. Reviews:
Codex and Antigravity, plus a background Grok review.

**Phone checklist:** two computers paired; a task on each; notifications from both; answer a prompt from the
notification on the second computer; forget one computer while the other runs.

---

## Decisions for the owner

1. **Allow from the notification:** require unlocking the phone first (Android 12 and later; on Android 7 to 11
   Allow opens the app instead)? *Recommended: yes.* Also offer "Allow for this task" there? *Recommended: no,
   only in the app.*
2. **What the phone may read in release D:**
   a. *Recommended:* only projects in the computer's **recent projects** list, never a drive root or your user
      folder itself, and never sensitive files anywhere (`.env*`, `*.pem`, `*.key`, `id_*`, `.ssh`, `.aws`, `.git`,
      names with "secret", "credential" or "token"): those are listed but won't open on the phone.
   b. Any open project, with the sensitive-file block list only.
   c. Any open project, no block list (accept the risk; the pairing code is the only guard).
3. **Quick prompts:** one list for every project, or per project? *Recommended: one list for all projects.*
4. **Share images** too? That needs the computer app to accept images (a larger change to both apps).
   *Recommended: not now; text, links and PDFs only.*
5. **Several computers in the background:** keep every computer connected while the app is closed (more battery),
   or only the selected one? *Recommended: all, only while "Stay connected in the background" is on.*
6. **Phone testing vs. automatic shipping:** `ship.json` merges and tags as soon as CI is green.
   *Recommended:* for B, C and E (native parts), build the APK from the PR branch and send it to you; the PR waits,
   unmerged, until you say it works on the phone, then merge and tag as usual. A and D ship automatically, and you
   test after. Or: ship everything automatically and fix problems in a follow-up release.
7. **Releases:** five separate releases as above, or fewer, bigger ones? *Recommended: five.*

## Where this file is

Committed with release A (Android 0.15.0). Each later release updates the status here.

| Release | Status |
| --- | --- |
| A. Android 0.15.0 | Built 2026-12-13 |
| B. Android 0.16.0 | Not started |
| C. Android 0.17.0 | Not started |
| D. Coding Agent 0.28.0 + Android 0.18.0 | Not started |
| E. Android 0.19.0 | Not started |

## Not covered by this plan

- Push notifications after Android stops the app (needs a cloud service).
- Editing files on the phone.
- Anything in other apps of the suite beyond RulZ Coding Agent's two new read requests in release D.
