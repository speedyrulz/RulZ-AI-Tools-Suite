# RulZ Writer for Android

Write in the Writing mode of [RulZ LLM Suite](../rulz-llm-suite) from your Android phone: open a project, read and edit
scenes, let the AI continue, rewrite or draft, keep your story bible, tracked state and consistency checks, and
interview your characters. The AI and your files stay on the computer; the phone is the screen.

The phone reaches the computer over [Tailscale](https://tailscale.com), so it works from anywhere without opening
anything to the internet. It needs Android 7.0 or later with an up-to-date **Android System WebView** (version 111 or
later; the Play Store updates it).

Design and the message contract: `apps/rulz-llm-suite/docs/phone-access-design.md` and
`apps/rulz-llm-suite/src/shared/phone.ts`.

## Getting started

1. Install Tailscale on the computer and on the phone, and sign in to the same account on both.
2. On the computer, update RulZ LLM Suite (**0.26.0** is the oldest that connects; this version of the app needs
   **0.61.0** or later for everything in Guided mode), open **Settings**, and under **Phone access** turn on
   **Let my phone connect**. The first time, Windows may ask whether RulZ LLM Suite may use your networks: allow it.
   RulZ LLM Suite has to be running on the computer; its window may be in the tray.
3. Install this app on the phone: scan the **Phone app** QR code on LLM Suite's page in the RulZ AI Tools Suite
   launcher, or download the APK (`RulZ-Writer-<version>.apk`) from the suite's
   [Releases](https://github.com/speedyrulz/RulZ-AI-Tools-Suite/releases) page and open it (allow installing from that
   source). Or build it yourself, see *Building* below.
4. Scan the QR code from the computer's Settings with the phone's camera and tap the link, or tap **Add computer**, then
   **No camera? Type it in instead**, and paste the pairing link or type the address, port (7421) and pairing code shown
   next to the QR code.

The app remembers the computer and reconnects by itself, also after the phone sleeps or switches networks (more slowly
while the app is in the background, to save battery). After a wrong pairing code it doesn't try again by itself, since
every try counts towards the computer's limit; **Try again** on the banner does. The app's data (the computer's address
and pairing code) is kept in the app's private storage and left out of Android backups.

## What you can do

With a model marked **Rental** or **OpenRouter**, your text is sent to that rented
computer or to OpenRouter.

| Area | What you can do |
| --- | --- |
| **Projects and writing** | Open or start a project and write in its scenes, with undo, earlier versions and a focus mode. |
| **AI help** | Continue, draft, rewrite or summarize; you see a result before you accept it. |
| **Story bible and checks** | Keep the bible and tracked state, check scenes or a whole chapter, and interview characters. |
| **Adventures** | Play branching stories on your computer's model. |
| **Notes, search and goals** | Quick notes from any app, search and replace over the project, and a daily word goal. |
| **Offline** | Read and write with the computer off; the text is sent when it is back. |
| **Models and settings** | See which model writes and where it runs, and set notifications and the look of the app. |

<details><summary>Projects and writing: the details</summary>

- **Projects**: the projects in the computer's Writing folder; open one or start a new one.
- **Write**: pick a scene from **Chapters and scenes** and write in it. Your text is saved on the computer about a
  second after you stop typing, with the same safety rules as the desktop: a save made on top of a file that changed on
  the computer is a conflict, and you see the computer's text next to yours and choose which to keep.

  If the file changes on the computer while you have unsaved edits, a banner says so. Text that couldn't be saved yet
  stays on the phone and is offered back after a restart.
- **Undo and redo** (0.16.0): the arrows next to **Write with AI** (and in a Bible entry) take back typing, an accepted
  AI text or a restored version, one step at a time. Typing without a pause of a second counts as one step. The steps
  are kept while the scene is open, and are cleared when you open another file or take the computer's text.
- **Earlier versions** (0.16.0): the clock button lists the versions of the scene the computer keeps. Tap one to read
  it, **Compare** to see what differs from your text now, and **Restore** to put it back. Unsaved edits are saved first,
  so the text you had is kept in the history too, and **Undo** brings it back. Nothing is restored if your edits can't
  be saved or the scene is in conflict.
- **Focus mode** (0.16.0): the button at the top of the Write page hides the bars while you write; the small button in
  the corner, or Android's back button, brings them back.
- **Read aloud** (0.17.0): the speaker button on the Write page reads the scene, or the selected text, with the phone's
  own voice. The bar at the bottom has pause, a paragraph back or on, the speed and **Stop**. Since 0.24.0 it stays
  while you use the other pages of the project, and the screen stays on while it reads.

  Leaving the app, locking the phone, a call or pulling out the headphones pauses it; it never starts again by itself.
  Other music pauses while it reads. Opening another scene stops the reading of a scene. **Listen** on a chapter in
  **Chapters and scenes** (0.24.0) reads its scenes in order, each with its title, also offline; scenes whose text can't
  be read are skipped and named. The phone needs a text-to-speech voice (Android's settings, Text-to-speech).
- **Story bible while writing** (0.21.0): the bookmark button beside the scene title lists who and what is in the scene,
  with each entry's text and the facts true at that point. Find any other entry by name. It only reads, and it works
  without the computer too.
- **Continue where you left off** (0.21.0): **Continue** on the Projects page opens your last scene. Each scene comes
  back at the same scroll position, and at the same cursor if you had tapped or typed there, unless the text around it
  changed. The phone keeps the place in up to 200 scenes.
- **Export** (0.21.0): the button in **Chapters and scenes** makes the whole story or one chapter as a Markdown or plain
  text file and opens Android's share sheet. It uses text your computer doesn't have yet, and works without the computer
  from the phone's copy. Before anything is shared it lists what you should know: scenes changed on both sides (the
  phone's text is used), from an older copy, not written yet, or missing.
- **Chapters and scenes**: status, rename, move up and down, add, delete (deleted scenes and chapters go to the
  project's trash on the computer; **Trash** restores them), edit a scene's beats. Since 0.23.0 it opens at the scene you
  are writing, finds scenes by text or status (also offline), and **Move to chapter** puts a scene at the end of
  another chapter; in a Guided story it warns you first.

</details>

<details><summary>AI help: the details</summary>

- **Write with AI**: Continue, Draft scene, Dialogue, Expand, Condense and Rewrite (tighter, more vivid, change tone,
  show don't tell, your own way), with a note and one to four alternatives. Expand, Condense and Rewrite work on the
  passage you select. A job card shows the progress and the text as it is written, with **Stop**.

  A result shows the alternatives and what each changes; **Accept** puts it in the scene and saves it, **Reject**
  forgets it. If you changed the scene after starting, Accept says "The text changed since this was written." instead of
  overwriting. Results are kept on the computer until you accept or reject them, so they are there again after the phone
  slept.
  - **Keep only the good parts** (0.22.0): tick the paragraphs or changes you want, or **Edit** the new text first, then
    accept it as one Undo step. What you typed is kept on the phone until you accept or reject the result; if the
    computer forgets the result first (LLM Suite was restarted), it stays under **Your kept text** in the Writing sheet.
    A rewrite that changes every sentence can't be split: edit it, or take it whole.
  - **Stop** keeps the alternatives that were already written (0.22.0).
  - **Retry** (0.22.0) runs a finished, stopped or failed job again with a changed note. The old result stays until you
    accept or reject it. If the scene changed since, you choose the passage again. Summaries take no note.
  - **Saved instructions** (0.22.0): keep notes you use often, one list for all projects on this phone; a tap adds one to
    your note and never replaces what you typed.
- **Summaries and outline proposals**: summarize a scene or chapter, plan chapters, plan the scenes of a chapter;
  accept them into the outline. Names the AI used that aren't in the story bible are listed.
- **Guided** (0.5.0 and later; needs RulZ LLM Suite 0.52.0, all of it 0.61.0): the guided writing of the desktop app,
  step by step: the story bible wizards, the act guide and canon rules, the chapter guide with its proposals and
  scene ranges, and the scene loop (plan, draft, review and continuity of each scene), with separate Planning and
  Writing models. A computer that is too old for a step says so on that screen.

</details>

<details><summary>Story bible and checks: the details</summary>

- **Bible**: entries by kind; open one to edit its file (the front matter is part of the text and is saved as it is),
  add one, delete one.
- **State**: what is true at the current scene; **Update state** lets the AI propose changes to tick and apply; add,
  end or remove facts by hand (removing asks first).
- **Check**: the consistency check of the scene; tap **Show in the text** to select the passage, or dismiss a finding.
- **Chapter check** (0.18.0): on the Check page, **Check this chapter** runs the scene check for each scene in order and
  keeps the findings on the phone. Scenes already checked with the same text are skipped. It goes on after a restart or
  a lost connection, pauses while the computer is busy (Resume), and Stop ends it. You get one summary at the end.
- **Interview**: talk to a character; **Add to voice notes** adds a line to the character's Voice section.

</details>

<details><summary>Adventures: the details</summary>

- **Adventures** lets you play branching stories on your computer's model. Start with an idea or a Writing project,
  choose a path or type an action, and use the map to return to earlier passages. Export shares the current path through
  Android's share sheet. A new adventure you haven't started yet keeps what you typed when you leave the page, until the
  app closes or you use another computer.

  A starter idea asks before it replaces text you typed. Since 0.24.0 an adventure opens at the start of its latest
  passage, each passage shows what it changed ("+ lantern", "Health 10 → 8"), and the map shows a preview of every
  passage, **You are here** and **The end**.

  Tap the speaker on a passage to hear it, or turn on **Read new passages aloud** in the adventure's Settings: only
  passages you start on this phone are read, once, without the choices.

</details>

<details><summary>Notes, search and goals: the details</summary>

- **Quick notes** (0.17.0): share text from any app to RulZ Writer, or long-press the app icon and tap **Quick note**. A
  shared plain text file (UTF-8, up to 1 MB) becomes a note too (0.20.0). Pick the project and the Bible entry (an entry
  called Inbox by default, made when needed); the note is added at the end with the date and time.

  When the computer can't be reached, the note waits on the phone and is added when it is back; the Projects page shows
  the notes still waiting. The note screen opens on top of what you were doing, so nothing underneath is lost. A note
  the computer refuses (for example, its entry was deleted) stays in the list with the reason, where you can send it to
  another entry or copy its text.

  If that entry is open on the phone with unsaved typing, the typing is saved first. A note is never added twice, and
  two notes with the same text are both added. A note you haven't added yet, typed or shared, is kept on the phone and
  is there again when Android closed the app in the meantime (0.20.6); leaving the note screen gives it up.
- **Search and replace** (0.18.0): the search button at the top of a project searches every scene, unsaved typing in the
  open scene included, with match case and whole word. **Replace all** first lists every change per scene, where you can
  untick scenes; nothing is written before you confirm.

  Scenes that changed meanwhile, are read-only, have unsaved work in the desktop app or a kept draft on the phone are
  skipped with the reason. The computer keeps the old text in each scene's history, and **Undo** puts back every scene
  that hasn't changed since (one undo per project, until the next replace).

  If the app is closed in the middle, it does not carry on by itself; Undo is offered. Since 0.23.0 search looks through
  the story bible too, and works without the computer in the texts on this phone; it names what it could not search.

  Replace changes scenes only. Replace and Undo need the computer, and stay off until it has opened the project (also
  just after a reconnect).
- **Writing goal** (0.17.0): a daily word goal in Settings (off, 250, 500 or 1,000 words). The Projects page shows
  today's words and how many days in a row you met it. Words you type in scenes count once the computer has saved
  them. It counts the words a save adds: the save of an accepted AI result or a restored version doesn't count, but
  redoing one later, or undoing a deletion, counts like typing. Counted on the phone only.

</details>

<details><summary>Offline: the details</summary>

- **Offline** (0.19.0): the phone keeps a copy of the projects you open, so you can read and write with the computer
  off; what you write is sent when it is back. See *Working offline* below.

</details>

<details><summary>Models and settings: the details</summary>

- **The model's settings** (0.3.0, RulZ LLM Suite 0.35.0): a line under the title names the model that writes and which
  of its Writing (or Adventure) settings apply. When it runs with other load settings, **Reload** loads it again with
  them; **Keep as is** hides the bar. Nothing reloads by itself, and the settings are changed on the computer.
- **Models on a rented computer** (vast.ai) are marked **Rental**; your text is sent there when you choose one. They are
  loaded on the computer only.
- **OpenRouter models** (0.4.0; needs RulZ LLM Suite 0.36.0) ticked **Allow other apps** on the computer are marked
  **OpenRouter** with **Free** or **Paid**; your text goes to OpenRouter when you choose one.
- **Settings**: the model of the open project; notifications when a job finishes while the app is in the background
  (writing jobs, and since 0.23.0 adventure passages started on this phone and Guided chapter plans and scenes),
  **Stay connected in the background** (Android shows a small ongoing notification for it); this phone's look, text
  size and line spacing for writing and reading (0.16.0), the writing goal (0.17.0), and name; switch or forget computers.

</details>

## While a job runs

The phone stays awake while a job runs, so its end is not missed. If the connection drops, it stays awake for at most
10 minutes after the first drop. Each job is told once. Guided jobs are followed only while their project is open: the
result of one you left is shown when you open the project again. If the connection drops at the moment you start an
adventure passage, that passage may not notify. The list of running jobs is not kept when Android ends the app.

## Working offline

(0.19.0) With the computer off or out of reach, you can still read and write in projects you opened on this phone before.
**Forget this computer** and uninstalling the app delete text that was not sent yet, so let waiting texts be sent first.

<details><summary>How to start and what you see</summary>

Open the app and, on the page that can't reach the computer, tap **Work offline**. It is offered once a project has been
opened on this phone with the computer connected. A banner under the top bar says "Offline: your text is kept on this
phone", and the app looks for the computer in the background.

</details>

<details><summary>What is kept on the phone</summary>

While the computer is connected, the app keeps a copy on the phone of each project you open: the list of projects, each
project's outline and story bible, and every scene and entry. It stays up to date by itself, in the background. The copy
is only a help: losing it costs nothing, since the computer has everything.

**Settings > Offline** has the switch (on by default), shows how much room the copies take, and **Delete the copies**
removes them. Text you wrote that the computer hasn't received is not part of the copies and is not deleted with them.

</details>

<details><summary>What works offline</summary>

The Projects page lists the projects that have a copy ("Not on this phone yet" marks the others), and
you can open one, read every scene and entry, and write in them. The save badge says **On this phone** for text the
computer doesn't have yet.

</details>

<details><summary>What needs the computer</summary>

New projects, Adventures, new scenes, chapters and entries, deleting, changing the
outline, Write with AI, Guided, State, Check, Interview, Replace, Earlier versions and choosing the model. Each says
"This needs your computer" instead of failing.

</details>

<details><summary>How the text is sent</summary>

What you write is kept on the phone within two seconds, and it is sent when the computer answers, by itself, also for a
project you have closed. The Projects page shows how many texts are waiting, with the project, the scene and the time;
each one can be opened, tried again, copied or thrown away (it asks first).

**Forget this computer** says how many texts, waiting quick notes included, would be lost. A text is sent only when the
file on the computer is still the one you started from, and the computer keeps the text it replaces in the scene's
history. One scene or entry can be up to 4 MB; a longer one stays on the phone and says so.

</details>

<details><summary>When both sides changed</summary>

If the scene changed on the computer while you wrote on the phone, nothing is sent. The text
is marked **Needs you**; open it and the conflict screen shows both texts, and you choose which to keep.

</details>

<details><summary>When a scene was removed on the computer</summary>

Your text is not thrown away. The screen says the scene was removed and
shows your text. **Keep it on this phone** closes the scene and leaves the text in the waiting list; restoring the scene
from the trash on the computer sends it. You can also copy the text, or throw it away (it asks first). For a story
bible entry, **Make it again** creates the entry on the computer with your text.

</details>

<details><summary>When you delete a scene or entry with unsent text</summary>

The text is sent first, so the computer's trash holds it. If it
can't be sent, it stays on the phone in the waiting list, and restoring the scene from the trash brings the two together.

</details>

## Limits

- Results of **Write with AI**, summaries, outline proposals, **Check**, **Update state** and **Interview** that you
  start on the phone show only on the phone; the computer sees them once you accept or apply them. **Guided**
  stories and **Adventures** show on both, but suggestions in the Guided forms and lists only where you asked for them.
- If the computer's window has unsaved edits in a scene and you save that scene from the phone, the window shows its
  usual "changed on disk" warning.
- One AI job at a time, and not while the computer is generating (for example a chat, a Writing action, an adventure
  passage or a benchmark), whichever model it uses.
- LLM Suite must be running on the computer.
- Desktop only: the writing benchmark, recording and exporting training data, exporting an ordinary (not guided) project,
  deleting projects, adventures and adventure branches, emptying the trash, and the history of Bible entries and other
  files than scenes.

## Security

- The computer listens only on its Tailscale address (100.x.y.z), never on your home network or the internet. Tailscale
  encrypts the connection (WireGuard), and only devices in your tailnet can reach it.
- Every connection must start with the pairing code. After 10 wrong codes from one address, the computer
  stops listening to it for 10 minutes. **New pairing code** in the computer's **Settings > Phone access** disconnects
  every phone using the old one.
- Pair only with a code or link from your own computer. When you open a pairing link (by scanning the QR
  code), the app shows the address first, and says so when it would replace a computer you already saved. A link you
  paste is used at once.
- The computer answers only the Writing requests listed in the contract; the chat, tools and settings of RulZ LLM Suite
  are not reachable from the phone.
- The pairing code is kept in the app's private storage on the phone.

## How it works

The computer serves a list of typed requests and events over a WebSocket on its Tailscale address; this app sends them.
The app is React, Tailwind and zustand in a [Capacitor](https://capacitorjs.com) shell, like RulZ Coding Agent for
Android.

<details><summary>The messages and the shared code</summary>

With phone access on, the computer serves a list of typed requests and events over a WebSocket at
`ws://<tailscale-ip>:7421/rulz-writer`. This app sends them (`src/lib/remote.ts`). The messages:

```
phone → computer   { t: 'hello', token, device, protocol, features }   first, within a few seconds (features: what
                                                                    this version understands, may be left out)
                   { t: 'invoke', id, channel, args }
computer → phone   { t: 'welcome', protocol, version, name }  |  { t: 'denied', reason }
                   { t: 'result', id, ok, value | error }
                   { t: 'event', channel, payload }
```

`src/shared/` is copied from the desktop app (`npm run sync-shared`, which looks for it next to this folder, in
`apps/rulz-llm-suite`): the contract `phone.ts` and the files it uses. The logic that matters for safety is in
`src/lib/` as plain functions with tests: saving and conflicts (`autosave.ts`), the accept check (`accept.ts`), the job
list (`jobs.ts`), outline and state operations (`outlineOps.ts`, `stateOps.ts`).

</details>

## Building

Needs Node.js 22+, Java 21 and the Android SDK (platform 36 and build-tools; Android Studio installs them).

```
npm install
npm run android:apk        # builds the web part, syncs it into android/, and runs Gradle
```

This works on Windows, macOS and Linux.

The APK is `android/app/build/outputs/apk/debug/app-debug.apk`. Copy it to the phone and open it (allow installing from
that source), or with the phone plugged in and USB debugging on: `adb install -r <path to the apk>`.

Set `ANDROID_HOME` to the SDK folder, or create `android/local.properties` with
`sdk.dir=C:\\Users\\you\\AppData\\Local\\Android\\Sdk`. To work on it in Android Studio: `npx cap open android`.

The APK isn't debuggable, so Android can compile it ahead of time. To attach a debugger, or `chrome://inspect` to the
page, make a debuggable one: `node scripts/gradle.mjs assembleDebug -PdevBuild` after `npm run android:sync` (in Android
Studio, add `devBuild=true` to your own `~/.gradle/gradle.properties`).

## Releasing

Bump `version` in `package.json` and `package-lock.json` (both places) and `versionName` (and `versionCode`, by one)
in `android/app/build.gradle`; they must agree.

Merging that change to `main` makes the suite's Auto tag workflow create the tag `writer-android-v<version>` and start
the Apps workflow, which builds the APK and publishes it as `RulZ-Writer-<version>.apk` on a release. The launcher's QR
code then points to it. Push the tag by hand only if that didn't happen.

`npm run android:release` makes an unsigned release build; the published APK is the signed debug build, not debuggable.

## Development

```
npm run dev          # the app in a desktop browser at http://127.0.0.1:5199
npm test             # unit tests (pairing links, the connection, saving, accepting, jobs, outline and state)
npm run typecheck
node scripts/gradle.mjs testDebugUnitTest   # unit tests of the Android part, after npm run android:sync
```

In a browser, saved computers go to `localStorage`, and a pairing link can be given as `?pair=<link>`.

## Later

Not in this version: adding or moving scenes while the computer is off, notifications after Android stops
the app (push notifications would need a cloud service), a built-in QR scanner (the phone's camera app does it),
several computers at once.

## License

MIT, except the RulZ name and logo; see [LOGO-NOTICE.md](LOGO-NOTICE.md).
