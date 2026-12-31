# RulZ Coding Agent for Android

Watch and control [RulZ Coding Agent](../rulz-coding-agent) on your computer from your
Android phone. Give it tasks, answer its "Is this OK?" questions, follow its steps, look at the files it changed,
run your app, undo, all from the phone, while the AI and your projects stay on the computer.

The phone reaches the computer over [Tailscale](https://tailscale.com), so it works from anywhere without opening
anything to the internet. It needs Android 7.0 or later.

**Documentation:** the wiki's [Android App](https://github.com/speedyrulz/RulZ-AI-Tools-Suite/wiki/Coding-Agent-Android-App)
and [Phone Access](https://github.com/speedyrulz/RulZ-AI-Tools-Suite/wiki/Coding-Agent-Phone-Access) pages.

## Getting started

1. Install Tailscale on the computer and on the phone, and sign in to the same account on both.
2. On the computer, update RulZ Coding Agent to **0.6.0** or later, open **Settings** and, under **Phone access**,
   turn on **Let my phone connect**. The first time, Windows may ask whether RulZ Coding Agent may use your networks:
   allow it.
3. Install this app on the phone: on the **RulZ AI Tools Suite** launcher's home page press **Coding Agent for
   Android** (or open the RulZ Coding Agent page there), scan the QR code with the phone's camera, download the APK
   and open it (allow installing from that source). The QR code always points at the newest release; the APKs are also on the suite's
   [Releases](https://github.com/speedyrulz/RulZ-AI-Tools-Suite/releases) page, tagged `coding-agent-android-v<version>`.
   Or build it yourself, see *Building* below.
4. Tap **Add computer**, then **Scan QR code** and point the camera at the QR code in the computer's Settings (the app
   asks for camera access the first time). You can also scan it with the phone's camera app, tap the link and
   then **Connect**. Or tap **No camera? Type it in instead**: paste the pairing link and tap **Use**, or type the
   address, port and pairing code shown next to the QR code and tap **Connect**. The scanner reads the code on the phone; no picture leaves it.

The app remembers the computer and reconnects by itself, also after the phone sleeps or switches networks
(more slowly while the app is in the background, to save battery). After a wrong pairing code it doesn't try again
by itself, since every try counts towards the computer's limit; **Try again** on the banner does. The app's data
(the computer's address and pairing code) is left out of Android backups.

**Several computers** (0.23.0): pair more than one and every one stays connected, not only the one on screen.
You work in one computer at a time.

<details><summary>How several computers work together</summary>

- The Computers page shows each one's state (working, waiting for you, paused, idle with its project, offline, or why it turned the phone away).
- Notifications come from all of them, named by computer when you have more than one; their buttons answer on that computer, and tapping one opens that computer's project.
- The ongoing notification, the widget and the tile show the computer that needs you most.
- While the app isn't on screen, the other computers stay connected only while **Stay connected in the background** is on.
- A computer that turned the phone away (wrong code, locked) is only tried again when you open it or press **Try again**, also after the app restarts.
- It works with any RulZ Coding Agent version.

</details>

## What you can do

Many features need a minimum version of RulZ Coding Agent on the computer: each entry below names it, and the wiki has
them [in one table](https://github.com/speedyrulz/RulZ-AI-Tools-Suite/wiki/Coding-Agent-Android-App#features-and-versions).

### Projects, chat and messages

Open or create projects, give tasks, answer questions, add notes, queue tasks and attach PDFs and pictures.

<details><summary>Show the details</summary>

- **Projects**: the project open on the computer shows at the top; open another, create one, or browse the
  computer's folders with **Open folder**. The computer has one open project at a time, so opening one here opens it
  there too, and the computer's window follows.
- **Chat**: what you asked and what the agent says, live. Type the next task and press the arrow; the red square stops
  the task. Questions from the agent and "I'm stuck" pauses show here as on the computer, including **Get help from
  another model** (needs RulZ Coding Agent 0.29.0; a model on a rental or at OpenRouter shows its warning and needs your
  yes; the notification keeps only Keep going and Stop).

  The model's thoughts show live in a **Thinking…** box above its reply, which folds away into **Thought process** when
  the answer starts (tap it to open or close); turn on **Keep thinking open after the answer** in Settings to leave it
  open. When thinking is off or its budget is 0 in Model settings, the status says so instead. Thoughts need RulZ Coding
  Agent 0.10.0 on the computer, and keeping them open needs 0.11.0.
- **Drafts are kept** (0.25.0): text typed in the message box and not sent is still there after the app is closed, Android
  stops it or the phone restarts, separately for each computer and project. It goes once it is sent, queued, added as a
  note or cleared; a half-typed answer is only kept for its own question. Attached files are not kept.
- **Notes while a task runs** (needs RulZ Coding Agent 0.11.0): the box turns into **Note for the agent**. **Add note**
  gives the agent your note before its next step; **Send now** also cuts its current reply short so the note applies
  at once (commands already running go on). Notes still waiting show above the box, each with **Send now** and an X to
  take it back. The red square still stops the task. With an older RulZ Coding Agent the box stays as it was.
- **Message actions** (Copy needs nothing; Delete, Run again and Edit need RulZ Coding Agent 0.12.0): the ⋮ button beside
  a message, or pressing and holding it, opens a sheet. **Copy** puts its text on the phone's clipboard. **Delete**
  asks first; deleting a request also deletes your notes and my replies to it, and a request that changed files must be
  undone first. On your latest request, when no task runs, **Run again** and **Edit and run again** first undo that
  task's file changes, then run it again.
- **Quick prompts**: a row of chips above the message box. **Save** keeps what you typed; tap a chip to put its text
  in the box (added on a new line when the box already has text; nothing is sent). Press and hold a chip, or turn on
  the pencil, to edit or delete it (**Undo** brings a deleted one back). One list of up to 30, kept on the phone for every
  project and computer.
- **Queue** (needs RulZ Coding Agent 0.29.0): the list button beside the message box adds what you typed to the
  computer's task queue instead of sending it.

  The **Queue** bar above the box opens the list: each request's state, move up or down and remove for the ones that
  have not started, **Start queue** (with the warning and your yes for a model on a rented computer or at OpenRouter),
  **Pause** (after the running task), **Stop queue**, **Clear finished**, and why it paused. Each request runs as an
  ordinary task that waits for you on approvals and questions.
- **PDFs** (0.10.0): the paperclip next to the arrow attaches up to 10 PDFs (50 MB each) from the phone to the next
  task. They are sent to the computer in pieces, with progress, cancel and **Try again**. This needs RulZ Coding Agent
  0.23.0 on the computer; with an older one the paperclip stays hidden.
- **Pictures** (0.26.0; needs RulZ Coding Agent 0.37.0): the paperclip also takes PNG, JPEG and WebP pictures, up to 4
  per message and 30 MB each. The phone makes each one smaller first (at most 1536 pixels on its long side) and writes
  it as a new file, so a photo's location and camera details never leave the phone.

  The model must be able to see images; if it can't, the message is not sent and the app says so. HEIC, AVIF and GIF
  can't be sent: save a copy as JPEG, or send a screenshot. Like PDFs, pictures go only with a message that starts a
  task, and show as name chips, without thumbnails.

</details>

### Approvals, steps, files and your app

Answer **Is this OK?**, follow the steps and changed files, read the project's files, run and check your app.

<details><summary>Show the details</summary>

- **Is this OK?**: approval requests come up as a sheet over whatever you're looking at. **Allow**, **Allow for this
  task** or **Don't allow**; the back button leaves the app rather than refusing by accident. A question that is asked
  every time has no **Allow for this task** (needs RulZ Coding Agent 0.31.2).
- **Steps** and **Files**: each step with its command and output, and each changed file as a diff. When the agent keeps
  a checklist for the task, a **Plan** above the steps shows each item as done, being worked on or not started, with
  "N of M done" (needs RulZ Coding Agent 0.20.0). When the task used
  a draft model (MTP), **Drafts** above the steps shows how many drafted tokens the model accepted and the time that
  saved; tap it for the counts (needs RulZ Coding Agent 0.10.0).
- **Review the changes** (0.25.0): after a task that changed files, the end of the chat shows "N files changed" with
  **Review** (also for a stopped or failed task; not once it is undone or its messages are deleted). A file's diff has
  **Previous**, "2 of 5" and **Next** to step through the task's files, and a button that wraps long lines instead of
  scrolling sideways (kept while the app is open).
- **Ask about this file** (0.25.0): the question-mark button on a diff, and on a file in **Browse**, adds the file's path to
  your message and goes to the chat. Nothing is sent. While the agent is asking a question it becomes part of your answer.
- **Browse** (0.21.0; the tab shows when the computer has RulZ Coding Agent 0.30.0 or later): the open project's folders
  and files, read-only, kept up to date while the agent works (0.24.1); tap a file to read it with colours (the first
  5000 lines). Back closes the file or goes up a folder.

  Only projects opened or created on the computer at least once can be browsed; never a whole drive, your user folder or
  its Desktop, Documents, Downloads and similar folders. Sensitive files (`.env`, keys, `.ssh`, `.git`, names with
  secret, credential, token or password) show a lock and don't open; installed folders such as `node_modules` are
  dimmed; files over 1 MB or that aren't text say so.
- **App**: **Run my app** on the computer and watch its output; **Fix this** when it crashes. For web apps, **Open on
  this phone** opens the address with the computer's Tailscale address (the dev server must accept outside visits:
  `--host` for Vite). When the agent doesn't know how to start the app, **Ask the AI to work it out** or **I know the
  command** (type a PowerShell command such as `npm start`; **Save and run** saves it and starts the app).
- **See my app** (0.26.0; needs RulZ Coding Agent 0.37.0): on the **App** tab, a picture of the first screen of your web
  page, taken by the computer at **Phone** or **Computer** width, also when the dev server doesn't accept outside
  visits. Pinch or double-tap to zoom; **Take a new picture** after a change.

  It is a fresh visit (not signed in) and takes up to 30 seconds. The picture is kept only while its screen is open. The
  button shows when your app has a page: a local address, or the HTML page **Run my app** opened.
- **⋮ menu**: Run my app (**Stop my app** while it runs), Share my app, **Check my app** (tries your app out and lists
  what is broken without changing anything; **Fix these** then fixes it), Undo last task, Reverse engineering, History (go
  back to before any task), Notes, Settings.
- **Saved checks**: after a task that changes files, the computer runs the project's saved checks; the phone shows the
  notice ("3 of 4 saved checks still work.") with **Fix these** and **This changed on purpose**. The Checks list itself
  is only on the computer.
- **Save to GitHub** is only on the computer: the phone can't start a save (the link to the repository shows in the
  conversation afterwards).

</details>

### Notifications, sharing and the widget

Hear when a task ends or needs you, answer from the notification, share into the agent, see its state on the home screen.

**Leave the app with the Home button.** Swiping it out of the recent apps list ends the background connection, and
notifications stop until you open the app again.

The widget, the tile and answering from a notification need **Stay connected in the background** (Settings >
Notifications).

<details><summary>Show the details</summary>

- **Notifications** (Settings > Notifications): when a task finishes (with the agent's last words), and when it waits
  for you: a permission request, a question or a pause. Tap one to go to the project. They come only while the app isn't
  on screen, and a waiting notification disappears once it's answered, here or on the computer.

  To get them while you use other apps, **Stay connected in the background** keeps the connection open, which Android
  shows as a small ongoing notification that says what the agent is doing (working, waiting for your OK, a question,
  paused); while a task runs, the phone also stays awake so messages arrive right away.

  If they stop after the phone has been locked a while, use **Battery settings** to let the app run without battery
  limits. Settings explains why notifications can't show, if Android blocks them, and shows the last one sent.
- **Remind me again** (0.27.0; on by default): a waiting notification you don't react to sounds again after 5 and 15
  minutes, then stays quiet. Answering it, tapping it or swiping it away ends the reminders. While that computer is open
  in the app nothing sounds; leave without answering and a reminder you missed sounds once. For one
  second after the notification appears or sounds again, a tap on Allow or Keep going is ignored.
- **Queue and practice batches** (0.27.0): one notification when a queue is finished or pauses because of a problem (with
  the reason), and one when a practice batch ends (with the score). None when you paused or stopped it yourself. The
  tasks of a batch no longer notify one by one; queued tasks still do. Follows **When a task is finished**. The queue
  needs RulZ Coding Agent 0.29.0, a batch 0.22.0.
- **Answer from the notification** (0.18.0): while **Stay connected in the background** is on, the waiting
  notification has buttons, so you can answer without opening the app. Without it, the notification only opens the
  app when tapped.
  - **Permission request**: it shows what the agent wants to do and the first line of the command or file on its own
    line (cut at 200 characters). When Allow acts from the notification, the small pop-up shows that command next to the
    buttons. **Allow** gives permission for this one action (never for the whole task; that is only in the app).

    On Android 12 and later, Allow asks you to unlock the phone only when it's locked; when it's unlocked, Allow is one
    tap, but a tap within one second of the notification appearing is ignored, so a tap meant for something else doesn't
    allow by accident.

    Allow opens the app on the request instead of acting from the notification on Android 7 to 11, when the request has
    a risk warning, and when the command is not one short line (over 200 characters, or more than one line) of plain
    characters (English letters, digits and punctuation, with single spaces), so Allow only acts on a command you can
    see in full.
  - **Question**: **Reply** opens a text box in the notification; an empty reply sends nothing.
  - **Pause**: **Keep going** or **Stop**.
  - **Reply** and **Keep going** ask you to unlock the phone first, like Allow (Android 12 and later; on Android 7
    to 11 they open the app instead). **Don't allow** and **Stop** are one tap on every Android version.
  - On the lock screen: Don't allow and Stop work without unlocking only when your lock screen shows notification
    content. When it is set to hide sensitive content, Android shows only the notification's title there, with no
    command, question or buttons, so you unlock first.
  - After a press the notification says "Sending your answer…" and goes away once your computer has it. If it can't
    be answered from there (not connected, already answered, or Android closed the app), it says why; tap it to
    open the app.
- **Progress and Stop** (0.28.0): while a task runs, the chat's status line and the ongoing notification show how long
  it has been running and its steps. The notification also has a bar when the agent keeps a checklist, and **Stop**: one
  tap, without unlocking (your lock screen must show notification content).

  A tap within one second of the button appearing, or moving to another task, is ignored, and an old button never stops
  a newer task. In a queue, Stop ends the task and pauses the queue. During a practice batch there is no Stop, because
  it would only skip one try. There is no time-left estimate.
- **Reply to a finished task** (0.28.0): with **Stay connected in the background** on, a finished task's notification
  has **Reply**: what you type starts the next task in the same project on the same computer. Android 12 and later ask
  you to unlock first; Android 7 to 11 open the app instead.

  When something else runs, your request goes into the queue (needs RulZ Coding Agent 0.29.0), and the notification says
  whether it runs by itself. When another project is open on the computer by then, nothing starts. If it can't be sent,
  the notification says why and keeps your text until you swipe it away; the lock screen never shows it. If the
  connection drops while sending it says "Not sure it arrived"; it is never sent twice.
- **Share into the agent** (0.20.0): RulZ Agent is in Android's share menu for text, links, a text file (0.24.1), PDFs
  and pictures (0.26.0). Shared text goes on a new line in the open project's message box; it is not sent until you
  press the arrow.

  Shared PDFs and pictures are attached like ones from the paperclip, with the same limits, once no task is running. For
  several files at once, Android also offers the app for other kinds; those are left out, and the app says which. If no
  computer is connected or no project is open, a strip says what the shared item is waiting for, with an X to drop it.
- **Widget and Quick Settings tile** (0.20.0): a home-screen widget and a tile in the pull-down panel show what the
  agent is doing (working, waiting for you, paused, idle, not connected) and the project; tap to open the app. They
  stay current only while **Stay connected in the background** is on; otherwise they say "Open the app to connect".
  If Android closed the app itself, that can take up to about half an hour (0.24.1).

</details>

### Models and settings

Switch models and change the computer's settings.

A model on a rented computer or at OpenRouter is only used when you choose it. With an OpenRouter model, your code and
messages go to OpenRouter.

<details><summary>Show the details</summary>

- **Model quick switch**: tap the model under the project name to switch models (not during a task), with a shortcut to
  Model settings.
- **Model settings** (Settings > AI model): the same as on the computer. **How it writes** covers temperature, top P,
  top K, repeat penalty, longest answer and thinking (with a warning that a budget of 0 skips thinking), saved per
  model.

  **How it loads** covers context length, GPU layers, flash attention, KV cache, GPU split (with **Fill GPU n first**
  and sliders), the draft model (automatic, built-in MTP layers or any draft file in RulZ's models folder) and draft
  (MTP) tuning, with RulZ's memory estimate as you change them; saving restarts a loaded model.

  Expert offload (MoE) is only on the computer; the phone sends only the settings you change, so a value set on the
  computer is kept. This needs RulZ Coding Agent 0.8.0 on the computer; the GPU split, draft tuning and estimate need
  RulZ LLM Suite 0.3.7, **Fill GPU n first** needs 0.83.0, and the draft model choice needs RulZ Coding Agent 0.9.2 and
  RulZ LLM Suite 0.3.9.
- **Settings per mode** (0.10.0): Model settings shows the Coding and Reverse engineering settings from RulZ LLM Suite,
  with **Settings for** to change each one's load settings, and a bar offers to reload a model that runs with others.
  This needs RulZ Coding Agent 0.23.0 and RulZ LLM Suite 0.35.0 on the computer; with older ones it stays hidden.
- **Models on a rented computer** are marked **On a rental** and only used when you choose one. A batch run there needs
  its switch on, for every run. Practice counts are those of the model in use. This needs RulZ Coding Agent 0.23.0 and
  RulZ LLM Suite 0.35.0 on the computer; with older ones it stays hidden.
- **New versions** (0.25.0): at most once a day, when you open the app, it asks GitHub whether a newer RulZ Agent release
  exists. If one does, a card on the Projects and Computers pages offers **Open download page** (in the browser; the app
  never downloads or installs anything itself) and **Not now**, which hides it for that version. Settings > This phone
  keeps showing it, and turns it off with **Tell me about new versions**.
- **OpenRouter models** (0.11.0; needs RulZ Coding Agent 0.24.0 and RulZ LLM Suite 0.36.0) are marked **OpenRouter** with
  **Free** or **Paid**. They are only used when you choose one, a batch run there needs its switch on, and a task shows
  what it cost.
- **Settings**: the AI model, keeping thinking open, approval level, instructions, extra tools and, under **Show
  details**, the folder for new projects, the step limit and the command time limit (these change the computer's
  settings); notifications; this phone's look and name; switch or forget computers. The RulZ LLM Suite address and
  API key, phone access itself and recording tasks for reverse-engineering training can only be changed on the
  computer.

</details>

### Reverse engineering and practice

Start reverse-engineering and practice tasks, run batches, see the scoreboards.

**In a batch run, tools that ask for approval are approved automatically.**

<details><summary>Show the details</summary>

- **Reverse engineering** (⋮ menu, and a card on a new project's first screen): start the tasks RulZ LLM Suite's Reverse
  Engineering page offers, run on the computer in the open project: analyse a program or folder with the Suite's
  question templates, clone pieces of it or all of it as new code, or start one of the training kit's **Practice** tasks
  (with how often each was solved; the answer is checked when the agent finishes).

  **Done** lists every RE session with its grade. **Record for training** records them in RulZ LLM Suite. Needs RulZ
  Coding Agent 0.18.0 and RulZ LLM Suite 0.15.0 on the computer. A **Skills** switch offers the model the RE skills from
  RulZ LLM Suite for practice tasks and batch runs (off by default, so results stay comparable); it needs RulZ Coding
  Agent 0.26.0.

  The **Kit folder** on the Practice tab can be typed or browsed to, and is saved on the computer when you leave the
  box.
- **Batch runs** (Practice tab; needs RulZ Coding Agent 0.22.0): **Start batch run** runs the practice tasks one after
  another without you, grades each and keeps a score per run. Set **At most tasks**, **Tries per task**, **Minutes /
  task** and **Only unsolved**, and give the run a label such as `base` or `lora-v2` to tell runs apart later.

  Tools that ask for approval are approved automatically in a batch run. While it runs, the card shows the task, the
  progress and how many were solved; **Stop after this task** lets the current task finish, **Stop now** ends it at
  once. The **Scoreboard** lists the saved runs with their counts per outcome and each task's result.
- **Coding practice** (Project menu): the computer's coding practice scoreboard and runs, read only; runs are started
  and stopped on the computer. This needs RulZ Coding Agent 0.31.0 or later on the computer.

</details>

## Security

- The computer listens only on its Tailscale address (100.x.y.z), never on your home network or the internet.
  Tailscale encrypts the connection (WireGuard), and only devices in your tailnet can reach it.
- Every connection must start with the pairing code. After 10 wrong codes from one device, the computer stops
  listening to it for 10 minutes. **Make a new code** on the computer disconnects every phone using the old one.
  Since RulZ Coding Agent 0.19.0, codes tried over several connections at once count too, web pages from other sites
  are turned away, and one device can't hold more than 8 connections waiting for the code.
- The phone never receives the pairing code back, and can't change phone access, open dialogs on the computer, open
  its browser, or show files in Explorer.
- The pairing code is kept in the app's private storage on the phone.
- Unsent drafts (0.25.0) are kept there too, are left out of Android backups, and go when you forget their computer.
- Apart from your own computers, the app contacts only GitHub (0.25.0): a plain request to `api.github.com`, at most once
  a day, for the list of releases. It sends nothing about your computers or projects, no account and no cookie (GitHub
  sees the phone's address, as with any web request). **Tell me about new versions** in Settings turns it off.

## How it works

The computer app's window talks to its main process through a list of typed requests and events (`src/shared/ipc.ts`).
With phone access on, the computer also serves those same requests over a WebSocket at `ws://<tailscale-ip>:7420/rulz`
(`src/main/remote/` in the desktop app). This app sends them over that socket instead, so the phone and the computer's
window see the same state and events.

One thing is left out to save data: when the phone connects, older tasks come without the longer outputs of their steps,
and opening such a step asks for its output. The messages:

```
phone → computer   { t: 'hello', token, device, protocol }       first, within 10 s
                   { t: 'invoke', id, channel, args }
computer → phone   { t: 'welcome', protocol, version, name }  |  { t: 'denied', reason }
                   { t: 'result', id, ok, value | error }
                   { t: 'event', channel, payload }
```

`src/shared/` is copied from the desktop app (`npm run sync-shared`, which looks for it next to this folder, in
`apps/rulz-coding-agent`); `protocol` tells the two apps apart when they
don't match.

The app is React, Tailwind and zustand (like the desktop app) in a [Capacitor](https://capacitorjs.com) shell.

## Building

Needs Node.js 22+, Java 21 and the Android SDK (platform 36 and build-tools; Android Studio installs them).

```
npm install
npm run android:apk        # builds the web part, syncs it into android/, and runs Gradle
```

The APK is `android/app/build/outputs/apk/debug/app-debug.apk`. Copy it to the phone and open it (allow installing
from that source), or with the phone plugged in and USB debugging on: `adb install -r <path to the apk>`.

Set `ANDROID_HOME` to the SDK folder, or create `android/local.properties` with `sdk.dir=C:\\Users\\you\\AppData\\Local\\Android\\Sdk`.
To work on it in Android Studio: `npx cap open android`.

The APK isn't debuggable, so it starts faster. To attach a debugger or open the page in `chrome://inspect`, build with
`node scripts/gradle.mjs assembleDebug -PdevBuild` (in Android Studio, add `devBuild=true` to your own
`~/.gradle/gradle.properties`).

## Releasing

The app lives in `apps/rulz-coding-agent-android` of the RulZ AI Tools Suite repository. To release:

1. Raise `version` in `package.json` and `package-lock.json` (`npm version <version> --no-git-tag-version` does both).
2. In `android/app/build.gradle`, set `versionName` to the same version and raise `versionCode` by one.
3. Merge to `main`. The suite's Auto tag workflow (`.github/workflows/auto-tag.yml`) pushes the tag
   `coding-agent-android-v<version>` and starts the Apps workflow. It makes no tag when the versions disagree.

Push the tag by hand only if that workflow failed:

```
git tag coding-agent-android-v<version> && git push origin coding-agent-android-v<version>
```

The Apps workflow checks the versions match, runs the tests, builds the APK and publishes it as
`RulZ-Agent-<version>.apk` in a release. The launcher picks the new release up and its QR code then points at it.
The APK is signed with the debug key kept in the `ANDROID_DEBUG_KEYSTORE` repository secret (the base64 of
`%USERPROFILE%\.android\debug.keystore`); it must stay the same key, or Android refuses to install an update over
an installed copy.

## Development

```
npm run dev          # the app in a desktop browser at http://127.0.0.1:5199
npm test             # unit tests
npm run typecheck
```

In a browser, saved computers go to `localStorage`, and a pairing link can be given as `?pair=<link>`. To try it
against a computer app on the same machine, start RulZ Coding Agent with `RULZ_AGENT_REMOTE_HOST=127.0.0.1` so phone
access listens there, and add the computer as `127.0.0.1`.

## Later

Not in this version: notifications after Android stops the app
(push notifications would need a cloud service).

## License

MIT, except the RulZ name and logo; see [LOGO-NOTICE.md](LOGO-NOTICE.md).
