# Android App

**RulZ Coding Agent for Android** is a remote control for RulZ Coding Agent on your computer. From the phone you can give tasks, answer the agent's questions, follow its steps and changed files, run your app and undo. The AI, RulZ LLM Suite and your projects all stay on the computer; the phone only shows what happens there and sends your choices back.

The phone reaches the computer over [Tailscale](https://tailscale.com), so it works from anywhere without opening anything to the internet. For the computer's side (turning phone access on, and how it is protected), see [Phone Access](Coding-Agent-Phone-Access).

## What you need

- An Android phone with Android 7.0 or later.
- RulZ Coding Agent on the computer, with **Let my phone connect** turned on under **Settings → Phone access**. Some features need a newer version there; see [Features and versions](#features-and-versions).
- Tailscale on the computer and on the phone, signed in to the same account.

## Install the app

Press **Coding Agent for Android** on the launcher's home page and scan the QR code with your phone to download the newest APK, then install it.

<details>
<summary>Show the steps</summary>

1. Open the RulZ AI Tools Suite launcher on the computer (1.11.0 or later). On the home page, press **Coding Agent for Android** to show its QR code (since 1.14.0; older versions show the code on the home page itself). The **Phone app** card on the RulZ Coding Agent page shows it too.
2. Scan the code with the phone's camera and open the link. It downloads the APK.
3. Open the APK to install it. Android asks you to allow installing apps from that source (your browser or files app) the first time.

The code always points at the newest release. **Copy link** copies the same download link, and **Release notes** opens the release. The APKs are also on the suite's [Releases](https://github.com/speedyrulz/RulZ-AI-Tools-Suite/releases) page as `RulZ-Agent-<version>.apk`, in releases tagged `coding-agent-android-v<version>` (versions before 0.5.0 are in the archived [old repository](https://github.com/speedyrulz/rulz-coding-agent-android/releases)).

The app doesn't update itself. Since 0.25.0 it tells you when a newer version is out: at most once a day, when you open it, it asks GitHub, and a card on the Projects and Computers pages offers **Open download page** (your browser) or **Not now**, which hides it for that version.

**Settings → This phone** keeps showing it and turns it off with **Tell me about new versions**. It sends nothing about your computers or projects. To update, download and install the newest APK the same way. If the phone's app and the computer's app are too far apart to work together, the phone says which one needs updating.

</details>

## Pair with the computer

Turn on **Let my phone connect** in the computer's Settings, then scan the QR code it shows with the phone app.

<details>
<summary>Show the steps</summary>

1. On the computer, open **Settings → Phone access** and turn on **Let my phone connect**. The first time, Windows may ask whether RulZ Coding Agent may use your networks. Allow it, or the phone can't connect.
2. Settings shows a QR code with the computer's Tailscale address, the port (7420) and a pairing code (the eye button shows the code).
3. In the app tap **Add computer**, then **Scan QR code** and point the camera at the code (since 0.20.0; the app asks for camera access the first time, and the picture never leaves the phone). The app saves the computer and connects. Or scan it with the phone's own camera app, tap the link, and tap **Connect** when the app asks whether to connect. Since 0.24.6 that question also shows the computer's second address (its Tailscale name), when the code has one.

No camera, or scanning doesn't work? In the app tap **Add computer**, then **No camera? Type it in instead** (since 0.28.4 the scanner has a **Type it in instead** button too, when the camera cannot be used). Then either:

- Paste the pairing link if you copied it, and tap **Use**.
- Or type the **Address**, **Port** and **Pairing code** shown on the computer, give it a **Name** if you like, and tap **Connect**.

Use the computer's Tailscale address (100.x.y.z, as shown in its Settings) or its Tailscale name. The computer listens only there, so a home-network address or an IPv6 address can't connect. Something that isn't an address at all is refused with a message (since 0.14.0).

The app remembers the computers you paired. The start screen lists them under **Your computers**: tap one to connect, or the bin button to forget it. **Forget this computer** in Settings asks first, too (since 0.14.0).

</details>

### Staying connected

- The app reconnects by itself after the phone sleeps or switches networks, more slowly while it is in the background to save battery. While it is reconnecting, a banner says so, and **Try again** tries at once.
- After a wrong pairing code it does **not** try again by itself, because every try counts: after 10 wrong codes the computer stops listening to that phone for 10 minutes. Check the code and tap **Try again**.
- **Make a new code** on the computer disconnects every phone using the old one. Scan the new QR code to connect again.
- The computer's address and pairing code are kept in the app's private storage and left out of Android backups.
- Unsent drafts (since 0.25.0) are kept there too, and go when you forget their computer.

If it can't connect at all, see [Troubleshooting](Coding-Agent-Troubleshooting#the-phone-cant-connect).

### Several computers

*Since 0.23.0.* Pair more than one computer and every one stays connected, not only the one on screen. You still work in one computer at a time.

- **Your computers** shows each one's state: working, waiting for you, paused, idle (with its project), connecting, offline, or why it turned the phone away.
- [Notifications](#notifications) come from every computer, with the computer's name in the title when you have more than one. Their buttons answer on that computer, with the same unlock rules; tapping one opens that computer's project.
- The ongoing notification, the widget and the tile show the computer that needs you most (waiting, then paused, then working) and open that one.
- While the app isn't on screen, the other computers stay connected only while **Stay connected in the background** is on.
- A computer that turned the phone away (wrong code, locked) is only tried again when you open it or tap **Try again**, also after the app restarts. Tapping the same notification twice does nothing the second time.

## Projects

The project open on the computer is shown at the top of the project list. Below it you can make a **New project** (type a name and tap **Create**; **Change** picks another folder for it), open one of **Your projects**, or use **Open folder** to browse the computer's folders. The X button only removes a project from the list; its folder is kept.

The computer has one open project at a time, so opening a project on the phone opens it on the computer too, and the computer's window follows.

## Working on a project

The tabs **Chat**, **Steps**, **Files** and **App** follow the agent live, and **Browse** shows the project's files (needs RulZ Coding Agent 0.30.0). Tap the model's name to switch models.

<details>
<summary>More details</summary>

The project's name is at the top, with the model in use underneath it. The line below the model says where it runs, when that is not your computer, and how full its memory is. Tap the model to [switch models](#model-and-settings). Tabs sit below:

| Tab | What it shows |
| --- | --- |
| **Chat** | What you asked and what the agent says, live. Type the next task and tap the arrow; the red square stops the task. When the agent asks a question, the box answers it. When it is stuck, choose **Keep going**, **Try another way** or **Stop**; with RulZ Coding Agent 0.29.0 on the computer there is also **Get help from another model**. The model's thinking shows in a **Thinking…** box that folds into **Thought process** when it answers; tap it to open or close it. |
| **Steps** | Each step the agent took, with its command and output. When the agent keeps a checklist for the task, **Plan** at the top shows it with "N of M done": a tick for done, a spinner for the step it is on, a dot for one started but not finished, an empty circle for one not started (since 0.7.0). When the task used a draft model (MTP), **Drafts** at the top shows how many drafted tokens were accepted and about how much time that saved; tap it for the counts. |
| **Files** | Every file the task created, changed or deleted, as a diff. Long diffs show the first 2,000 lines. |
| **Browse** | (0.21.0, needs RulZ Coding Agent 0.30.0; the tab only shows then) The project's folders and files, read-only. The list is read again when you open the tab and when a task starts or ends (since 0.24.1). Tap a folder to open it, a file to read it with colours (the first 5000 lines); back closes the file or goes up a folder. Only projects opened or created on the computer at least once; never a whole drive, your user folder or its Desktop, Documents, Downloads and similar folders. Sensitive files (`.env`, keys and key stores, `.ssh`, `.git`, names with secret, credential, token or password) show a lock and don't open, installed folders such as `node_modules` are dimmed, and files over 1 MB or that aren't text say so. See [Browse from the phone](Coding-Agent-Phone-Access#browse-from-the-phone). |
| **App** | **Run my app** on the computer and watch what it prints. **Fix this** hands an error to the agent. For a web app, **Open on this phone** opens it in the phone's browser through the computer's Tailscale address; the app's server must accept visits from other devices (for Vite, start it with `--host`). If the agent doesn't know how to start the app yet, **Ask the AI to work it out** or type the command yourself. |

**Drafts are kept** (0.25.0): text typed in the message box and not sent is still there after the app is closed, Android stops it or the phone restarts, separately for each computer and project. It goes once it is sent, queued, added as a note or cleared, and a half-typed answer is only kept for its own question. Attached files are not kept.

**Review the changes** (0.25.0): after a task that changed files, the end of the chat shows "N files changed" with **Review**, also for a stopped or failed task (not once it is undone or its messages are deleted). A file's diff has **Previous**, "2 of 5" and **Next** to step through the task's files, and a button that wraps long lines.

**Ask about this file** (0.25.0): the question-mark button on a diff, and on a file in **Browse**, adds the file's path to your message and goes to the chat. Nothing is sent. While the agent is asking a question it becomes part of your answer.

**PDFs** (0.10.0): the paperclip next to the arrow attaches up to 10 PDFs of 50 MB each to the next task. They are sent to the computer in pieces; each shows its progress and can be cancelled or tried again. See [PDFs](Coding-Agent-Projects-and-Tasks#pdfs).

**Get help from another model** (0.19.0, needs RulZ Coding Agent 0.29.0): when the agent is stuck, the card also offers the other models. Choose one and it carries on that task for the rest of that task. A model on a rented computer or at OpenRouter shows its warning and needs your yes. The notification keeps only **Keep going** and **Stop**. See [Get help from another model](Coding-Agent-Projects-and-Tasks#get-help-from-another-model).

**Queue** (0.19.0, needs RulZ Coding Agent 0.29.0): the list button beside the message box adds what you typed to the computer's task queue instead of sending it. The **Queue** bar above the box opens the list. For each request it shows the state, and requests that have not started can be moved up or down and removed.

The buttons are **Start queue** (or **Start again** when it is paused), **Pause** (after the running task), **Stop queue** and **Clear finished**, and it says why the queue paused. A model on a rented computer or at OpenRouter shows its warning and needs your yes before the queue starts. Each request runs as an ordinary task that waits for you on approvals and questions. See [The queue](Coding-Agent-Projects-and-Tasks#the-queue).

**Pictures** (0.26.0): the paperclip also takes PNG, JPEG and WebP pictures, up to 4 per message and 30 MB each. The model in use must be able to see images; if it can't, the message is not sent and the app says so.

- The phone makes each picture smaller first (at most 1536 pixels on its long side) and writes it as a new file. A photo's location and camera details never leave the phone.
- HEIC, AVIF and GIF can't be sent. Save a copy as JPEG, or send a screenshot of it.
- Like PDFs, pictures go only with a message that starts a task, not with a note, an answer or a queued request.
- Pictures show as name chips, without thumbnails, also the ones sent from the computer (since 0.19.0). See [Pictures](Coding-Agent-Projects-and-Tasks#pictures).

**See my app** (0.26.0): on the **App** tab, shows a picture of the first screen of your web page, taken by the computer. It works even when **Open on this phone** doesn't, because your app needn't accept visits from other devices.

- Choose **Phone** or **Computer** for the width. Pinch, double-tap or use the buttons to zoom, and press **Take a new picture** after a change. One picture takes up to 30 seconds.
- The button shows when your app has a page to show: a local address it printed, or the HTML page **Run my app** opened.
- It is a fresh visit: you aren't signed in. The picture is kept only while its screen is open. See [A picture of your app on the phone](Coding-Agent-Run-and-Share#a-picture-of-your-app-on-the-phone).

**Notes while a task runs** (0.15.0, needs RulZ Coding Agent 0.11.0): while the agent works, the box becomes **Note for the agent**. **Add note** gives the agent your note before its next step; **Send now** also cuts its current reply short so the note applies at once (commands already running go on). Notes still waiting show above the box, each with **Send now** and an X to take it back. The red square still stops the task. With an older RulZ Coding Agent the box stays as it was.

**Message actions** (0.15.0): the ⋮ button beside a message, or pressing and holding it, opens a sheet. **Copy** puts its text on the phone's clipboard. **Delete** asks first; deleting a request also deletes your notes and the replies to it, and a request that changed files must be undone first.

On your latest request, when no task runs, **Run again** and **Edit and run again** first undo that task's file changes, then run it again. Since 0.28.4 the back button keeps a request you were editing and goes to the menu. Delete, Run again and Edit need RulZ Coding Agent 0.12.0; Copy works with any version. See [Working with messages](Coding-Agent-Projects-and-Tasks#working-with-messages).

**Quick prompts** (0.15.0): a row of chips above the message box. **Save** keeps what you typed; tap a chip to put its text in the box (on a new line when the box already has text; nothing is sent). Press and hold a chip, or turn on the pencil, to edit or delete it (**Undo** brings a deleted one back). One list of up to 30, kept on the phone for every project and computer.

Above the message box a bar offers a [reload](Coding-Agent-Model-Settings#settings-per-mode) when the model runs with other settings than its Coding settings. Models on a rented computer are marked **On a rental**.

[OpenRouter](LLM-Suite-OpenRouter) models (0.11.0) are marked **OpenRouter, Free** or **Paid**. They are only used when you choose one, and your code and messages then go to OpenRouter. **Steps** shows what a task cost.

</details>

### Is this OK?

When the agent wants your OK, an **Is this OK?** sheet comes up over whatever you're looking at. Choose **Allow**, **Allow for this task** or **Don't allow**, as on the computer (see [Approvals and Safety](Coding-Agent-Approvals-and-Safety)).

- It shows what the agent wants to do, any risks and its reason. The first line of the real command (or file) is under it, with how many more lines there are (since 0.14.0); **Show details** shows all of it.
- A question that is asked every time has no **Allow for this task** (since 0.23.2, needs RulZ Coding Agent 0.31.2).
- The back button or a swipe doesn't refuse by accident: the question stays open, here and on the computer, until someone answers it (the back button puts the app in the background instead).
- The buttons are dimmed for a moment when a question comes up, as on the computer (since 0.12.0). So a tap meant for something else, or a double tap that would answer the next question, can't approve anything.

### The ⋮ menu

Run or share your app, undo the last task, reverse engineering and more.

<details>
<summary>More details</summary>

- **Run my app** (or **Stop my app**)
- **Share my app**: package the project into one file on the computer ([Run and Share](Coding-Agent-Run-and-Share#share-my-app))
- **Check my app** (since phone app 0.17.0): the computer tries your app out and lists what is broken, without changing any file ([Check my app](Coding-Agent-Run-and-Share#check-my-app)). When it finds problems, **Fix these** starts a task that fixes them.
- **Undo last task**
- **Reverse engineering** (also on a card on a new project's first screen): the same **Start**, **Practice** and **Done** tabs as [on the computer](Coding-Agent-Extra-Tools-MCP#reverse-engineering-tasks). Type the target's path on the computer, or browse its folders. **Record for training in RulZ LLM Suite** is on by default.

  Since phone app 0.9.0, **Practice** also has the kit folder, family tiles, **Start next task**, [batch runs](Coding-Agent-Extra-Tools-MCP#practice-tasks-and-batch-runs) with live progress and Stop, and the scoreboard. A batch run keeps going on the computer when the phone disconnects. Since 0.13.0 practice tasks and batch runs have a **Skills** switch, off by default (see [Skills](Coding-Agent-Extra-Tools-MCP#skills)).
- **Coding practice** (since phone app 0.22.0): the computer's [Coding practice](Coding-Agent-Coding-Practice#on-the-phone) scoreboard and runs, read only. Runs are started and stopped on the computer.
- **History**: the project's latest 60 tasks, with **Go back to before this**
- **Notes**: [Things to always remember](Coding-Agent-Notes-and-Instructions) for this project. Since 0.28.4 the back button asks before it drops notes you did not save
- **Settings**

</details>

### Share into the agent

*Since 0.20.0.* Send text, links, text files, PDFs and pictures to the agent from Android's share menu. Shared text is never sent by itself.

<details>
<summary>More details</summary>

RulZ Agent is in Android's share menu for text, links, a text file (since 0.24.1, the first 100,000 characters), PDFs and pictures (since 0.26.0). Shared text goes on a new line in the open project's message box and is not sent until you press the arrow.

Shared PDFs and pictures are attached like ones from the paperclip, with the same limits, once no task is running. For several files at once, Android also offers the app for other kinds; those are left out, and the app says which. If no computer is added or connected, or no project is open, a strip says what the shared item is waiting for, with an X to drop it.

</details>

## Notifications

The phone can tell you when a task is finished or when the agent is waiting for your answer.

**Leave the app with the Home button.** Swiping it out of the recent apps list ends the background connection, and notifications stop until you open the app again.

<details>
<summary>More details</summary>

Under **Settings → Notifications**:

- **When a task is finished**, with the agent's last words. Since 0.27.0 also when a [queue](Coding-Agent-Projects-and-Tasks#the-queue) is finished or pauses because of a problem, and when a practice batch ends: one notification, with the reason or the score. There is none when you paused or stopped it yourself. The tasks of a batch don't notify one by one; queued tasks do.
- **When I'm waiting for you**: a permission request, a question or a pause. It disappears once it's answered, on the phone or on the computer.
- **Remind me again** (0.27.0, on by default): a waiting notification you don't react to sounds again after 5 and 15 minutes, then stays quiet. Answering it, tapping it or swiping it away ends the reminders. While that computer is open in the app nothing sounds; leave without answering and a reminder you missed sounds once.

Tap a notification to go to the project. Notifications only come while the app isn't on screen.

To get them while you use other apps, turn on **Stay connected in the background**. Android then shows a small ongoing notification that says what the agent is doing (working, waiting for your OK, a question, paused), and while a task runs the phone stays awake so messages arrive right away.

If notifications stop after the phone has been locked a while, use **Battery settings** to let the app run without battery limits. Settings also says when Android has turned notifications off for the app (**Open notification settings**), has **Send a test notification**, and shows the last notification sent.

**Answer from the notification** (0.18.0): while **Stay connected in the background** is on, the waiting notification has buttons, so you can answer without opening the app. Without it, tapping the notification opens the app as before.

- **Permission request**: shows what the agent wants to do and the first line of the command or file (up to 200 characters). **Allow** gives permission for this one action only; allowing the whole task stays in the app.

  On Android 12 and later, Allow asks you to unlock first when the phone is locked, and a tap within one second of the notification appearing (or sounding again) is ignored, so a stray tap can't allow by accident.

  Allow opens the app on the request instead when the phone runs Android 7 to 11, when the request has a risk warning, or when the command is not one short line of plain characters (English letters, digits, punctuation and single spaces), so Allow only acts on a command you can see in full.
- **Question**: **Reply** opens a text box in the notification; an empty reply sends nothing.
- **Pause**: **Keep going** or **Stop**. Since 0.27.0, a tap on **Keep going** within one second of the notification appearing (or sounding again) is ignored too.
- **Reply** and **Keep going** also ask you to unlock first (Android 12 and later; on Android 7 to 11 they open the app). **Don't allow** and **Stop** are one tap on every version.
- On the lock screen, the buttons and the command only show when your lock screen shows notification content. When it hides sensitive content, you see only the title and unlock first.
- After a press the notification says "Sending your answer…" and goes away once the computer has it. If it can't be answered from there (not connected, already answered, or Android closed the app), it says why; tap it to open the app. When the connection dropped before the computer confirmed it, it says **Answer sent, not confirmed**, and once connected again it goes away or asks you again (since 0.24.6).

**Progress and Stop** (0.28.0): while a task runs, the chat's status line and the ongoing notification show how long it has been running and how many steps it took. The notification also shows a bar when the agent keeps a checklist, and a **Stop** button.

- Stop is one tap, without unlocking the phone, as long as your lock screen shows notification content.
- A tap within one second of the button appearing, or moving to another task, is ignored. An old button never stops a newer task.
- In a [queue](Coding-Agent-Projects-and-Tasks#the-queue), Stop ends the task and pauses the queue. During a practice batch there is no Stop, because it would only skip one try: stop the batch in the app.
- The notification says "Stopping…" until the task has ended, or why it couldn't be stopped.

**Reply to a finished task** (0.28.0): while **Stay connected in the background** is on, a finished task's notification has **Reply**. What you type starts the next task in the same project on the same computer.

- On Android 12 and later it asks you to unlock the phone first. On Android 7 to 11 it opens the app instead.
- When something else is running there, your request goes into the queue, and the notification says whether it runs by itself or waits until you start the queue.
- When another project is open on the computer by then, nothing starts.
- If it can't be sent, the notification says why and keeps what you typed until you swipe it away. The lock screen never shows your text.
- If the connection drops while sending, it says **Not sure it arrived**: open the app to check. A request is never sent twice.

</details>

### Widget and Quick Settings tile

*Since 0.20.0.* See what the agent is doing from the home screen or the pull-down panel. They stay current only while **Stay connected in the background** is on.

<details>
<summary>More details</summary>

Add the RulZ Agent widget to the home screen, or the RulZ Agent tile to the pull-down panel (edit the tiles with the pencil). Both show what the agent is doing (working, waiting for you, paused, idle, not connected) and the project; tap to open the app.

They stay current only while **Stay connected in the background** is on; otherwise they say "Open the app to connect". When Android closed the app by itself that can take up to about half an hour (since 0.24.1; before, they stayed as they were). On Android 7 to 9 the tile shows the state only, without the project.

</details>

## Model and settings

Switch models and change the agent's settings on the computer from the phone.

<details>
<summary>More details</summary>

Tap the model under the project name to pick another one (not while a task runs). Models marked **Ready** are already loaded and start right away; the sheet also has a shortcut to Model settings.

**Settings** has three parts:

- **On *your computer***: these change RulZ Coding Agent on the computer too. **AI model**, with **Model settings** underneath: [How it writes and How it loads](Coding-Agent-Model-Settings), the same as on the computer except **Expert offload (MoE)**, which is only on the computer. Also **Keep thinking open after the answer**, **When should I ask you first?**, **Instructions for every project**, **Extra tools**, and under **Show details** the folder new projects go in, **Most steps per task** and **Time limit for one command**.
- **Notifications**: see above.
- **This phone**: the **Look** (Dark, Light or Same as phone), **This phone's name** (shown on the computer while it is connected), **Switch computer**, **Forget this computer** and **Tell me about new versions** (since 0.25.0).

</details>

## Only on the computer

The phone can't change phone access, the RulZ LLM Suite address or its API key (the phone never receives the API key, and the computer doesn't send the pairing code back after pairing), and it can't open dialogs, the browser or Explorer on the computer. A few things are also only in the computer's window:

- The **Checks** list of [saved checks](Coding-Agent-Run-and-Share#saved-checks) (run, run all, delete). The phone only shows the notice after a task, such as "3 of 4 saved checks still work.", with **Fix these** and **This changed on purpose**.
- **[Save to GitHub](Coding-Agent-Run-and-Share#save-to-github)**: the phone can't start a save or see its dialog.
- Starting or stopping a [Coding practice](Coding-Agent-Coding-Practice) run (the phone only shows the scoreboard and runs).
- **Expert offload (MoE)** in Model settings.
- **Record tasks for reverse-engineering training**.

## Features and versions

Most of the app works with RulZ Coding Agent 0.6.0 or later; this table says which features need newer versions.

<details>
<summary>More details</summary>

| Feature | Needs on the computer |
| --- | --- |
| Model settings | RulZ Coding Agent 0.8.0; GPU split, draft tuning and the memory estimate also need RulZ LLM Suite 0.3.7 |
| **Fill GPU n first** in the GPU split (phone app 0.24.0) | RulZ Coding Agent 0.8.0 and RulZ LLM Suite 0.83.0 |
| Choosing the draft model | RulZ Coding Agent 0.9.2 and RulZ LLM Suite 0.3.9 |
| Thinking box and Drafts | RulZ Coding Agent 0.10.0 |
| Keep thinking open after the answer | RulZ Coding Agent 0.11.0 |
| Reverse engineering | RulZ Coding Agent 0.18.0 and RulZ LLM Suite 0.15.0 |
| The agent's Plan (phone app 0.7.0) | RulZ Coding Agent 0.20.0 |
| Practice kit folder, tiles, batch runs and scoreboard (phone app 0.9.0) | RulZ Coding Agent 0.22.0; changing the kit folder also needs RulZ LLM Suite 0.27.0 |
| PDFs from the phone, settings per mode, reload bar, rentals, practice per model (phone app 0.10.0) | RulZ Coding Agent 0.23.0; the mode settings also need RulZ LLM Suite 0.35.0 |
| OpenRouter models and the cost of a task (phone app 0.11.0) | RulZ Coding Agent 0.24.0 and RulZ LLM Suite 0.36.0 |
| Skills switch for practice and batch runs (phone app 0.13.0) | RulZ Coding Agent 0.26.0 and RulZ LLM Suite 0.44.0 |
| Notes while a task runs (phone app 0.15.0) | RulZ Coding Agent 0.11.0 |
| Delete, Run again and Edit on messages (phone app 0.15.0) | RulZ Coding Agent 0.12.0 |
| **Check my app** with **Fix these** (phone app 0.17.0) | RulZ Coding Agent 0.28.0 |
| Saved-checks notice with **Fix these** and **This changed on purpose** (phone app 0.17.0) | RulZ Coding Agent 0.28.0 |
| **Get help from another model** on the stuck card (phone app 0.19.0) | RulZ Coding Agent 0.29.0 |
| **Queue** bar and sheet (phone app 0.19.0) | RulZ Coding Agent 0.29.0 |
| Picture chips (phone app 0.19.0) | RulZ Coding Agent 0.29.0 |
| Sending pictures, and **See my app** (phone app 0.26.0) | RulZ Coding Agent 0.37.0 |
| A notification when a queue ends (phone app 0.27.0) | RulZ Coding Agent 0.29.0 |
| A notification when a practice batch ends (phone app 0.27.0) | RulZ Coding Agent 0.22.0 |
| A reply that goes into the queue when the computer is busy (phone app 0.28.0) | RulZ Coding Agent 0.29.0 |
| Less data when connecting to a long project; the output of an older step is fetched when you open it (phone app 0.28.3) | RulZ Coding Agent 0.42.6 |
| **Browse** tab (phone app 0.21.0) | RulZ Coding Agent 0.30.0 |
| **Coding practice** sheet, read only (phone app 0.22.0) | RulZ Coding Agent 0.31.0 |
| No **Allow for this task** on questions that are asked every time (phone app 0.23.2) | RulZ Coding Agent 0.31.2 |

What changed in each version of the phone app is listed under [What's new](Coding-Agent#whats-new), in the rows marked *Android*.

</details>
