# Writer for Android

**RulZ Writer for Android** lets you work in RulZ LLM Suite's [Writing mode](LLM-Suite-Writing-Mode) from your phone: open a project, read and edit scenes, let the AI continue, rewrite or draft, keep your story bible and tracked state, run consistency checks and interview your characters. Since 0.2.0 it also plays [Adventure mode](LLM-Suite-Adventure-Mode) stories. The AI and your files stay on the computer; the phone is the screen.

The phone reaches the computer over [Tailscale](https://tailscale.com), so it works from anywhere without opening anything to the internet.

## What you need

- An Android phone with Android 7.0 or later and an up-to-date **Android System WebView** (version 111 or later; the Play Store updates it).
- RulZ LLM Suite **0.26.0** or later on the computer, running (its window may be in the tray). Adventures need **0.28.0** or later; with an older version the Adventures screen says the computer needs an update. **Guided** needs **0.52.0** or later, and **0.61.0** or later for all of it.
- Tailscale on the computer and on the phone, signed in to the same account.

## Install the app

1. Open the RulZ AI Tools Suite launcher on the computer (1.19.0 or later). On the home page press **Writer for Android**, or open the RulZ LLM Suite page: its **Phone app** card shows the QR code.
2. Scan the code with the phone's camera and open the link. It downloads the APK.
3. Open the APK to install it. Android asks you to allow installing apps from that source the first time.

The APKs are also on the suite's [Releases](https://github.com/speedyrulz/RulZ-AI-Tools-Suite/releases) page as `RulZ-Writer-<version>.apk`, in releases tagged `writer-android-v<version>`. The app doesn't update itself; install the newest APK the same way.

## Pair with the computer

1. In RulZ LLM Suite open **Settings → Phone access** and turn on **Let my phone connect**. The first time, Windows may ask whether RulZ LLM Suite may use your networks: allow it.
2. Settings shows a QR code with the computer's Tailscale address, the port (7421 by default) and a pairing code (the eye button shows it).
3. Scan the QR code with the phone's camera and tap the link. The app opens, saves the computer and connects.

No camera? In the app tap **Add computer**, then **No camera? Type it in instead**, and paste the pairing link or type the address, port and pairing code.

The computer listens only on its Tailscale address, and every phone must show the pairing code. After 10 wrong codes from one address the computer stops listening to it for 10 minutes. **New pairing code** in Settings signs out every paired phone; **Disconnect** drops one. The app keeps the computer's address and code in its private storage, left out of Android backups.

## What you can do

With a model marked **Rental** or **OpenRouter**, your text is sent to that rented computer or to OpenRouter.

| Area | What you can do |
| --- | --- |
| **Projects and writing** | Open or start a project and write in its scenes, with undo, earlier versions and a focus mode. |
| **AI help** | Continue, draft, rewrite or summarize; you see a result before you accept it. |
| **Story bible and checks** | Keep the bible and tracked state, check scenes or a whole chapter, and interview characters. |
| **Adventures** | Play [Adventure mode](LLM-Suite-Adventure-Mode) stories on your computer's model. |
| **Notes, search and goals** | Quick notes from any app, search and replace over the project, and a daily word goal. |
| **Offline** | Read and write with the computer off. See [Working offline](#working-offline). |
| **Models and settings** | See which model writes and where it runs, and set notifications and the look of the app. |

<details><summary>Projects and writing: the details</summary>

- **Projects**: the projects in the computer's Writing folder; open one or start a new one. The phone can only open projects in that folder.
- **Write**: pick a scene and write. Your text is saved on the computer about a second after you stop typing, with the same safety rules as the desktop: a save on top of a file that changed on the computer is a conflict, and you choose which text to keep (the replaced text is kept in the file's history). Text that couldn't be saved yet stays on the phone and is offered back later.
- **Undo, redo and earlier versions** (0.16.0): Undo and Redo in the scene and Bible editors (100 steps; an accepted AI result or a restore is one step). **Earlier versions** lists the versions the computer kept of a scene; read one, compare it with your text, and restore it after a confirm. The text it replaces is kept in the history too, and Undo brings it back.
- **Focus mode** (0.16.0): the button on the Write tab hides everything but the text; the back button leaves it.
- **Read aloud** (0.17.0): the speaker button on the Write tab reads the scene, or the selected text, with the phone's text-to-speech voice. The speed and **Stop** are in the bar at the bottom. Since 0.24.0 you can pause and skip by paragraph, it goes on while you use the other pages of the project, and the screen stays on.

  Leaving the app, locking the phone, a call or pulling out the headphones pauses it. **Listen** on a chapter in **Chapters and scenes** reads its scenes in order, also offline; scenes whose text can't be read are skipped and named. The phone needs a voice installed (Android settings, Text-to-speech).
- **Story bible while writing** (0.21.0): the bookmark button beside the scene title lists who and what is in the scene, with each entry's text and the facts true at that point. Find any other entry by name. It only reads, and it works without the computer too.
- **Continue where you left off** (0.21.0): **Continue** on the Projects page opens your last scene. Each scene comes back at the same scroll position, and at the same cursor if you had tapped or typed there, unless the text around it changed. The phone keeps the place in up to 200 scenes.
- **Export** (0.21.0): the button in **Chapters and scenes** makes the whole story or one chapter as a Markdown or plain text file and opens Android's share sheet. It uses text your computer doesn't have yet, and works without the computer from the phone's copy. Before anything is shared it lists what you should know: scenes changed on both sides (the phone's text is used), from an older copy, not written yet, or missing.
- **Chapters and scenes**: status, rename, reorder, add, delete (to the project's trash on the computer) and restore, scene beats. Since 0.23.0 it opens at the scene you are writing, finds scenes by text or status (also offline), and **Move to chapter** puts a scene at the end of another chapter; in a Guided story it warns you first.

</details>

<details><summary>AI help: the details</summary>

- **AI actions**: Continue, Draft scene, Dialogue, Expand, Condense and the Rewrite variants, with a note and 1 to 4 alternatives. They run on the computer, so a result is kept while the phone sleeps. You see the change before you accept it, and a result written for text that has changed since is refused.
- **Keep only the good parts** (0.22.0): tick the paragraphs or changes you want from an AI result, or edit the new text first, then accept it as one Undo step. What you typed stays on the phone until you accept or reject the result; if the computer forgets the result first, you find it under **Your kept text**. Stopping a job keeps the alternatives that were already written.
- **Retry and saved instructions** (0.22.0): run a finished, stopped or failed job again with a changed note; the old result stays until you accept or reject it, and if the scene changed since, you choose the passage again. Keep notes you use often as **Saved instructions** and add one with a tap.
- **Summaries and outline proposals**: scene and chapter summaries, proposed chapters and scenes, accepted into the outline.
- **Guided** (0.5.0, LLM Suite 0.52.0): the guided story setup from the desktop's [Writing page](LLM-Suite-Writing-Mode#guided-stories): the checklist, the forms for each part of the story bible, and **Suggest** from the model. Leaving a project with an unsaved form asks first. Since 0.6.0 (LLM Suite 0.53.0) also the [chapter guide](LLM-Suite-Writing-Mode#chapter-guide): story size, chapter and scene proposals to accept one by one, **Plan all remaining**, **Ready to write** and **Story check**.

  Since 0.7.0 (LLM Suite 0.54.0) also [scene-by-scene writing](LLM-Suite-Writing-Mode#writing-scenes): questions, the scene plan, the scene streaming in, review, **Approve**, versions, and **Saved for continuity** with **Undo** and **Edit**. Since 0.8.0 (LLM Suite 0.55.0) also [Check, Reopen, Update continuity and the writing settings](LLM-Suite-Writing-Mode#reopening-checks-and-settings), and [finishing the book](LLM-Suite-Writing-Mode#finishing-the-book): share it as Markdown or text, or save all four formats on the computer in the project's `Exports` folder.

</details>

<details><summary>Story bible and checks: the details</summary>

- **Story bible**: list, edit, create and delete entries.
- **Tracked state**: the facts recorded in a scene, ended in it, and true after it; **Update state** proposals you tick and apply; add, end and remove facts (removing asks first since 0.24.5).
- **Consistency check**: findings for a scene. **Show in the text** selects the quote; **Dismiss** hides a finding and **Bring back** shows it again.
- **Chapter check** (0.18.0): on the Check page, **Check this chapter** runs the scene check for every scene in order and keeps the findings on the phone. Scenes already checked with the same text are skipped. It goes on by itself after a restart or a lost connection, once the project is open again. It pauses when the computer is busy (**Resume** goes on), and gives one summary at the end.
- **Interview**: talk with a character, and add answers to their voice notes.

</details>

<details><summary>Adventures: the details</summary>

- **Adventures** (0.2.0): the **Adventures** button on the Projects page. Start a new adventure (your own idea or from a Writing project), tap a choice or type what you do, go back to any passage and take another path, **Try again**, **New choices**, **Edit** (text, choices, inventory, stats, facts), change the adventure's settings, and share or copy the story as Markdown.

  Passages are written on the computer, so one is kept while the phone sleeps. The phone keeps its own place in the story. Deleting an adventure or a branch is done on the computer. Since 0.24.5 a new adventure you have not started yet keeps what you typed when you leave the page, until the app closes or you use another computer, and a starter idea asks before it replaces text you typed.

  Since 0.24.0 each passage has a speaker button and shows what it changed, the map shows previews and where you are, and **Read new passages aloud** in the adventure's Settings reads the passages you start on this phone.

</details>

<details><summary>Notes, search and goals: the details</summary>

- **Quick notes** (0.17.0): share text from any app to RulZ Writer, or long-press the app icon and tap **Quick note**. A shared plain text file (UTF-8, up to 1 MB) becomes a note too (0.20.0). Pick the project and the Bible entry (an entry called Inbox by default, made when needed); the note is added at the end with the date and time.

  When the computer can't be reached the note waits on the phone, and the Projects page lists the waiting notes. A note is added exactly once. A note the computer refuses (for example because its entry was deleted) stays in the list with the reason, where you can send it to another entry or copy it.

  A note you haven't added yet, typed or shared, is there again when Android closed the app in the meantime (0.20.6); leaving the note screen gives it up. If the entry is open on the phone with unsaved typing, that typing is saved first.
- **Search and replace** (0.18.0): the search button at the top of a project searches every scene, including what you are typing now, with match case and whole word. **Replace all** first lists every change per scene; untick the scenes you want left alone. Nothing is written before you confirm.

  Scenes that changed meanwhile, are read-only, have unsaved work in the desktop app or unsent text on the phone are skipped, with the reason. The computer keeps the old text in each scene's history, and **Undo** puts back every scene that hasn't changed since. If the app closes in the middle of a replace, it doesn't carry on by itself; Undo is offered.

  Since 0.23.0 search looks through the story bible too, and works without your computer by searching the texts on this phone; it names what it could not search. Replace changes scenes only, and Replace and Undo still need your computer.
- **Writing goal** (0.17.0): a daily word goal in Settings (off, 250, 500 or 1,000 words). The Projects page shows today's words and how many days in a row you met it. Words count once the computer has saved them; an accepted AI result or a restored version doesn't count. Counted on the phone only.

</details>

<details><summary>Offline: the details</summary>

- **Working offline** (0.19.0): read and write your projects while the computer is off. See [Working offline](#working-offline).

</details>

<details><summary>Models and settings: the details</summary>

- **The model's settings** (0.3.0, LLM Suite 0.35.0): the line under the title. **Reload** loads the model again with its [Writing or Adventure settings](LLM-Suite-Loading-Models#settings-per-mode); **Keep as is** hides the offer. They are changed on the computer. A model on a [rented computer](LLM-Suite-vast-ai) is marked **Rental**: your text is sent there, and it is loaded on the computer only.
- **OpenRouter models** (0.4.0, LLM Suite 0.36.0): models ticked **Allow other apps** on the computer are marked **OpenRouter** with **Free** or **Paid**. Your text goes to [OpenRouter](LLM-Suite-OpenRouter) when you choose one.
- **Notifications** tell you when a job finishes while the app is in the background: writing jobs, and since 0.23.0 adventure passages you start on the phone and Guided chapter plans and scenes. While a job runs the phone stays awake, up to 10 minutes after a dropped connection. Guided jobs are followed only while their project is open; the result of one you left is shown when you open the project again.
- **Settings**: theme, text size and line spacing (0.16.0), writing goal (0.17.0), computers, device name, notifications, and the project's model.

</details>

## Working offline

Since 0.19.0 the phone keeps a copy of every project you open while the computer is connected. With the computer off, tap **Work offline** and open a project: you can read every scene and story bible entry and write in them.

- **Settings → Offline** turns the copies on or off, shows their size, and deletes them. Deleting the copies never deletes unsent text. **Forget this computer** and uninstalling the app do, waiting quick notes included, so let waiting texts be sent first.

<details><summary>Sending, conflicts and limits</summary>

- **What waits on the phone.** Text the computer doesn't have yet is marked **On this phone**. The Projects page shows how many texts wait; **See them** lists each one, to open, try again, copy or throw away.
- **Sending.** When the computer answers, waiting texts are sent by themselves, also for a project you have closed. The text they replace is kept in the scene's history on the computer.
- **Changed on both sides.** Nothing is sent or overwritten. The text is marked **Needs you**; open it to see both texts and choose.
- **Removed on the computer.** Your text stays on the phone. Restoring the scene from the trash sends it; for a story bible entry, **Make it again** creates the entry with your text.
- **Deleting with unsent text.** The text is sent first, so the computer's trash holds it. If it can't be sent it stays in the waiting list.
- **What needs the computer.** New projects, scenes, chapters and entries, deleting, changing the outline, the AI actions, Guided, State, Check, Interview, Adventures, **Replace all** and earlier versions.
- One scene or entry can be up to 4 MB.

</details>

## Good to know

- The phone can't start an AI job while the computer is generating (chat, a Writing action, an adventure passage or a benchmark). One model job runs at a time.
- **Write with AI**, summary, outline proposal, **Check**, **Update state** and **Interview** jobs started on the phone show only on the phone. Guided planning and scene jobs and Adventure passages show on both; suggestions in the Guided forms and lists (**Suggest**, fill, options, interview) show only where you asked for them. No job started on the phone is recorded as training data.
- Edits made on the phone show up in the desktop's Writing page, and the other way round. If both change the same file, the second save is a conflict, never an overwrite.
- Only on the computer: the Writing benchmark, recording and exporting training data, exporting an ordinary (not guided) project, deleting projects, adventures and adventure branches, emptying the trash, and the history of files other than scenes.

## Status

| Version | Highlights |
| --- | --- |
| **0.24.9** (2026-12-30) | Headings and labels are in normal letters instead of capitals. |
| **0.24.8** (2026-12-30) | With a keyboard, opening a project puts you on its back button, and going back puts you on that project in the list. Messages from the computer say **Write** tab where they spoke of the Editor, which the phone does not have. Not tried on a real phone. |
| **0.24.7** (2026-12-30) | **Fixes from an audit of the screens.** The Interview tab no longer crashes on newer phones, and clearing an interview asks first. The story bible opens in focus mode. Adventure **Settings** asks before dropping your changes, and New adventure says what Start still needs. Closing a sheet puts the focus back where you were, and screen readers hear the names of the fields and which options are chosen. Clearer wording, and green labels that are easier to read in the light theme. Not tried on a real phone. |

<details>
<summary>Versions 0.20.4 to 0.24.6</summary>

| Version | Highlights |
| --- | --- |
| **0.24.6** (2026-12-28) | **Fixes from an audit.** Text you typed in **Guided** and didn't save is kept on the phone, also when Android closes the app. Sheets ask before typed text is thrown away. Scanning the QR code again after a new address keeps your unsent texts. A long story on a slow line loads instead of being cut off. When the phone is full, the app says that your text could not be kept. |
| **0.24.5** (2026-12-28) | Fixes from an audit of the screens: the two changes above, easier to read warnings in the light theme, and names on fields and the open tab for screen readers. |
| **0.24.4** (2026-12-28) | **Speed fix from an audit.** After a **Replace all** the phone keeps the texts for **Undo the replace** in files of their own. The app's settings file, which Android writes again with every unsent change, stays at 20 KB instead of 1.9 MB after a replace in 120 scenes (calculated). Undo works as before, also for a replace made with an older version. Not yet tried on a phone. |
| **0.24.3** (2026-12-28) | **Speed fixes from an audit.** With RulZ LLM Suite 0.108.3 each save of a scene brings back 0.3 KB instead of 61 KB, in a story of 120 scenes and 100 story bible entries, and copies for [Working offline](#working-offline) that are still right are not downloaded again: 0.3 MB instead of 4.5 MB in 2.5 hours, before compression. The **story bible** lookup opens faster. While you type, the phone writes to its storage less often; if the app crashes, the last 15 seconds of the cursor's place can be lost, never text. (Measured on a Linux server.) Not yet tried on a phone. |
| **0.24.0** (2026-12-24) | **Listen, and play better.** Hear a **whole chapter**, with pause, skip and speed; leaving the app pauses the reading instead of ending it, and the screen stays on. **Adventures**: a speaker on each passage, new passages read aloud if you turn it on, what changed in each passage (such as "Health 10 → 8"), and a map with previews, **You are here** and **The end**. An adventure opens at the start of its latest passage. Not yet tried on a phone. |
| **0.23.0** (2026-12-24) | **Find it, and know when it is done.** Search works without the computer and looks through the **story bible** too. Notifications also cover **adventure passages** you start on the phone and **Guided** chapter plans and scenes, and a dropped connection no longer keeps the phone awake for more than 10 minutes. **Chapters and scenes** opens at your scene, finds scenes by text or status, and can move a scene to another chapter. **Replace all** and **Undo** wait until the computer has opened the project. Not yet tried on a phone. |
| **0.22.0** (2026-12-24) | **Take only what you like.** Tick the parts of an AI result you want, or edit it before you accept it. **Retry** with a changed note, and keep the notes you use often as **Saved instructions**. Fix: when you stopped a job, the alternatives it had finished were hidden; now you can still use them. Not yet tried on a phone. |
| **0.21.0** (2026-12-24) | **At hand while you write.** Look up the **story bible** without leaving the scene, **Continue** where you left off (scene, scroll position and cursor), and **Export** the whole story or a chapter as a file, also without the computer. Fixes: **Export** in Adventures and **Share** in Guided open Android's share sheet instead of only copying the text; and **Continue** in a scene you had not tapped yet writes at the end, not at the very start. Not yet tried on a phone. |
| **0.20.6** (2026-12-23) | **Fixes from an audit.** Quick notes: a note you haven't added yet is there again after Android closed the app, and **Forget this computer** counts waiting notes. Guided: saving the Writing style no longer puts an old point of view back, **Let the AI suggest one** gets an ending from the AI, and suggestions you closed can be opened again with **Show the suggestions**. The writing streak counts past 60 days. The outline gives back what you typed when the computer can't be reached. Adventures: the map stays on the screen in long stories, and a failed job is told also after you left. Pairing: an address that can't work is refused, and a link can't bring a second, hidden address. When the phone's Android System WebView is too old for the app, it says so instead of staying black. Keeping a quick note was tried on an Android 11 emulator; nothing yet on a phone. |
| **0.20.5** (2026-12-23) | **Less memory, from an audit.** Undo in a long scene, comparing two versions, a search with many matches and the **Replace all** preview, a long scene while the AI writes it, a large shared file that waits to be sent, and the start of an offline copy each take a good part less of the phone's memory. Nothing looks or works differently. |
| **0.20.4** (2026-12-23) | **The app is no longer a debuggable build**, so Android can compile it ahead of time, which can make it start faster. It installs over the version you have. |

</details>

0.3.0 was also run in a browser window against LLM Suite with a stand-in model. None has been tried with a real phone, computer and model together.

<details><summary>Earlier versions</summary>

| Version | Highlights |
| --- | --- |
| **0.20.3** (2026-12-23) | **Faster on the phone, from a speed audit.** The **State** and **Check** pages and a guided scene being drafted stay smooth while the AI writes, also with many facts, findings or a long scene. The first search of a project and the **Replace all** preview wait less for the computer, and a preview with thousands of matches is worked out several times faster. The app no longer copies what it stores on the phone, unsent text included, to Android's system log. |
| **0.20.2** (2026-12-23) | **Less repeated work, from an audit.** A saved scene is no longer downloaded again after every save, and a first copy of a project that was cut off goes on where it was instead of starting over. Typing no longer slows down after **Compare** in Earlier versions, in the review step of a guided scene with findings, or in the fields over a long outline or a long list of search results. A search with very many matches is faster. After **Undo** of a replace, the texts kept for it are removed from the phone. The undo steps of a very long text are limited in size. Not yet tried on a phone. |
| **0.20.1** (2026-12-22) | **Shared code brought up to date with LLM Suite 0.95.2.** Nothing changes in the app itself. |
| **0.20.0** (2026-12-22) | **Fixes from an audit.** Guided: the app no longer crashes when every scene of a story is approved, so the book can be saved or shared; the **Ending** field keeps its spaces and line breaks; a new interview starts with empty answers; a job the computer lost (LLM Suite was restarted) no longer blocks the buttons; saving after a change on another screen no longer puts old story settings, titles or fields back; what you typed in the plan and act sheets is kept when the computer refuses or the connection drops. Write: a save the computer refuses is tried again by itself, as the banner says; **Write with AI** no longer works on the wrong passage when the scene changed on the computer. Interview: no answer is lost, added twice or added without its question. Adventures: a typed action comes back when its job fails, and an already read passage is not announced as new. Phone: a shared text file becomes a quick note, the status bar icons follow the app's look (Android 15 or later), and **Read aloud** works again after the phone updated its voice. The Android parts have not been tried on a phone. |
| **0.19.1** (2026-12-15) | **Projects are closed on the computer when the phone no longer needs them**, also after you leave a project before it has finished opening, and after a waiting text or quick note was sent to another project. A text waiting in a project you leave before the computer has opened it is sent right away. Works best with LLM Suite 0.67.2 or newer. Not yet tried on a phone. |
| **0.19.0** (2026-12-15) | **Read and write while the computer is off.** Opened projects are kept on the phone; what you write is sent by itself when the computer answers, and never over something that changed there. A list of waiting texts, and **Settings → Offline**. Tried in a browser window against LLM Suite's own project and phone code, not yet on a phone. |
| **0.18.0** (2026-12-15) | **Search and replace** across the project, with a list of every change before anything is written and Undo afterwards. **Check this chapter** runs the scene check over a whole chapter. Not yet tried on a phone. |
| **0.17.0** (2026-12-14) | **Read aloud** with the phone's voice. **Quick notes** from the Share menu or the app icon into a Bible entry, waiting on the phone while the computer is away and added exactly once. A daily **writing goal** with a streak. Not yet tried on a phone. |
| **0.16.0** (2026-12-14) | **Undo and redo** in the scene and Bible editors. **Earlier versions** of a scene: read, compare and restore. **Text size** and **line spacing** in Settings, and a **focus mode** for writing. Saving is safer when the connection drops in the middle of a save: text the computer may or may not have received is sent again and, if the computer kept something else, you get the usual choice instead of a silent overwrite; text you undid or that was put back after a failed Accept is kept on the phone until the computer has it. Not yet tried on a phone. |
| **0.15.0** (2026-12-13) | **Lock screen:** when the phone hides sensitive notification content, RulZ Writer's notifications show only "RulZ Writer is connected", "A writing job ended" or "RulZ Writer needs you", without story, project or computer names. The phone keeps the 50 most recently used character interviews. Updated to Capacitor 8.7.1. |
| **0.14.0** (2026-12-13) | **Fixes from an audit.** The connection check no longer makes the computer re-read every project every 10 seconds. Unsaved text that can't be kept or sent stays open with a message instead of being dropped. Guided writing no longer lets an older answer overwrite a newer story, plan or scene change, and finished jobs no longer show as running again. Adventures: the passage map opens much faster on large adventures (1,000 passages: 43 ms to under 1 ms), and a passage changed elsewhere shows a conflict with **Copy my passage text** instead of being overwritten. A crash on one screen shows **Reload** instead of a blank app. Pairing links accept IPv6 addresses and refuse bad hosts. |
| **0.13.0** (2026-12-12) | **Guided** tab: a **Models** section in the story overview to choose the story's Planning model and Writing model, as in LLM Suite 0.61.0. It shows only when the computer runs LLM Suite 0.61.0 or newer. |
| **0.12.0** (2026-12-11) | **Guided** tab: what happens in each act may be up to 4,000 characters (was 2,000), as in LLM Suite 0.60.0. Writer 0.11.0 shows no act guide when an act is longer than 2,000 characters. |
| **0.11.0** (2026-12-11) | **Guided** tab: **Canon rules** and **Act guide** (suggest, edit and accept acts; chapters per act split by the model or set by you; chapters grouped by act, with **Act…** in a chapter's menu; Plan chapters inside the acts), with LLM Suite 0.59.0 or later. With an older computer neither is shown and the app says to update the computer. |
| **0.10.0** (2026-12-11) | **Guided** tab: scene ranges per chapter (From / To in story size, **Scenes per chapter…** in a chapter's menu, Plan scenes starting at the chapter's range), with LLM Suite 0.58.0 or later; with an older computer the single number stays and the app says to update the computer. |
| **0.9.0** (2026-12-11) | **Guided** tab: stories of up to 100 chapters (was 40), with LLM Suite 0.57.0 or later. An older computer still refuses more than 40. |
| **0.8.0** (2026-12-11) | **Guided** tab: **Check** before approving, **Reopen**, **Update continuity** with **Undo** for replaced values, the story's writing settings, and **The story is finished** with sharing the book or saving it on the computer. With a computer on LLM Suite 0.54.0 these ask you to update it; the rest still works. Needs LLM Suite 0.55.0; installs over 0.7.0. Not yet tried on a real phone. |
| **0.7.0** (2026-12-10) | **Guided** tab: write scene by scene (questions, scene plan, the scene streaming in, review, **Approve**, versions, **Saved for continuity** with **Undo** and **Edit**, next scene). With a computer on LLM Suite 0.53.0 the scene steps ask you to update it; the rest still works. Needs LLM Suite 0.54.0; installs over 0.6.0. Not yet tried on a real phone. |
| **0.6.0** (2026-12-10) | **Guided** tab: the chapter guide (story size, chapter and scene proposals, **Plan all remaining**, **Ready to write**, **Story check**). With a computer on LLM Suite 0.52.0 the chapter guide asks you to update it; the rest still works. Needs LLM Suite 0.53.0; installs over 0.5.0. Not yet tried on a real phone. |
| **0.5.0** (2026-12-10) | **Guided** tab: set up a guided story's bible with forms and suggestions from the model. Needs LLM Suite 0.52.0; installs over 0.4.0. Not yet tried on a real phone. |
| **0.4.0** (2026-11-25) | [OpenRouter](LLM-Suite-OpenRouter) models that are allowed for other apps can be chosen and are marked. Needs LLM Suite 0.36.0 for them; installs over 0.3.0. |
| **0.3.0** (2026-11-25) | A line under the title names the model and which of its Writing or Adventure settings apply, with **Reload** when it is loaded with others. Models on a rented computer are marked. Needs LLM Suite 0.35.0; installs over 0.2.0. |
| **0.2.0** (2026-11-22) | **Adventures**: play LLM Suite 0.28.0's [Adventure mode](LLM-Suite-Adventure-Mode) from the phone (everything but deleting). Installs over 0.1.0. |
| **0.1.0** (2026-11-22) | The first version: projects, scenes, story bible, AI actions, summaries, checks, tracked state and interviews. |

</details>
