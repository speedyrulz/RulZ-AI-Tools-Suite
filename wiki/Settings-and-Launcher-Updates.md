# Settings and Launcher Updates

Open Settings with the gear button in the top bar. Most people never need to change anything here.

## Settings

| Setting | What it does | Default |
| --- | --- | --- |
| Appearance | Dark or light. Also switchable with the sun/moon button in the top bar | Chosen on first launch (dark) |
| Default install folder | Each app gets its own folder inside it. You can still pick another place when installing | `%LOCALAPPDATA%\Programs\RulZ AI Tools` |
| Check for updates when the launcher starts | Checks for a newer launcher and newer app versions at startup | On |
| Close the launcher when an app is opened | Closes the launcher after **Launch** starts an app. With the tray on it is called **Hide the launcher when an app is opened** and hides the window instead | Off |
| Keep the launcher in the tray | Closing the window keeps the launcher running next to the clock (about 200 MB of memory) | Off |
| Warn about idle rentals | Works while the tray is on. The launcher checks vast.ai every 5 minutes and shows a Windows notification when a rented GPU was under 5% for 30 minutes. It never destroys anything. See [Rentals](#rentals) | On |
| Warn about money on vast.ai | Works while the tray is on. A Windows notification when your vast.ai credit lasts less than 2 hours, and when a rental is still billed after its job ended. It only reads your account. See [Money warnings](#money-warnings) | As **Warn about idle rentals**, until you change it |
| Keep this PC awake while an app is working | Windows does not go to sleep by itself while an app reports a job; the screen can still turn off, and closing the lid or choosing Sleep still works. Needs the launcher open or in the tray. For RulZ AI Trainer, Music Trainer, LLM Trainer, Trainer Optimizer, Model Library, Huggingface Manager and Image Crawler. Runs on vast.ai, waiting queues and a run picked up again after the app restarted do not count; a paused Image Crawler search does. If an app stops answering during a job, the PC is kept awake for up to 10 more minutes | On |
| Notify me when a job ends | A Windows notification and a line in the list behind the bell when a job ends in one of seven apps, with a switch for each app. **Send a test notification** shows whether Windows lets them through. See [Job notifications](#job-notifications) | On |
| Start with Windows | Shown while the tray is on. Starts the launcher in the tray when you sign in, without a window, so the quick-launch shortcut works right away | Off |
| Quick-launch shortcut | A key combination that opens a small search box over any program, to start an app | None |
| Workflows | Shows the **Workflows** button in the top bar, which opens the Workflows window. Off: only the button is hidden, a workflow that runs goes on. See [Workflows](Workflows) | On |
| Get the latest READMEs and screenshots from GitHub | Downloads READMEs, README pictures, screenshots and icons that changed on GitHub and keeps them, so they are current without a launcher update. Off: shows the copies that came with the launcher | On |
| Launch history | **Clear launch history** empties the record behind **Recently used** on the home page (see [Browsing](Installing-and-Updating-Apps#browsing)). Your own order is not changed. The button is grey while there is nothing to clear | Empty |
| GitHub token | Optional. Raises the limit for asking GitHub from 60 to 5,000 times an hour. Kept encrypted on this PC | None |
| Keys | The Hugging Face token, the vast.ai API key and the Civitai token, for the apps that use them. They are saved as plain text files, and removing one here removes it for the other tools too. A key set as an environment variable wins | None |

<details>
<summary>More about the tray, the shortcut, the GitHub token and the keys</summary>

- **Tray:** Closing the window keeps the launcher running next to the clock. Its menu has **Recently used** and **My apps** (the same apps as the taskbar jump list), **Open launcher**, **Check for updates** and **Quit**; clicking the icon opens the launcher. The tooltip says how many updates there are, and while the launcher sits there it looks for them every 6 hours (when the update check at start is on). **Quit** asks first while an app is installing, and while settings are restored or leftovers are cleaned up. Uses about 200 MB of memory.
- **Quick-launch shortcut:** Click the field and press a key combination with Ctrl, Alt or the Windows key (Ctrl+Alt+Space is suggested); **Clear** removes it. The combination opens a search box over any program: type, press Enter to start the highlighted app (the top one unless you move with the arrow keys), Esc closes it.

  Only installed apps are listed; empty, it shows the ones you used last. An app that needs setup or repair opens its page in the launcher instead. If another program already uses the combination, Settings says so and keeps the old one.
- **GitHub token:** Optional. Without a token the launcher can ask GitHub 60 times an hour, and that allowance is shared by everything on your internet connection; with one, 5,000. Paste a token and press **Save**: the launcher checks it with GitHub first, then keeps it encrypted on this PC.

  It is sent only to GitHub's API, never with downloads. **Check** shows whose token it is and how many requests are left this hour (without a token, how many of the 60 are left); **Remove** deletes it, after asking. **Create a token on GitHub** opens GitHub's page for a new fine-grained token: read-only access to public repositories is enough, with no other permissions.

  If GitHub stops accepting the token (it expired or was revoked), the launcher carries on without it and Settings says so.
- **Keys:** The Hugging Face token, the vast.ai API key and the Civitai token, for the apps that use them. Each shows where it comes from; **Save** stores a new one and **Remove** deletes the saved one after asking. They are saved as plain text files in your user profile, the same ones `hf auth login`, the vastai CLI and RulZ AI Trainer use, so removing one here removes it for them too.

  A key set as an environment variable wins and can't be removed here. Keys are never shown again and are not checked online. The Training Captioner doesn't use the Hugging Face token from here, because it sends its token to the rented machine: type one there if you need it.

  RulZ Model Quantization Optimizer uses all three on your PC, but sends a Hugging Face or Civitai token to a rented machine only from its own `.env` file.

</details>

Below the switches come the **GitHub** token and the **Keys** (both in the table above), then **Tools on this PC**, which
shows whether Python, Git, FFmpeg, an NVIDIA GPU and .NET Framework are found,
with an **Install** button for a missing one winget can install (see [Prerequisites](Prerequisites)). The last line shows
the launcher's version and the folder its data is kept in.

<details>
<summary>Where settings and downloaded READMEs are kept</summary>

Settings and the list of installed apps are stored in `%APPDATA%\RulZ AI Tools Suite`. The list
(`installed.json`) keeps a backup copy, `installed.json.bak`. If the list is ever damaged (for example by a power cut
while it was being saved), the launcher sets it aside as `installed.json.damaged` and carries on from the backup.
If another program holds the backup at that moment, the launcher says so and does not start: start it again.

The window's size, place and whether it was maximized are kept in `settings.json` there too, so the launcher opens
the way you left it.

`usage.json` there holds, for each app, when it was last started through the launcher and how many times. It is
what **Recently used** on the home page sorts by, and it never leaves this PC. **Clear launch history** empties it;
deleting the file while the launcher is closed does the same.

`github-token.json` there holds the GitHub token, encrypted with Windows' own encryption, which ties it to your
Windows account on this PC. The token is never written to `settings.json` and never shown again after it is saved. A
copy of the folder on another PC or under another account can't read it: Settings then asks for the token again.

READMEs and screenshots fetched from GitHub are kept in the `catalog-cache` folder there. The launcher checks for
changed ones at startup and when you click **Check for updates**, at most every 30 minutes, and downloads only the
files that changed. Offline it shows what it already has. A launcher update clears the folder, because the new
version brings current copies with it.

</details>

## Rentals

The cloud button in the top bar opens **Rentals**: every instance on the vast.ai account of the key under **Settings**,
**Keys**. An app that has its own vast.ai key may rent on another account, which is not shown here.

- Each instance shows its GPU, status, price per hour, running time, cost so far and GPU use. The cost is an upper
  bound: time an instance spent stopped bills only its disk, and traffic is extra.
- A stopped instance is listed too, because its disk keeps billing.
- **Labelled by** names the RulZ app whose label the instance carries. One you rented yourself on vast.ai has no such
  label.
- **Idle warning**: shown after 30 minutes with the GPU under 5%. The instance may be idle, or downloading or uploading.
  While the page is closed, the launcher only checks with the tray on (**Warn about idle rentals** or **Warn about money
  on vast.ai** in Settings).
- **Credit**, in the header: what is left on the account and about how long it lasts at the present price per hour, with
  the disks of stopped instances counted. "At most" means that vast.ai did not report every price.
- **Ignore machine** adds the machine to the ignored list the RulZ apps share, so it is not offered again.

**Destroy** asks first and handles one instance at a time. It deletes everything on the instance, and results that were
not downloaded are lost. The request is sent once and never repeated. The result is one of:

| Result | Meaning |
| --- | --- |
| Destroyed | vast.ai's complete list no longer has the instance |
| Not destroyed | Nothing was sent, or vast.ai refused. The instance is still there and still bills |
| Unclear | It could not be confirmed. Look at your instances on vast.ai |

The launcher never destroys an instance by itself.

### Money warnings

**Warn about money on vast.ai** in Settings sends two kinds of notification while the launcher stays in the tray. A click
opens **Rentals**. Nothing is stopped or destroyed.

- **Credit is running low**: less than 2 hours are left at the present price. It is sent once, and again only after there
  was enough for 3 hours, or nothing was billed.
- **Still billed**: a job on vast.ai ended, and 10 and 20 minutes later a rental of that app still runs with its GPU
  under 5%. It is also listed behind the bell. This covers jobs of RulZ AI Trainer, RulZ Music Trainer, Rulz Training
  Captioner and RulZ Model Merger.

What it can't see: rentals on another account than the one of the key in Settings, which of an app's rentals the job
used, and the cost of traffic. The app has to be open when its job ends, or the launcher does not hear of it.

## Send to

An app can hand its work to the next app, so you don't have to look up folders yourself.

| From (from version) | To (from version) | What is sent |
| --- | --- | --- |
| RulZ Image Crawler (1.15.0) | RulZ Image Preparer (0.10.0) | The kept pictures of a search |
| RulZ Image Organizer (1.12.0) | RulZ Image Preparer (0.10.0) | The selected photos, or an exported training set |
| RulZ Image Tournament (1.5.0) | RulZ Image Preparer (0.10.0) | The champion |
| RulZ Image Preparer (0.10.0) | Rulz Training Captioner (2.2.0) | The output folder |
| Rulz Training Captioner (2.2.0) | RulZ AI Trainer (4.116.0) | The dataset folder |
| RulZ AI Trainer (4.116.0) | RulZ Render (0.9.0) | One LoRA, after it was copied to ComfyUI |

1. Press **Send to ...** in the first app.
2. The launcher starts if it isn't running, and asks: it names both apps and what would be opened. Press **Open** or
   **Cancel**.
3. The second app opens, or comes forward when it is running, with what was sent.

- The launcher asks every time. Nothing is moved, copied or changed, and no training, captioning or rendering starts. The
  one copy made is the AI Trainer's normal Copy to ComfyUI, before it sends a LoRA.
- What is already open in the second app stays. The AI Trainer shows the folder at the top of its page, and nothing
  changes until you press **Use as dataset**.
- Both apps must be installed through the launcher or known to it, in the versions above. The launcher says so when the
  second app has to be updated.
- Network paths (such as `\\server\share`) and whole drives can't be sent.
- The Send to buttons appear after launcher 1.44.0 has been started once on this PC.

## Job notifications

When a long job ends in an app, the launcher shows a Windows notification and adds a line to the list behind the bell
button in the top bar. Click the notification or the line to open the app's page.

| App (from version) | What counts as a job |
| --- | --- |
| RulZ AI Trainer (4.114.0) | A training run on this PC, or on vast.ai when the Fleet follows it |
| RulZ Music Trainer (0.17.0) | A training run or a race, on this PC or on vast.ai. A race is one message |
| RulZ LLM Trainer (0.8.0) | A training run |
| Rulz Training Captioner (2.1.0) | A captioning job, on this PC or on vast.ai |
| RulZ Render (0.8.0) | The render queue running empty: one message, not one per picture |
| RulZ Model Merger (0.20.0) | A merge, a LoRA merge, an extract, a combine, a quantize, a measuring run or a check |
| RulZ Video Upscaler (0.1.0) | A render of a video or a picture |

- Jobs under a minute and jobs you stopped yourself are not reported.
- The launcher has to be running; its window can be closed while it sits in the tray. What ended while it was not running
  is in the list at the next start, without a notification when it is more than 10 minutes old.
- The list keeps the last 50 jobs of the last 7 days. **Clear** empties it.
- A message holds the app, the job's name, how it ended, how long it ran and counts. It never holds prompts, folder paths
  or error texts: open the app for those.
- A vast.ai run that was lost is told at once as failed, also when the Fleet carries it on afterwards.
- In RulZ Render, a picture still waiting for a server that is off keeps the queue from being empty, so the message waits
  too.
- The LLM Trainer's WebUI has to stay open until the run ends. The same goes for the AI Trainer and the Music Trainer,
  which watch their runs while they are open.
- The trainers' own messages to ntfy, Discord or a webhook work as before and do not need the launcher.

Nothing appears? Press **Send a test notification** in Settings. If that shows nothing either, check the notification
settings of Windows and its do not disturb mode.

## Maintenance

The stethoscope button in the top bar checks your apps for problems, shows what uses your disk, cleans up leftovers and
[backs up your settings](#settings-backup). If the Recycle Bin is off or a folder is too big for it, **Clean up** deletes
that folder for good.

<details>
<summary>More details</summary>

- **Check all apps** looks at every installed app without starting any: its files, its setup, its Python environment,
  PyTorch against your NVIDIA driver, and free space (a warning below 20 GB, a problem below 5 GB). **Repair** appears when
  setup is unfinished or the Python environment does not run. When the repair ends, that app is checked again.
- **Disk use** measures each app and the shared Hugging Face, pip and PyTorch caches. It deletes nothing.
- **Clean up** lists `.rulz-new` folders (half-unpacked updates) and the pip cache with their sizes, then sends them to the
  Recycle Bin. `.rulz-old` folders (the previous version) are only listed.

</details>

**Graphics cards**, also in the top bar, shows each NVIDIA card's memory and load, and which of the suite's GPU apps are
running.

## Settings backup

On the **Maintenance** page (stethoscope button in the top bar), **Settings backup** saves the settings of your installed
apps in one file, and puts them back on this PC or another one.

![The restore list](https://raw.githubusercontent.com/speedyrulz/RulZ-AI-Tools-Suite/main/docs/screenshots/settings-restore.png)

1. Press **Back up settings** and choose where to save the file. Not in an app's settings folder: the launcher refuses that.
2. Press **Restore…** and open the file. Apps from the backup that are missing on this PC are listed with a tick:
   **Install** installs the ticked ones, one after another (see [Installing the apps of a backup](#installing-the-apps-of-a-backup)).
   Installed apps must be closed. Some must have been started once, so that their settings exist: the list says which and
   has **Start it** for them. Close the app again, then choose **Check again**.
3. Look through the list. Ordinary settings come back with their app. Tick the others one by one.
4. Press **Restore**. **Undo** takes the last restore back, also after the launcher was restarted.

| In the file | Never in the file |
| --- | --- |
| The look, folders, defaults, prompts, presets, server addresses, ports and switches of each app | Keys, tokens, passwords and phone pairing codes |
| LLM Suite presets and load settings per model | Conversations, projects and histories |
| Image Organizer settings | Photo libraries, named people, tags |
| ComfyUI Launcher profiles | Commands, extra arguments and environment values |
| A list of your installed apps: version, optional parts, shortcuts, and whether an app is held | Where the apps are installed |
| | Models, LoRAs, datasets and outputs, the launcher's own settings, the shared vast.ai machine lists |

- **These need a tick:** what belongs to one PC (ports, graphics cards, program folders), addresses outside this PC, and
  switches that let an app act by itself, open it to other devices, or ask you less. Each shows the value now and the value
  in the backup.
- Only the listed settings change. Everything else in an app's settings stays, and nothing is deleted.
- A folder that is not on this PC is left out, and the list says so. Network folders (`\\server\share`) are left out too.
- A setting you changed after the restore stays as you have it when you press **Undo**.
- The Image Tournament's **Delete permanently** and the Model Library's holding time are never restored.
- For Image Tournament, Image Grid and Pose and Body Match, the choice of old or new UI and the page size of the new UI are
  not in the backup either.
- Enter your keys again on a new PC: **Settings**, then **Keys**, and in the apps that have their own.

### Installing the apps of a backup

- Every app goes to its default folder, with the optional parts and shortcuts it had. Nothing is started.
- An app that was **held** is installed at its newest version first, then switched to the version you had, and held there. If
  that release is gone, the nearest older one is offered. If your version was not found or could not be looked up, the app is not
  ticked: tick it to get the newest version, not held.
- An app you had added by hand is not ticked, because you may keep it somewhere else.
- The launcher warns once when a drive is short of space for all ticked apps together.
- You can close the window: installing goes on, and **Show progress** on the Maintenance page brings it back.
  **Cancel installing** stops the current app and leaves out the rest.
- **Update all** and an install from a backup never run at the same time. Settings can be restored once installing is done.
- At the end you see how many apps were installed, and every app that was not, or not at its saved version, with the reason.

## Launcher updates

When a new launcher version is out, the launcher asks at startup whether to update. **Update now** installs it and reopens the launcher; **Skip this version** stops asking about that one.

<details>
<summary>More details</summary>

At startup (if the update check is on) the launcher checks its own latest GitHub release and asks whether to update:

- **Update now** downloads the new installer, closes the launcher, installs over the current copy and reopens it.
  The update is logged in `self-update.log` in the settings folder, and the downloaded installer is deleted
  afterwards. While an app is installing or updating, **Update now** is greyed out (hover it to see which app): let
  that finish, or cancel it, first.
- **Skip this version** stops asking about that version. Clicking **Check for updates** in the top bar offers it
  again.
- **Later** closes the question and asks again the next time the launcher starts.
- **See what's new** opens the release notes on GitHub.

</details>

## Release history

| Version | What changed |
| --- | --- |
| 1.66.5 | **Fixes from an audit.** The job notifications are no longer lost when another program (an antivirus, for example) holds their file at the start, and neither is the list of installed apps when it is damaged and its backup is held. An update that stops half-way says so, and can be done again. After a dialog closes, the keyboard is back on the button that opened it. Quitting asks first while settings are restored or leftovers are cleaned up. After a repair, the Maintenance page checks that app again. The times in [Workflows](Workflows) are right while a run waits for you. Electron 44.13.4. |
| 1.66.4 | The pages of [RulZ Render](RulZ-Render#upscale-a-clip) and [RulZ Video Upscaler](Video-Upscaler) say how the two work together. The launcher itself works as before. |
| 1.66.3 | The pages of RulZ Image Crawler, Image Preparer, Pose and Body Match, ComfyUI Launcher, LLM Trainer, Model Merger, Music Trainer and Clip Extractor have new pictures of their current versions. The launcher itself works as before. |
| 1.66.2 | The guides of the launcher and its apps are easier to scan: long sections and older versions fold into boxes. Corrects which Python [Prerequisites](Prerequisites) lists for RulZ Huggingface Manager, RulZ AI Trainer and RulZ Music Trainer. |
| 1.66.1 | The pages of RulZ Image Organizer, Image Preparer, Pose and Body Match, ComfyUI Launcher, File Manager, Image Crawler, LLM Trainer, Model Merger, Music Trainer, Clip Extractor and Render have new pictures of their current versions. The launcher itself works as before. |
| 1.66.0 | Adds [RulZ Video Upscaler](Video-Upscaler) to the **Video** category. [Job notifications](#job-notifications) tell you when one of its renders ends. |
| 1.65.7 | The pictures of the launcher and eleven apps are new. The launcher itself works as before. |
| 1.65.6 | Headings and labels are in normal letters instead of capitals. |
| 1.65.5 | The page of RulZ Pose and Body Match has the updated description of its version 0.9.5. The launcher itself works as before. |

<details>
<summary>Versions 1.54.5 to 1.65.4</summary>

| Version | What changed |
| --- | --- |
| 1.65.4 | The pages of RulZ Image Organizer, Image Crawler, Image Grid, Image Tournament, Pose and Body Match and Workflow to Bucket Helper have the updated descriptions of their new versions. The launcher itself works as before. |
| 1.65.3 | The pages of RulZ Music Trainer, LLM Trainer, Training Captioner, Clip Extractor, Image Preparer, HF Manager, Model Library and ComfyUI Launcher have the updated descriptions of their new versions. The launcher itself works as before. |
| 1.65.2 | The page of RulZ File Manager has the updated description of its version 0.7.6. The launcher itself works as before. |
| 1.65.1 | **Fixes from an audit of the screens and the keyboard use.** In a small window the name in the top bar no longer breaks over three lines, and the Workflows window uses its full width and no longer scrolls sideways on the review pages. The keyboard: the item you are on in a menu has a red ring, **Page Down** scrolls an app's page as soon as it opens, and the Help panel of Workflows can be scrolled. Each app on the home page is read out by its name, with its own Launch, Update and Install button. A click on the words of a setting turns its switch. The red button gets darker under the mouse, so its text stays readable, and nothing slides when Windows' animation effects are off. |
| 1.65.0 | **[Workflows](Workflows) is on for everyone.** Its button is in the top bar without turning anything on, and it is no longer called a preview. **Workflows** in Settings hides the button; if you had turned the preview on and off again, it stays off. In a narrow window with **Update all** in the bar the button shows only its icon. The [Workflows](Workflows#what-has-not-been-tried-yet) page says what has not been tried on real vast.ai machines. |
| 1.64.0 | **[Workflows (preview)](Workflows#training-on-a-rented-machine) can write the captions on a rented vast.ai machine**, on a machine of its own before the training. You choose the model and what may be rented; the spending limit has to cover both machines at their most expensive. It needs Training Captioner 2.15.0. Also fixed: when a workflow ends more than one machine, the one that still runs is ended first. |
| 1.63.3 | **Updated description of RulZ Model Quantization Optimizer**, whose **New job** page is now a step-by-step guide. |
| 1.63.2 | **Updated description of RulZ Model Merger**, which now also quantizes to w6a8 and mixes it with int8 and nvfp4. |
| 1.63.1 | **Updated description of RulZ Model Quantization Optimizer**, which now also measures and mixes w6a8. |
| 1.63.0 | **Workflows (preview): the LoRA of a stopped training is easy to find.** After a **Stop** the page of the run says how many LoRA files the training saved until then, with **Open folder** next to it. They are in the step's folder, under `saved-so-far`, and are removed once a Resume has finished the training. It needs RulZ AI Trainer 5.33.0 or newer. Before, those of a rented machine were only in the Trainer's downloads folder. Training and testing on a rented vast.ai machine has now been tried on real machines. |
| 1.62.11 | The description of RulZ Model Merger in the launcher matches its new version. The launcher itself is unchanged. |
| 1.62.10 | The description of RulZ Image Preparer states the right size of its install: about 160 MB to download and 440 MB on disk. The launcher itself is unchanged. |
| 1.62.9 | **Speed fixes from an audit.** The page of an app with a long guide shows its beginning at once, while the rest is still being prepared. A link to a section further down works in the meantime too. |
| 1.62.8 | The descriptions of RulZ AI Trainer and RulZ LLM Trainer in the launcher match their new versions. The launcher itself is unchanged. |
| 1.62.7 | The description of RulZ Simple Video Clip Extractor in the launcher matches its new version. The launcher itself is unchanged. |
| 1.62.6 | **Speed fixes from an audit.** The page of an app with a long guide opens with a much shorter pause: about 77 ms instead of 185 ms for RulZ AI Trainer (measured on a Linux server's processor). While an app installs, its page takes far less work to draw. [Workflows (preview)](Workflows) does much less in the background when there are many finished runs. The descriptions of RulZ LLM Suite, RulZ Model Merger and RulZ Image Grid match their new versions. |
| 1.62.5 | The descriptions of RulZ LLM Trainer, RulZ Simple Video Clip Extractor and RulZ Pose and Body Match in the launcher match their new versions. The launcher itself is unchanged. |
| 1.62.4 | The descriptions of RulZ Image Grid and RulZ Image Crawler in the launcher match their new versions. The launcher itself is unchanged. |
| 1.62.3 | **Fixes from an audit of the screens.** In [Workflows (preview)](Workflows), **Close** asks before it ends a run for good, questions start on their safe button, and the search keeps the highlighted result in view. In the install dialog, "Install anyway" is now a checkbox that names what is missing. Removing the saved GitHub token asks first. Closing the first question about light or dark keeps the look you picked. Small green and yellow words are easier to read in the light theme, and the screenshot viewer and folder fields have names for screen readers. |
| 1.62.2 | **Fixes from an audit.** An install or update no longer hangs at "Extracting..." when a file can't be written, for example on a full drive: it ends with the reason, and a failed update no longer leaves its unpacked copy behind. Opening or restoring a settings backup no longer freezes the window. The install log opens at its end and stays where you scrolled to. Typing a letter on the Maintenance or Rentals page no longer leaves that page, and an open Stop or Update question no longer comes back by itself after a job. [Workflows](Workflows) that run for days no longer use more and more memory, and their review screens react faster with many pictures. |
| 1.62.1 | **[Maintenance page](#maintenance)**: the check of the installed PyTorch against your NVIDIA driver also works with newer drivers, which name their CUDA version differently in `nvidia-smi`. There it could only say that the driver's CUDA version could not be read. The new name comes from another project's fix and has not been tried with a real driver that prints it yet. |
| 1.62.0 | **[Workflows (preview)](Workflows#training-on-a-rented-machine)** can train and test on a rented vast.ai machine. You choose the GPU, the highest price and the hours, and type a spending limit before it starts. The machine is deleted once every file is on your PC; when that is not possible, the run page shows what it costs and asks you. It needs RulZ AI Trainer 5.26.0, and has not been tried on a real machine yet. |
| 1.61.3 | **[Workflows (preview)](Workflows)**: groundwork for training and testing on a rented vast.ai machine. The part that runs workflows can now keep to one spending limit for the whole workflow and see to it that every machine it rented is ended, also after a crash. It cannot be chosen in the window yet, and workflows on this PC work as before. |
| 1.61.2 | **[Workflows (preview)](Workflows)**: a program of a step that Windows lists without its start time no longer counts as ended; the launcher looks again. When PowerShell fails while the launcher ends a step's programs, the run's log now says why. Everything else works as before. |
| 1.61.1 | The [Workflows](Workflows) window could, rarely, keep showing a run as it was, when the run was saved twice within a few milliseconds and its file kept the same size. A run that changed in the last 3 seconds is now always read again. |
| 1.61.0 | **Update an app that is open.** **Update** offers to close the app, update it and open it again; **Update all** asks once for all open apps with a tray icon. Apps are only asked to close, never forced, and are left alone while a job runs in them. See [When the app is open](Installing-and-Updating-Apps#when-the-app-is-open).<br>**Install apps from a settings backup.** On a new PC, **Restore...** offers to install the apps that are missing, one after another, and holds the versions you had held. See [Installing the apps of a backup](#installing-the-apps-of-a-backup).<br>**vast.ai credit.** **Rentals** shows your credit and about how long it lasts. **Warn about money on vast.ai** tells you when less than 2 hours are left, and when a rental is still billed after its job ended. See [Money warnings](#money-warnings).<br>**Keep this PC awake while an app is working**, a new setting that is on by default: Windows does not go to sleep by itself while an app reports a job. The app's mark says what it is doing, for example **Working: A training run**. |
| 1.60.0 | A [settings backup](#settings-backup) now also holds three options of [RulZ Image Tournament](Image-Tournament): **Flip view**, **Hide names until there is a champion** and **Show generation settings**. Backups made before still work; they just don't have these three. |
| 1.59.5 | New pictures on RulZ Image Grid's page. They show the app as it looks now, with its new icon and the **Try the new UI** button at the right end of the status bar. The launcher itself works as before. |
| 1.59.4 | Only corrects the notes in the source code on what a [settings backup](#settings-backup) leaves out for [RulZ Image Grid](Image-Grid) and [RulZ Pose and Body Match](Pose-Match): also the choice of old or new UI and the page size of the new UI. The launcher works as before. |
| 1.59.2 | **Settings backup**: for RulZ Pose and Body Match, the folder that **Save copy** uses is now called *Folder for saved copies*. It was called *Folder for saved results*, but saved results are the app's saved poses and thumbnails. What is saved and restored stays the same |
| 1.59.0 | **[Workflows (preview)](Workflows)**: the page of a failed run has a new part, **Why it stopped**, with the error and the end of the step's log. **Copy report** copies it for a bug report; your user folder, logins and what looks like a key are hidden. |
| 1.58.0 | **Settings backup**: the file now also lists your installed apps with their version, optional parts, shortcuts and whether they are held, but not where they are installed. **Back up settings** says how many were noted, and works too when no app has settings yet. The launcher does not install from the list yet. Older backups still work. |
| 1.57.0 | **Free space.** The install dialog says when the drive you picked, or the one downloads go to first, is short of space, for example "D: has 3.1 GB free. Installing RulZ AI Trainer will probably run out of space." An update and **Update all** say it with a message and in the log. It is only a warning: **Install** still works, and an update is never held back. |
| 1.56.0 | **Closed right after starting.** When an app you started from the launcher ends with an error within 60 seconds, its card says **Closed early** and its page says, for example, "RulZ Training Captioner closed 4 s after starting (exit code 1)". **Check** looks at that app's files, setup and free space, **Repair** runs its setup again, and **Reinstall latest** (portable and setup apps) installs the newest release. When the launcher's window is hidden or covered you get a Windows notification instead. Nothing is said when the launcher can't tell whether the app still runs, or when you closed or stopped it yourself. |
| 1.55.7 | The page of [RulZ ComfyUI Launcher](ComfyUI-Launcher) now says what happens when you close it: it asks first, then stops the servers it started. A server in WSL can keep running (**Keep running when the launcher closes**), and **Preferences** can keep the launcher in the tray instead. Nothing else changed. |
| 1.55.5 | Nothing new to see: the script in the source code that builds RulZ Image Tournament for its screenshots works with the current app again, and a test now keeps it that way. The launcher itself works as before. |
| 1.55.2 | Only corrects a note in the source code on what a [settings backup](#settings-backup) leaves out for [RulZ Image Tournament](Image-Tournament): also the choice of old or new UI and the page size of the new UI. The launcher works as before. |
| 1.55.0 | **Updates** list: apps installed from source, such as RulZ AI Trainer and Rulz Training Captioner, now show one line from the notes of each release you are about to get, as the other apps already did (newest first, up to five, then *and N more releases*). **New commits** is still there for the full list. No extra requests are made to GitHub. A copy installed in the minutes before its release was published may list that release although you already have it. |
| 1.54.10 | Fixes from a check of the whole launcher. **Start**: the launcher also starts when Windows can't reach your Documents folder, or when its settings file holds a look or folder it doesn't know, and the first question (dark or light) closes also when the choice can't be saved. **Window**: when the page of the launcher or of the quick-launch box crashes, it is loaded again instead of staying empty. **Install and update**: cancelling one app no longer fails another that waits for the same Python, Git or FFmpeg; RulZ Model Library, LLM Trainer and Pose and Body Match ask for the Python they really need (3.11 or 3.12); a zip that holds a link is refused; the launcher can update itself from a folder with a curly quote in its name; a shortcut that could not be renewed is still removed by **Uninstall**. **Workflows (preview)**: what you untick or type on a review screen is kept when the window closes, a very long caption can no longer lose its end, and a workflow that could not be saved can be tried again under the same name. **Rentals** names RulZ Model Quantization Optimizer for its own machines. Clearer messages when a link, a git folder or a workflow folder can't be opened. |
| 1.54.9 | Less memory, with everything looking and working the same. **App pages**: after a very long guide, such as the one of RulZ AI Trainer, the part that reads guides is ended after a second instead of half a minute. **Workflows (preview)**: closing the window lets go of its small pictures and results (up to about 64 MB) while the launcher stays open, a step with thousands of captions no longer opens them all at once, and checking the finished pictures of a step takes less memory. |
| 1.54.8 | The launcher's own setup no longer crashes now and then right after its start, before it installed anything. If a setup of an older version ends without the launcher being there, start it again. The launcher itself works as before. |
| 1.54.7 | Less work in the background: while its window can be seen, the launcher looks every 10 seconds which apps run. It started a new PowerShell for each look; now one stays open for this (about 100 MB of memory) and a look takes a small part of the processor time it did. It closes half a minute after the window is hidden, minimized or covered. **Running** shows as quickly as before. |
| 1.54.6 | More speed-ups. **Start**: the launcher's program is kept in compiled form after the first start and its page is half the size, and the window no longer waits up to 3 seconds for an app on a drive or share that is slow or off (its card then turns to **Files missing** a moment later). **Installs**: an open log view stays quick with thousands of lines, and the moving progress bar takes less work. **Stop**: a window app that closes quickly is reported as stopped up to a second sooner. The green dot next to **Running** no longer pulses: it kept the whole window drawing for as long as an app ran. **Workflows (preview)**: looking back at pictures and captions no longer reads them all again every second while a later step works. |
| 1.54.5 | Nothing new to see: a test of the job notifications that could, rarely, fail for no reason when a release was built is now reliable. The launcher itself works as before. |

</details>

<details>
<summary>Versions 1.20.0 to 1.54.4</summary>

| Version | What changed |
| --- | --- |
| 1.54.4 | **Workflows (preview)**: runs that are done or closed are checked once a minute instead of every 5 seconds, and opening a step with hundreds of captions no longer holds the window up. Leftover downloads are also cleaned up every 6 hours while the launcher runs, not only when it starts. An install on a network share that goes off half-way stops with a message at its next step instead of freezing the launcher. |
| 1.54.3 | The launcher no longer freezes (for about 21 seconds, at the start and again later) when an app is installed on a network share or drive that doesn't answer. The app shows **Files missing** until the share is back, and starting, updating or repairing it says that the drive or share doesn't answer. An app the launcher found by itself keeps its entry meanwhile. |
| 1.54.2 | Speed-ups from a check of the whole launcher. **App pages**: a long guide, such as the one of RulZ AI Trainer, no longer freezes the window for a second or more when you open it, and the last 4 guides you opened show again at once. **Phone apps**: their versions are looked up at most every 30 minutes and after **Check for updates**, instead of every time you open an app page. **In the background**: the launcher no longer looks for running apps while other windows cover it completely, asks each app's tray icon less often, and finds installed apps with one search instead of one per app. The quick launch box uses less memory. **Workflows (preview)**: a list of many runs is read again only where something changed. |
| 1.54.1 | [RulZ AI Trainer Optimizer](Trainer-Optimizer) needs Python 3.11 or newer: the launcher now says so and asks for a newer Python when yours is older. Before, it said 3.10, and the app then did not start. |
| 1.54.0 | Adds [RulZ File Manager](File-Manager) to the catalog, in a new **Files** category. |
| 1.53.2 | Fixes from a check of the whole launcher. **Installed apps**: a damaged list of installed apps is now repaired from its backup for good (before, the launcher could forget every app at the next start); a locked download or shortcut no longer makes a finished install fail; an app that was once updated without Git keeps updating; a warning from Git is no longer taken for changes you made; **Repair** says so when an app's folder is gone. **Settings backup**: RulZ Model Merger keeps its restored folders (start it once before restoring), a ComfyUI Launcher profile for Windows stays one, the LLM Suite's "fill" split is included, and **Undo** works on a page that was open for a while. **Maintenance**: no more false WSL problem for apps that run on Windows. **[Workflows (preview)](Workflows)**: the approve box closes after the start, a config saved again in its app is used, a pause can be taken back, and the GPU of a step is shown. **Home page**: Enter in the search box starts nothing while Maintenance or Rentals is open. |
| 1.53.1 | Fix: the **Maintenance** check could, rarely, say that an app's Python was still running after it had ended it, and so not offer **Repair**. Windows gives the number of an ended process to a new one, and the launcher then took programs that had nothing to do with the app for part of it. It now also compares when they started. |
| 1.53.0 | **[Workflows (preview)](Workflows)**: turn on **Workflows (preview)** in Settings for a **Workflows** button that opens the new Workflows window. Set up one workflow that collects pictures, prepares and captions them, trains a LoRA and tests it; approve it, follow it, look at the pictures and captions where it waits for you, and see the result. It runs on this PC only for now, and has not yet been tried with real models. While a workflow works, the PC does not go to sleep by itself (a setting, on by default), and Clean up, the restore of settings and an app's Stop button leave the apps it uses alone. |
| 1.52.2 | Fix: if Windows could not answer which processes the **Maintenance** check's Python had started, the launcher took that as "none" and could say the Python was ended when it was not. It now treats that as unknown, as it already did when the answer was too slow. |
| 1.52.1 | Fix: on a busy PC the **Maintenance** check could call an app's Python stuck after it had ended it, because listing the program's processes took Windows longer than the launcher waited. It now waits up to 20 seconds for that list. |
| 1.52.0 | More groundwork for **workflows**: the launcher now knows which apps can do a workflow step without their window (Image Crawler 1.17.0, Image Preparer 0.12.0, Training Captioner 2.7.0 and RulZ AI Trainer 4.165.0 or newer). **There is nothing new to see or use yet**: the screens come in a later version. |
| 1.51.0 | Groundwork for **workflows**, which will run several apps one after the other, such as collecting pictures, captioning them and training on them. This version adds the program that will run the steps in the background, also while the launcher is closed. **There is nothing new to see or use yet**: no app has workflow steps so far, and the screens come in a later version. |
| 1.50.0 | RulZ Workflow to Bucket Helper 0.2.0 runs on Windows instead of inside WSL: setup makes its Python environment in the app folder and needs Python 3.10 or newer, and the Maintenance check looks at that environment instead of asking WSL. See [Workflow to Bucket](Workflow-to-Bucket). |
| 1.49.0 | **RulZ Studio is now RulZ Render**, and its phone app RulZ Render for Android. Update it like any other app: its shortcuts and the entry in Windows' installed apps get the new name, and your settings and pictures stay. An older launcher does not offer RulZ Render 0.15.0: update the launcher first. |
| 1.48.1 | Testing without interrupting you, for Send to as well: a send from an app a coding agent is testing is passed on as such, and the app that gets it starts minimized, without taking the focus. Image Preparer and Training Captioner then add what arrived without coming in front of your work. The launcher still asks before every send. A launcher started that way and saved as maximized is maximized again when you first bring it back. |
| 1.48.0 | Testing without interrupting you: when a coding agent such as Claude starts the launcher or any of the apps to test them, it sets `RULZ_BACKGROUND=1`. Windows then open minimized on the taskbar without taking the keyboard focus, apps that open in the browser open no tab, and a second copy started that way no longer brings your open window to the front. Started the usual way, nothing changes. |
| 1.47.0 | [RulZ Model Quantization Optimizer](Model-Quantization-Optimizer) 0.3.0: the **Job builder**, **Mix** and **Verify** pages, which open and save job, report, recipe and verify files on your PC. The app's description says so. |
| 1.46.0 | [RulZ Model Quantization Optimizer](Model-Quantization-Optimizer) in the **Models** category, installed from source: it measures which layers of a model can go to nvfp4, builds the mix and checks it, as jobs on your GPU or on a rented vast.ai one. It uses the keys saved in **Keys** (the Hugging Face and Civitai tokens on your PC only), and its settings are in the settings backup. |
| 1.45.1 | The guides of RulZ LLM Suite, RulZ LLM Trainer, RulZ Coding Agent and RulZ ComfyUI Launcher shown in the launcher had fallen behind the apps and are up to date again. RulZ Music Trainer's page names YuE2 and HeartMuLa (no longer "planned"), and RulZ Model Library's says it needs Python 3.11 or newer. |
| 1.45.0 | **Settings backup** on the Maintenance page: the settings of 19 apps in one file, never a key, a command or an extra argument. **Restore...** lists what changes per app; settings that belong to one PC, addresses outside it and switches that open something or act by themselves are restored only when you tick them. **Undo** takes the last restore back. See [Settings backup](#settings-backup). |
| 1.44.0 | **Send to**: seven apps can hand pictures, a dataset folder or a LoRA to the next app. The launcher starts if needed, asks every time and then opens the second app with what was sent. Nothing is moved or copied. See [Send to](#send-to) for the pairs and the versions they need. Also: the vast.ai machine list no longer reports that it could not be locked when several programs change it at the same moment. |
| 1.43.0 | **Job notifications**: a Windows notification and a list behind the bell button (last 50 jobs of 7 days) when a job ends in RulZ AI Trainer, Music Trainer, LLM Trainer, Training Captioner, RulZ Render or Model Merger. One switch for all, one per app and **Send a test notification** in Settings. Needs the app versions listed under [Job notifications](#job-notifications). Also: the text on the home page banner is no longer squeezed by the phone app buttons. |
| 1.42.0 | **Rentals page** (cloud button in the top bar): every instance on your vast.ai account with GPU, price, cost so far, GPU use and the RulZ app whose label it has. Warns when a GPU was under 5% for 30 minutes, also as a Windows notification while the tray is on. **Destroy** handles one instance at a time after asking, and says "Destroyed" only when vast.ai's list no longer has it. **Ignore machine** uses the list the RulZ apps share. Quitting during a Destroy asks first |
| 1.41.0 | **Keys** in Settings: save, replace or remove the Hugging Face token, the vast.ai API key and the Civitai token in one place. They go into the standard files the apps already read; an environment variable still wins. Values are never shown again, logged or checked online. Model Merger 0.19.0 falls back to these keys when it has none of its own. |
| 1.40.0 | **Maintenance page** (stethoscope button in the top bar). **Check all apps** checks each installed app: install folder and program, setup finished, its Python runs, the installed PyTorch build against your NVIDIA driver's CUDA (read from version numbers only, nothing runs on a GPU), onnxruntime and onnxruntime-gpu installed together, WSL with Ubuntu-24.04 for the ComfyUI apps, and free space on the install drive. **Repair** re-runs setup where that helps; **Copy report** copies the results with your user folder shown as %USERPROFILE%. **Disk use** measures each app (program, Python environment, models, outputs, other) and the Hugging Face, pip and PyTorch caches, in the background with Cancel. **Clean up** offers only the launcher's own unfinished-update folders (names ending in .rulz-new) and the pip cache, after a confirm that lists each folder and its size; they go to the Recycle Bin when the drive has one, otherwise Windows deletes them for good. A kept previous version (.rulz-old) is never removed: it is listed with **Open folder**, since it can be the only copy of an app or hold its old models. Model files are never deleted here: use Model Library. |
| 1.39.0 | **Running apps.** A green **Running** dot shows on the tiles and cards of apps that run from their install folder. **Stop** on a running app: a browser app (RulZ AI Trainer 4.113.0, Music Trainer 0.16.0, LLM Trainer 0.7.0, AI Trainer Optimizer 0.32.0, Model Library 0.11.0, Huggingface Manager 1.12.0, Image Crawler 1.14.0 or newer) is asked to quit through its own tray icon; the launcher tells you if a job is running, and the app asks on its own Yes/No box before it ends one (**No** keeps it running). The launcher waits up to a minute, then offers **Check again**. Older versions of these apps say to update them or use **Quit** on their tray icon. Apps started from an .exe close cleanly, and **Force stop** (asked again) ends only that program; Python window apps (started from a batch file) close cleanly only. **Open in browser** opens a running browser app's page on this PC. The **Graphics cards** button in the top bar shows each NVIDIA card's memory and load, and which of the suite's GPU apps are running; it reads the cards only while it is open. |
| 1.38.0 | Adds the **Render for Android** button and QR code (home page and RulZ Render's page) for **RulZ Render for Android**, which runs RulZ Render from your phone over Tailscale. Also carries the 1.37.0 changes, which were not released on their own: **RulZ Workflow to Bucket Helper** in the catalog under **ComfyUI**, and a **ComfyUI Remote for Android** button and QR code for the RulZ ComfyUI Android Remote phone app. |
| 1.36.0 | An installed app's page has a **Version** card. **Other versions…** lists the app's 10 newest releases with their notes; **Install this version** installs one, also an older one, through the normal install (progress, log, Cancel), and keeps your files and settings in its folder. Installing a release other than the newest **holds** the app: it is left out of the **Updates** chip, the tray count, **Update all** and the tile menu, and **Update** refuses it, until **Release hold**. **Hold at this version** holds the current one. Apps installed from source go back with git when the folder is a git copy; otherwise the launcher downloads both versions' files and removes only the files the newer one added that you have not changed (never through a link to another folder). A git copy with commits of your own, or one not on a branch, is left alone with a message. Older versions of source apps appear once GitHub has marked them, which happens by itself after a release. |
| 1.35.0 | A **Show console window** switch on the pages of RulZ AI Trainer, Music Trainer, LLM Trainer, Trainer Optimizer, Model Library, Huggingface Manager and Image Crawler. These seven apps now run with an icon in the system tray instead of a console window (the switch brings the console back). The **Running** badge now stays on for apps that keep running after their start script ends: the seven tray apps and Pose and Body Match. Launch notes updated. |
| 1.34.1 | **RulZ Pose and Body Match** gets its own icon in the suite's style on its tile and app page, in place of the plain R mark. |
| 1.34.0 | Adds **RulZ Render** to the catalog, under **ComfyUI**: it renders pictures and video clips with your own models and LoRAs on your ComfyUI servers (text to image, LoRA test grids, image edits, MiniMax H3 video and a prompt helper that asks RulZ LLM Suite). Installed with its own setup program from the GitHub release. RulZ ComfyUI Launcher and RulZ LLM Suite now link to it. |
| 1.33.0 | Adds **RulZ Pose and Body Match** to the catalog, under **Images**: it ranks reference images by how closely the person's body pose and facing direction match an input image. Installed from source; a one-time **Setup models.bat** downloads its model files (about 1.01 GB) after showing their license notes. |
| 1.32.0 | New **GitHub token** setting. Without a token GitHub allows the launcher 60 requests an hour, shared by everything on your internet connection, and a busy hour of update checks can use them up; with a token the launcher gets 5,000. The token is checked with GitHub before it is saved, kept encrypted on this PC and sent only to GitHub's API. **Check** shows whose token is in use and how many requests are left this hour. When GitHub's limit is reached without a token, the message now says a token raises it; a short "slow down" from GitHub now says to try again in about a minute instead of at the top of the hour. |
| 1.31.0 | Three new settings, all off at first. **Keep the launcher in the tray**: closing the window keeps the launcher next to the clock, with a menu of your apps, **Open launcher**, **Check for updates** and **Quit**, an update count in its tooltip and an update check every 6 hours. **Start with Windows** (with the tray on) starts it in the tray at sign-in. **Quick-launch shortcut**: a key combination opens a search box over any program; type and press Enter to start an app. With all three off the launcher closes and quits as before; one small change: after **Cancel install and quit**, closing again waits for the install to stop (at most 15 seconds). |
| 1.30.0 | The **Updates** chip shows a row per app with an update, in every view: the installed and the new version, the release date and download size, and one line from the notes of each release in between (newest first, up to five, then *and N more releases*). **Full notes** opens the newest release on GitHub; apps installed from source show **New commits**, GitHub's list of the changes since your copy. **Update** and **Update all** work as before. The notes come from the answers the launcher already gets from GitHub, so no extra requests are made; the first check after updating to 1.30.0 asks for the release lists once more. |
| 1.29.0 | A jump list on the launcher's taskbar icon. Pin the launcher to the taskbar and right-click its icon: **Recently used** lists up to 5 apps you started last, **My apps** the next 7 in your own order. A pick starts that app with the same options as **Launch**. If the launcher is closed, no window opens and the launcher closes again; if it is open, it stays as it is. When the app can't start (uninstalled, setup unfinished, files missing, an update running), the launcher opens on that app's page and says why. Starts from the list count as Recently used. An app you remove from the list in Windows stays off it until you clear the history in Settings. |
| 1.28.0 | An app's page has a **Works with** box in its right column: the other apps it is used together with, each with one line on what that app does there and its state (Installed, Not installed, Files missing or Setup incomplete). A click on a row opens that app's page. An app that the page's app cannot work without comes first and is marked **Needed**, in amber until it is installed and ready to start: [RulZ Coding Agent](Coding-Agent) needs [RulZ LLM Suite](LLM-Suite). The install dialog of such an app starts with a line that says the needed app is not installed yet, with a button that opens its page; installing still works, and the launcher never installs a second app by itself. Until the first app is installed, the home page shows a **Start here** panel under the banner with three ways into the suite (**Train a LoRA**, **Chat with a local model**, **Work with ComfyUI**), each a row of apps in the order you would use them. The panel shows on the All filter while the search box is empty. |
| 1.27.0 | A third view on the home page, **Tiles**, next to Cards and List: each app is a small tile with its icon and name, so 16 installed apps fit on one screen without scrolling. One click on a tile starts an installed app (for an app that is not installed or not ready, it opens the page), and the tile's **...** button has the rest: Open page, Update, Finish setup, Locate, Open install folder, Uninstall. A menu next to the Installed heading sorts the installed apps by **My order**, **Recently used** or **Name**; dragging is offered in My order only, and **Previous** / **Next** on an app's page follow the order shown. Recently used counts the starts made through the launcher (not those from a desktop or Start menu shortcut) and keeps them in `usage.json` on this PC; **Clear launch history** in Settings empties it. The order does not move at the moment an app is started, so a double-click cannot land on another app. |
| 1.26.0 | The **AI Training** category is split into three: **Training** ([RulZ AI Trainer](RulzTrainer), [RulZ Music Trainer](Music-Trainer), [RulZ LLM Trainer](LLM-Trainer), [RulZ AI Trainer Optimizer](Trainer-Optimizer)), **Datasets** ([Rulz Training Captioner](Training-Captioner), [RulZ Image Preparer](Image-Preparer)) and **Models** ([RulZ Model Library](Model-Library), [RulZ Huggingface Manager](HF-Manager)). The row of filter buttons on the home page always stays on one line: in a narrow window the categories that do not fit move into a **More** button with a menu, and while the picked category is in that menu the button is red and shows its name. An app that a launcher update adds to the catalog shows a **New** badge on the home page until you open its page or install it; the first start after this update marks nothing. |
| 1.25.1 | An app starts once when you press **Enter** twice or double-click **Launch**. For 3 seconds after an app is started, another start of the same app does nothing and shows no message; after that it starts again as before. A start that failed can be tried again at once. Other apps are not held back. |
| 1.25.0 | The home page works from the keyboard. Type a letter or digit anywhere on it and it lands in the search box. While you search, the top result has a red outline and shows **Enter Launch** or **Enter Open**; **Up** / **Down** move the outline, and **Enter** launches that app, or opens its page when the app is not installed or not ready to start. Search also finds apps by words that are not in their name (`hf`, `lora`, `comfy`, `scraper`, `collage` and more) and puts the best matches first: a word of the name, then these search words, then the one-line description and highlights, then the long description. The window opens at the size and place where it was closed, maximized included; when that place is no longer on a screen (a monitor was unplugged, say), it opens at the standard size in the middle. |
| 1.24.2 | [RulZ Simple Video Clip Extractor](Clip-Extractor)'s description mentions the clip list, scene cuts and sound waveform. The README copies in the launcher are up to date: [RulZ Image Organizer](Image-Organizer) and [RulZ Image Tournament](Image-Tournament) say they are under **Images**, and the RulZ AI Trainer and Trainer Optimizer copies carry their text fixes. |
| 1.24.1 | [RulZ LLM Trainer](LLM-Trainer)'s description says what its version 0.2 does: one or two 16 GB cards, with Two copies (faster) or Split model (larger models, such as a 14B), and its README copy in the launcher is up to date. |
| 1.24.0 | New app: [RulZ LLM Trainer](LLM-Trainer), in **AI Training**. It trains LoRA adapters for local language models on one 16 GB card, including long sessions from RulZ LLM Suite, and exports them as GGUF for RulZ LLM Suite. It installs from source like RulZ AI Trainer and opens its WebUI at port 7890. |
| 1.23.2 | Pictures in an app's README now show. The README on an app's page used to show only each picture's description, because the launcher's links to its own copies of the pictures were filtered out as unsafe. |
| 1.23.1 | App descriptions that match the current versions: [RulZ AI Trainer](RulzTrainer) names all its image and video models (Z-Image, FLUX.2 Klein 4B, SDXL, Wan 2.2 and LTX were missing), [RulZ Music Trainer](Music-Trainer) names Stable Audio 3 and full fine-tunes, [RulZ Model Library](Model-Library) renames, moves and deletes, [RulZ Model Merger](Model-Merger) merges, quantizes and renders sweeps, and [Rulz Training Captioner](Training-Captioner) can rent a vast.ai GPU. |
| 1.23.0 | Adds [RulZ Model Library](Model-Library) to the **AI Training** category: every model file on your PC in one table, with duplicates, damaged copies, Civitai names and links from LoRAs to their training runs. |
| 1.22.1 | **Check for updates** finds the newest version again when several versions of an app came out on one day: GitHub lists them by name as text, so 0.9.0 came before 0.11.1 and an installed 0.9.0 showed no update. |
| 1.22.0 | Adds [RulZ Music Trainer](Music-Trainer) to the **AI Training** category. |
| 1.21.0 | Adds [RulZ Model Merger](Model-Merger) to the **ComfyUI** category. |
| 1.20.1 | Fixes from an audit. A failed update can no longer lose the previous version (a leftover backup is put back, never deleted). The list of installed apps and the settings are no longer lost when another program (an antivirus scan, say) holds the file at startup, and a damaged settings file is kept as `settings.json.damaged`. Cancel during **Extracting…** now stops before the installed app is replaced. Clicking **Check for updates** again within a minute reuses the answers instead of using up GitHub's hourly limit. A damaged cache file no longer stops the launcher from opening. The default install folder typed in Settings is kept when the dialog is closed with Esc. |
| 1.20.0 | Adds [RulZ ComfyUI Launcher](ComfyUI-Launcher) to the catalog, in a new **ComfyUI** category: start and manage ComfyUI servers that run inside WSL. |

</details>

<details>
<summary>Older versions (1.19.0 and earlier)</summary>

| Version | What changed |
| --- | --- |
| 1.19.0 | RulZ LLM Suite's page has a **Phone app** card with the QR code for the new [RulZ Writer for Android](Writer-Android-App), and the home page has a **Writer for Android** button next to **Coding Agent for Android**. |
| 1.18.1 | An app updated just before its new version was tagged kept a label such as "v3.42.0 + 1 commit" while the same code showed as the latest "v3.43.0", which looked like a missing Update button. Each update check now gives such an install the latest version's name. |
| 1.18.0 | The tiles of your installed apps can be re-arranged: drag one to a new place in the **Installed** section of the home page (or on the **Installed** filter), in the cards or the list view, or press Alt+Left / Alt+Right on a selected tile. The order is remembered, and **Previous** / **Next** on an app's page follow it. **Reset order** next to the Installed heading goes back to the standard order. |
| 1.17.0 | Adds **RulZ AI Trainer Optimizer** to the catalog, under AI Training: starting settings for a character LoRA in RulZ AI Trainer, run analysis and a second opinion from an AI coding tool. It installs from source, like RulZ AI Trainer. |
| 1.16.0 | The catalog shows the new app name **RulZ AI Trainer** (the app's folder and release tags keep the old one). When the launcher makes the new shortcut it removes the app's old desktop and Start menu shortcut, which was named RulzTrainer. Every app has its own icon in the catalog. The launcher keeps its R icon and has the same look as the apps. |
| 1.15.3 | The README shown in the launcher describes Rulz Training Captioner 1.6.0 (caption check, find and replace in many captions, undo). |
| 1.15.2 | The README and pictures shown in the launcher describe RulZ Simple Video Clip Extractor 1.9.0 (a sound waveform under the timeline, and faster distortion-repair exports). |
| 1.15.1 | The README and pictures shown in the launcher describe RulZ Simple Video Clip Extractor 1.8.0 (scene cuts: find where the shots of a video change, jump between them and list every scene). |
| 1.15.0 | READMEs, their pictures, screenshots and app icons come from GitHub and are kept on this PC, so a new screenshot or README no longer needs a launcher update. Only changed files are downloaded, each checked against GitHub's copy. The setting is now called **Get the latest READMEs and screenshots from GitHub**, and it applies even when the startup update check is off. |
| 1.14.4 | The README and pictures shown in the launcher describe RulZ Simple Video Clip Extractor 1.7.0 (a clip list: mark several clips, then export them all in one go). |
| 1.14.3 | The README shown in the launcher describes RulZ Image Preparer 0.5.2 (a lit strip between painted shadows is no longer brightened). |
| 1.14.2 | A new picture of RulZ Image Preparer's Shadow areas in the launcher's gallery, and the README shown in the launcher describes 0.5.1 (painting past a shadow's soft edge no longer leaves a bright ring). |
| 1.14.1 | New pictures of RulZ Simple Video Clip Extractor's fixed-length mode with its two views (1.6.0), in the launcher's gallery and the app's README. The README shown in the launcher describes 1.6.0. |
| 1.14.0 | A home page for more apps: a short banner, installed apps first and the others by category, filter buttons with counts (**Updates** included), a compact **list view**, and a search that matches every word you type (Ctrl+K). The Android app's QR code opens from the **Coding Agent for Android** button. An app's page keeps **Launch** / **Install** in a bar at the top while you scroll, lists the README's sections under **On this page**, shows its highlights under the description, and has previous / next arrows. Esc, Alt+Left and the mouse's Back button go back, and the home page comes back where you left it. Small grey labels are easier to read. Enter on a card's button presses that button (it used to open the app's page). The *Photos* category is now *Images*. Corrected descriptions (RulzTrainer: nine image and two video models; RulZ Image Tournament; RulZ Image Grid's 1 to 200% export) and new screenshots for [RulZ Image Grid](Image-Grid), [RulZ Image Crawler](Image-Crawler) (website mode) and [RulZ Image Preparer](Image-Preparer) (Auto crop) |
| 1.13.2 | New screenshots of the launcher and of RulzTrainer, RulZ LLM Suite, RulZ Coding Agent, RulZ Huggingface Manager, RulZ Simple Video Clip Extractor, Rulz Training Captioner, RulZ Image Preparer, RulZ Image Organizer and RulZ Image Tournament; app descriptions that match their latest versions (RulZ Huggingface Manager's names sending to vast.ai and its command prompt); the READMEs shown when you're offline are up to date again |
| 1.13.1 | The README shown on [RulZ Image Grid](Image-Grid)'s page when you're offline matches Image Grid 1.2.0 |
| 1.13.0 | Apps can have [launch options](Installing-and-Updating-Apps#launching): switches on their page that change how **Launch** starts them. RulzTrainer's *Tailscale remote access* also serves its WebUI to your own Tailscale devices (see [Cloud and remote](RulzTrainer-Cloud-and-remote#from-your-phone-or-another-computer-tailscale)) |
| 1.12.0 | Fixes from a review of the launcher. If your Windows user name has accented letters (José, Jörg…), the check for an app that is still running, finding newly installed tools, and finding RulZ LLM Suite and RulZ Coding Agent installs work again. Apps install and start from folders with `&`, brackets, `,`, `;` or `=` in their name. Install refuses a folder that overlaps another app's folder, and an update or uninstall stops while another app is installed inside its folder. **Finish setup** now also adds the shortcuts and the llama.cpp download picked when the install started. [RulZ Image Crawler](Image-Crawler-Installation) installs Python 3.12 when the Python it finds is older than 3.11, instead of failing during setup. A new release whose download is still uploading is skipped, apps with older releases are still found as the release list grows, and a check uses fewer of GitHub's 60 requests an hour. **Update now** only installs the launcher's own releases |
| 1.11.3 | Update, Repair and Uninstall ask you to close an app that is still running from its folder, also one the launcher didn't start (or started before it closed itself), instead of failing half-way |
| 1.11.2 | The [RulzTrainer](RulzTrainer) card names the PAN 2 video model, new in RulzTrainer 3.8.0 |
| 1.11.1 | The [RulzTrainer](RulzTrainer) card names all ten models it trains (MiniMax-H3-Image is new in RulzTrainer 3.3.0), and the README shown on its page when you're offline is up to date |
| 1.11.0 | The home page and the RulZ Coding Agent page show a QR code for [RulZ Coding Agent for Android](Coding-Agent-Android-App): scan it with the phone to download the newest APK. It follows new Android releases by itself (checked at start, every 30 minutes and on **Check for updates**) |
| 1.10.3 | RulzTrainer's card names all nine models and realistic download sizes; RulZ Image Crawler's card asks for about 12 GB of graphics memory (it said 16 GB); the READMEs bundled for offline use are up to date again |
| 1.10.2 | RulZ Simple Video Clip Extractor's card describes its 1.4 update (Distortion repair) with a new screenshot |
| 1.10.1 | Launcher fixes: updating the launcher waits for app installs to finish; old installers are cleared from the temp folder; downloads that freeze for 60 seconds stop and resume when retried; an install folder that is a file or a whole drive is refused, and a pasted path with quotes or a trailing `\` works; a damaged list of installed apps is restored from its backup; a failed uninstall keeps its shortcuts; shortcut switches are locked while the app installs; install logs keep accented letters and their last line; faster app pages and logs |
| 1.10.0 | Added [RulZ Huggingface Manager](HF-Manager) |
| 1.9.1 | RulZ Image Grid's description covers its 1.1 update, and its Export screenshot no longer shows blank label bands |
| 1.9.0 | Added [RulZ Image Grid](Image-Grid) |
| 1.8.1 | The GPU check needs NVIDIA driver 580 or newer and a GTX 16-series or RTX 20-series card or newer (the apps' CUDA 13 builds); downloads resume after a break and are checked against the release's checksums; the window opens faster; closing during an install asks first; a failed update check keeps the versions it knew; RulzTrainer updates no longer download PyTorch again when it's already installed |
| 1.7.2 | RulZ Image Preparer's description mentions its new [Shadow areas](Image-Preparer-Shadow-Areas) |
| 1.7.1 | RulZ Image Preparer's description mentions its new [Auto crop](Image-Preparer-Auto-Crop) |
| 1.7.0 | Added [RulZ Image Preparer](Image-Preparer) |
| 1.6.0 | Added [RulZ Image Crawler](Image-Crawler) |
| 1.5.0 | Apps install and update from the suite repository, where all their source, releases and guides now live; apps installed from source switch over on their next update |
| 1.4.0 | **Update all** button updates every installed app with a newer release, one at a time |
| 1.3.0 | Added RulZ Coding Agent |
| 1.2.1 | Fixed launcher self-update; GitHub answers cached for 30 minutes |
| 1.2.0 | The launcher offers its own updates at startup; optional close on launch |
| 1.1.0 | Light mode, chosen on first launch |

</details>

Full notes for each version are on the [Releases page](https://github.com/speedyrulz/RulZ-AI-Tools-Suite/releases).
